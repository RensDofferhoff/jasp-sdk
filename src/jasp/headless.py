"""Live-attach headless E2E test harness for NEO JASP modules (`jasp-test-headless`).

Drives the lean WebEngine-free `JASPHeadless` + `jasp-orchestrator` (+ `jasp-data-runner` /
`jasp-utility-runner`) over JSON-RPC while live-attaching local module checkout(s) via
`jasp.dev`. Requires zero C++/Qt compilation in module repos when pointed at a prebuilt
lean JASP NEO bundle (`--bin-dir` or `JASP_HEADLESS_DIR`).

Supports three verification modes per module:
  1. `minimal`: runs each analysis with compact valid variable assignments from
     `tests/fixtures/headless_recipes.json` (plain human column names, auto-wrapped
     using live `optionMeta`), asserting non-empty populated results and zero D11 leaks.
  2. `everything_on`: starts from `minimal`, reads live `optionMeta` from Qt QML, and
     automatically enables every `kind == "checkbox"` option (respecting small opt-out
     / override lists and capping slow MCMC/bootstrap counts).
  3. `.jasp` replay: loads real `.jasp` files via `data_load` and asserts every restored
     analysis completes with populated results and zero errors/token leaks.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from jasp.dev import resolve_dev_modules
from jasp.testing import assert_no_leaked_tokens

# Integer option names that frequently control expensive resampling / MCMC loops;
# auto-capped during `everything_on` unless explicitly overridden in a recipe.
_DEFAULT_ITERATION_CAPS: dict[str, int] = {
    "samples": 60,
    "burnin": 20,
    "chains": 1,
    "mcmcSamples": 60,
    "mcmcBurnin": 20,
    "mcmcChains": 1,
    "mcmcMaxTreedepth": 6,
    "bootstrapSamples": 50,
    "ciBootstrapSamples": 50,
    "coefficientBootstrapSamples": 100,
    "postHocBootstrapSamples": 50,
    "marginalMeanBootstrapSamples": 50,
    "restrictedBootstrapSamples": 50,
    "numberOfBootstraps": 50,
    "bootstraps": 50,
    "repetitions": 50,
    "simulations": 50,
    "permutations": 50,
    "nDraws": 100,
    "draws": 100,
    "posteriorSamples": 100,
    "priorSamples": 100,
    "numSamples": 100,
    "iterations": 100,
    "adapt": 20,
    "thin": 1,
    "parallelAnalysisIterations": 20,
}


class HeadlessError(RuntimeError):
    """Raised when a headless session or RPC call fails."""


@dataclasses.dataclass
class HeadlessBinaries:
    headless_bin: Path
    orchestrator_bin: Path


@dataclasses.dataclass
class CaseOutcome:
    module: str
    analysis: str
    mode: str
    passed: bool
    duration_s: float
    tables: list[tuple[str, int]] = dataclasses.field(default_factory=list)
    plots: int = 0
    error: str = ""
    checkboxes_enabled: int = 0


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _exe_name(base: str) -> str:
    return f"{base}.exe" if os.name == "nt" else base


def resolve_headless_binaries(
    *,
    bin_dir: str | Path | None = None,
    headless_bin: str | Path | None = None,
    orchestrator_bin: str | Path | None = None,
) -> HeadlessBinaries:
    """Locate `JASPHeadless` (or fallback `JASPFrontend`) and `jasp-orchestrator`."""
    candidates: list[Path] = []
    if bin_dir is not None:
        candidates.append(Path(bin_dir))
    env_dir = os.environ.get("JASP_HEADLESS_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))

    # Search upward from cwd for jasp-desktop build trees.
    cwd = Path.cwd().resolve()
    for root in (cwd, *cwd.parents[:4]):
        for rel in ("build-headless/Desktop", "build-headless", "build/Desktop", "build"):
            p = root / rel
            if p.is_dir():
                candidates.append(p)
        build_dir = root / "build"
        if build_dir.is_dir():
            for child in sorted(build_dir.iterdir(), reverse=True):
                desk = child / "Desktop"
                if desk.is_dir():
                    candidates.append(desk)
                elif child.is_dir():
                    candidates.append(child)

    def _pick(explicit: str | Path | None, names: Sequence[str]) -> Path | None:
        if explicit is not None:
            p = Path(explicit).resolve()
            if p.is_file():
                return p
            raise FileNotFoundError(f"Explicit binary not found: {p}")
        for d in candidates:
            for name in names:
                p = d / _exe_name(name)
                if p.is_file():
                    return p.resolve()
        for name in names:
            found = shutil.which(name)
            if found:
                return Path(found).resolve()
        return None

    fe = _pick(headless_bin, ("JASPHeadless", "JASPFrontend"))
    orch = _pick(orchestrator_bin, ("jasp-orchestrator",))
    if fe is None or orch is None:
        raise FileNotFoundError(
            "Could not locate lean JASP NEO binaries "
            f"(JASPHeadless={fe}, jasp-orchestrator={orch}). "
            "Pass --bin-dir <dir> or set JASP_HEADLESS_DIR."
        )
    return HeadlessBinaries(headless_bin=fe, orchestrator_bin=orch)


def _find_default_debug_csv(module_paths: Sequence[Path]) -> Path | None:
    """Locate `debug.csv` inside module fixtures or a jasp-desktop checkout."""
    for mp in module_paths:
        for rel in ("tests/fixtures/debug.csv", "debug.csv"):
            p = mp / rel
            if p.is_file():
                return p.resolve()
    cwd = Path.cwd().resolve()
    for root in (cwd, *cwd.parents[:4]):
        p = root / "Resources" / "Data Sets" / "debug.csv"
        if p.is_file():
            return p.resolve()
    return None


def _coerce_option_values(
    raw_options: Mapping[str, Any],
    option_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Coerce shorthand recipe values into the exact wire shapes expected by Qt QML controls:
    - `kind == "variables"` with dict `shape` -> `{"types": [...], "value": ...}` (list-shaped
      controls like `pairs` / `repeatedMeasuresCells` are preserved as lists).
    - `kind == "array"` (`ComponentsList` items) -> injects default `optionKey` (`"value": "#"`,
      `"#2"`, ...) when omitted so Qt QML `ComponentsList` preserves row entries on bind, while
      skipping custom non-`"value"` array schemas (such as `summarizedGroups`).
    """
    out: dict[str, Any] = {}
    for key, val in raw_options.items():
        meta = option_meta.get(key)
        shape = meta.get("shape") if isinstance(meta, dict) else None
        if isinstance(meta, dict) and meta.get("kind") == "variables" and isinstance(shape, dict) and not isinstance(val, dict):
            allowed = list(meta.get("allowedTypes") or [])
            var_types = meta.get("variables") or {}
            single = bool(meta.get("single", False))

            def _type_for(col_name: str) -> str:
                actual = var_types.get(col_name)
                if actual in allowed:
                    return str(actual)
                if allowed:
                    return str(allowed[0])
                return str(actual or "scale")

            if isinstance(val, str):
                if not val:
                    out[key] = {"types": [], "value": "" if single else []}
                elif single:
                    out[key] = {"types": [_type_for(val)], "value": val}
                else:
                    out[key] = {"types": [_type_for(val)], "value": [val]}
            elif isinstance(val, list) and all(isinstance(v, str) for v in val):
                names = [v for v in val if v]
                if single:
                    first = names[0] if names else ""
                    out[key] = {"types": [_type_for(first)] if first else [], "value": first}
                else:
                    out[key] = {"types": [_type_for(n) for n in names], "value": names}
            else:
                out[key] = copy.deepcopy(val)
        elif (
            isinstance(meta, dict)
            and meta.get("kind") == "array"
            and isinstance(val, list)
            and val
            and all(isinstance(item, dict) for item in val)
        ):
            expects_value_key = not (
                isinstance(shape, list)
                and shape
                and isinstance(shape[0], dict)
                and "value" not in shape[0]
            )
            coerced_items: list[dict[str, Any]] = []
            for idx, item in enumerate(val):
                entry = copy.deepcopy(item)
                if expects_value_key and "value" not in entry:
                    entry["value"] = "#" if idx == 0 else f"#{idx + 1}"
                coerced_items.append(entry)
            out[key] = coerced_items
        else:
            out[key] = copy.deepcopy(val)
    return out


def build_everything_on_options(
    base_options: Mapping[str, Any],
    option_meta: Mapping[str, Any],
    *,
    skip: Sequence[str] = (),
    overrides: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], int]:
    """Build an 'everything-on' option payload from live Qt QML `optionMeta`.

    Flips every top-level `kind == "checkbox"` not listed in `skip` to `True`, applies
    safe iteration caps to expensive resampling/MCMC integer options, and then merges
    explicit `overrides`.
    """
    skip_set = set(skip)
    opts = _coerce_option_values(base_options, option_meta)
    enabled_count = 0

    for key, meta in option_meta.items():
        if not isinstance(meta, dict) or key in skip_set:
            continue
        kind = meta.get("kind")
        if kind == "checkbox":
            if key not in opts:
                if meta.get("enabled") is False:
                    continue
                opts[key] = True
                enabled_count += 1
        elif kind == "integer" and key in _DEFAULT_ITERATION_CAPS and key not in opts:
            cap = _DEFAULT_ITERATION_CAPS[key]
            lo = meta.get("min")
            hi = meta.get("max")
            if isinstance(lo, (int, float)):
                cap = max(int(lo), cap)
            if isinstance(hi, (int, float)):
                cap = min(int(hi), cap)
            opts[key] = int(cap)

    if overrides:
        coerced_overrides = _coerce_option_values(overrides, option_meta)
        opts.update(coerced_overrides)

    return opts, enabled_count


def _collect_nodes_summary(results: Mapping[str, Any]) -> tuple[list[tuple[str, int]], list[dict[str, Any]], list[dict[str, Any]], int]:
    """Walk a `neo-v2` ResultDocument dict and return `(tables, plots, errors, non_empty_other)`."""
    tables: list[tuple[str, int]] = []
    plots: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    other_content = 0

    def _walk(nodes: Any) -> None:
        nonlocal other_content
        if not isinstance(nodes, list):
            return
        for node in nodes:
            if not isinstance(node, dict):
                continue
            ntype = node.get("type")
            status = node.get("status")
            if status == "error" or ntype == "error":
                errors.append(node)
            elif ntype == "callout" and node.get("level") == "error":
                errors.append(node)
            elif ntype == "table":
                rows = node.get("rows")
                tables.append((str(node.get("id", "")), len(rows) if isinstance(rows, list) else 0))
            elif ntype in ("plot", "custom_plot"):
                spec = node.get("spec")
                if isinstance(spec, dict) and spec:
                    plots.append({"id": str(node.get("id", "")), "spec": spec})
            elif ntype in ("markdown", "report", "dataset_output", "column_output"):
                other_content += 1
            elif ntype == "callout" and node.get("id") != "hint":
                # Substantive non-hint callouts count as output only if requested; ignore bare hints.
                pass
            _walk(node.get("children"))

    _walk(results.get("nodes"))
    return tables, plots, errors, other_content


def validate_vega_lite_specs(specs: Sequence[dict[str, Any]]) -> tuple[int, int, int, str]:
    """Compile every unique Vega-Lite spec through Node `vega-lite` + `vega.parse()`.

    Returns `(unique_count, errors, warnings, detail_text)`. If Node or `vega-lite` is
    unavailable, returns `(-1, 0, 0, reason)`.
    """
    if not specs:
        return (0, 0, 0, "0 plot specs emitted")

    node_bin = shutil.which("node")
    if not node_bin:
        return (-1, 0, 0, "node not found on PATH; skipping Vega-Lite JS compile check")

    node_mods: Path | None = None
    env_np = os.environ.get("NODE_PATH", "").strip()
    if env_np:
        for seg in env_np.split(os.pathsep):
            cand = Path(seg)
            if (cand / "vega-lite").is_dir():
                node_mods = cand
                break
    if node_mods is None:
        cwd = Path.cwd().resolve()
        for root in (cwd, *cwd.parents[:4]):
            web_nm = root / "web" / "node_modules"
            if (web_nm / "vega-lite").is_dir():
                node_mods = web_nm
                break
            if web_nm.is_dir():
                for found in web_nm.rglob("vega-lite"):
                    if found.is_dir() and found.parent.name == "node_modules":
                        node_mods = found.parent
                        break
            if node_mods is not None:
                break

    if node_mods is None:
        return (-1, 0, 0, "vega-lite node_modules not found; skipping JS compile check")

    js_script = r"""
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const nodeMods = process.argv[2];
function resolveEntry(pkgDir) {
  const pkgJson = JSON.parse(fs.readFileSync(path.join(pkgDir, "package.json"), "utf8"));
  const exp = pkgJson.exports;
  let rel = null;
  if (typeof exp === "string") rel = exp;
  else if (exp && typeof exp === "object") {
    const root = exp["."] ?? exp;
    if (typeof root === "string") rel = root;
    else if (root && typeof root === "object") rel = root.import || root.default || root.require;
  }
  rel = rel || pkgJson.module || pkgJson.main || "index.js";
  return pathToFileURL(path.join(pkgDir, rel)).href;
}

const vlMod = await import(resolveEntry(path.join(nodeMods, "vega-lite")));
const vegaMod = await import(resolveEntry(path.join(nodeMods, "vega")));
const vl = vlMod.compile ? vlMod : vlMod.default;
const vega = vegaMod.parse ? vegaMod : vegaMod.default;

const items = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
let errs = 0, warns = 0, checked = 0;
const seen = new Set();
const msgs = [];
for (const it of items) {
  const sig = JSON.stringify(it.spec);
  if (seen.has(sig)) continue;
  seen.add(sig);
  checked++;
  const logger = {
    level: () => 4,
    warn: (...a) => { warns++; msgs.push("VL WARN " + it.label + " " + it.id + ": " + a.join(" ")); },
    error: (...a) => { errs++; msgs.push("VL ERR  " + it.label + " " + it.id + ": " + a.join(" ")); },
    info: () => {},
    debug: () => {}
  };
  try {
    const compiled = vl.compile(it.spec, { logger });
    vega.parse(compiled.spec);
  } catch (e) {
    errs++;
    msgs.push("VL EXCEPTION " + it.label + " " + it.id + ": " + e.message);
  }
}
console.log(JSON.stringify({ checked, errs, warns, msgs: msgs.slice(0, 50) }));
"""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        json.dump(list(specs), fh)
        spec_path = fh.name

    try:
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", js_script, spec_path, str(node_mods)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            return (0, 1, 0, f"node exited {proc.returncode}: {proc.stderr.strip()}")
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        return (
            int(data["checked"]),
            int(data["errs"]),
            int(data["warns"]),
            "\n".join(data.get("msgs") or []),
        )
    finally:
        try:
            os.unlink(spec_path)
        except OSError:
            pass


class HeadlessSession:
    """Isolated `jasp-orchestrator` + `JASPHeadless` + live-attached `jasp.dev` session."""

    def __init__(
        self,
        *,
        binaries: HeadlessBinaries,
        module_paths: Sequence[Path],
        python_bin: str | Path | None = None,
        startup_timeout_s: float = 30.0,
    ) -> None:
        self.binaries = binaries
        self.module_paths = [Path(p).resolve() for p in module_paths]
        self.python_bin = str(python_bin or sys.executable)
        self.startup_timeout_s = startup_timeout_s

        self._tmp_dir: str | None = None
        self._procs: list[tuple[str, subprocess.Popen[bytes]]] = []
        self._log_files: list[Any] = []
        self._rpc_port: int = 0
        self._rpc_id: int = 0
        self._loaded_data_path: str | None = None
        self.expected_modules: dict[str, Path] = {}
        self.orch_url: str = ""
        self.worker_url: str = ""

    def __enter__(self) -> "HeadlessSession":
        for mp in self.module_paths:
            resolved = resolve_dev_modules(module_paths=[mp])
            for mod_name in resolved:
                self.expected_modules[mod_name] = mp

        self._tmp_dir = tempfile.mkdtemp(prefix="jasp_headless_test_")
        orch_port = 0
        worker_port = 0
        if os.name == "nt":
            orch_port = _find_free_port()
            worker_port = _find_free_port()
            while worker_port == orch_port:
                worker_port = _find_free_port()
            orch_url = f"tcp://127.0.0.1:{orch_port}"
            worker_url = f"tcp://127.0.0.1:{worker_port}"
        else:
            orch_url = f"ipc://{self._tmp_dir}/orch.sock"
            worker_url = f"ipc://{self._tmp_dir}/worker.sock"
        self.orch_url = orch_url
        self.worker_url = worker_url
        empty_mods = os.path.join(self._tmp_dir, "empty_mods")
        xdg_data = os.path.join(self._tmp_dir, "xdg_data")
        os.makedirs(empty_mods, exist_ok=True)
        os.makedirs(xdg_data, exist_ok=True)
        self._rpc_port = _find_free_port()

        env = os.environ.copy()
        env.update(
            {
                "JASP_ORCH_URL": orch_url,
                "JASP_ORCH_WORKER_URL": worker_url,
                "JASP_ORCH_DEV_WORKER_URL": "off",
                "JASP_ORCH_PYTHON_MODULES_DIR": "off",
                "JASP_ORCH_USER_MODULES_DIR": empty_mods,
                "JASP_ORCH_DERIVE_SCRIPT": "off",
                "JASP_ORCH_PREWARM": "0",
                "XDG_DATA_HOME": xdg_data,
            }
        )
        if os.name == "nt":
            env.setdefault("JASP_ORCH_SANDBOX", "off")

        def _spawn(name: str, argv: list[str]) -> subprocess.Popen[bytes]:
            lf = open(os.path.join(self._tmp_dir or ".", f"{name}.log"), "wb")
            self._log_files.append(lf)
            popen_kwargs: dict[str, Any] = {}
            if os.name == "nt":
                popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                popen_kwargs["start_new_session"] = True
            proc = subprocess.Popen(
                argv,
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                **popen_kwargs,
            )
            self._procs.append((name, proc))
            return proc

        def _tcp_ready(port: int) -> bool:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    return True
            except OSError:
                return False

        def _orch_ready() -> bool:
            if os.name == "nt":
                return _tcp_ready(orch_port) and _tcp_ready(worker_port)
            return os.path.exists(f"{self._tmp_dir}/orch.sock") and os.path.exists(
                f"{self._tmp_dir}/worker.sock"
            )

        try:
            p_orch = _spawn("orchestrator", [str(self.binaries.orchestrator_bin)])
            t0 = time.time()
            while not _orch_ready():
                if p_orch.poll() is not None:
                    raise HeadlessError(
                        f"jasp-orchestrator exited ({p_orch.returncode}):\n{self.read_log('orchestrator')}"
                    )
                if time.time() - t0 > self.startup_timeout_s:
                    raise HeadlessError(f"jasp-orchestrator socket timeout:\n{self.read_log('orchestrator')}")
                time.sleep(0.05)

            p_dev: subprocess.Popen[bytes] | None = None
            if self.module_paths:
                dev_argv = [self.python_bin, "-m", "jasp.dev", "--url", worker_url]
                for mp in self.module_paths:
                    dev_argv.extend(["--path", str(mp)])
                p_dev = _spawn("jasp-dev", dev_argv)

            p_fe = _spawn("JASPHeadless", [str(self.binaries.headless_bin), f"--rpcPort={self._rpc_port}"])
            t1 = time.time()
            while True:
                if p_fe.poll() is not None:
                    raise HeadlessError(
                        f"JASPHeadless exited ({p_fe.returncode}):\n{self.read_log('JASPHeadless')}"
                    )
                try:
                    if self.rpc("ping", {}, timeout_s=5.0).get("message") == "pong":
                        break
                except Exception:
                    pass
                if time.time() - t1 > self.startup_timeout_s:
                    raise HeadlessError(f"JASPHeadless ping timeout:\n{self.read_log('JASPHeadless')}")
                time.sleep(0.05)

            # Wait for all live-attached modules to register and appear in `modules_list`.
            expected = set(self.expected_modules)
            t2 = time.time()
            seen: set[str] = set()
            while expected and time.time() - t2 < self.startup_timeout_s:
                if p_dev is not None and p_dev.poll() is not None:
                    raise HeadlessError(
                        f"jasp-dev exited ({p_dev.returncode}):\n{self.read_log('jasp-dev')}"
                    )
                ml = self.rpc("modules_list", {}, timeout_s=15.0)
                seen = {str(m.get("name", "")) for m in (ml.get("modules") or []) if isinstance(m, dict)}
                if expected.issubset(seen):
                    break
                time.sleep(0.1)
            missing = sorted(expected - seen)
            if missing:
                raise HeadlessError(
                    f"Live-attached modules did not appear in JASPHeadless: {missing} (seen={sorted(seen)})\n"
                    f"--- jasp-dev log ---\n{self.read_log('jasp-dev')[-1500:]}"
                )
            return self
        except Exception:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for _name, proc in reversed(self._procs):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        self._procs.clear()
        for lf in self._log_files:
            try:
                lf.close()
            except Exception:
                pass
        self._log_files.clear()
        if self._tmp_dir:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None

    def read_log(self, name: str) -> str:
        if not self._tmp_dir:
            return ""
        p = Path(self._tmp_dir) / f"{name}.log"
        return p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""

    def rpc(self, method: str, params: Mapping[str, Any], *, timeout_s: float = 90.0) -> dict[str, Any]:
        self._rpc_id += 1
        payload = json.dumps(
            {"jsonrpc": "2.0", "id": self._rpc_id, "method": method, "params": dict(params)}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self._rpc_port}/rpc",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.load(resp)
        except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
            raise HeadlessError(f"RPC {method} transport error: {exc}") from exc
        if "error" in body:
            raise HeadlessError(f"RPC {method} error: {body['error']}")
        res = body.get("result")
        return res if isinstance(res, dict) else {}

    def ensure_data_loaded(self, csv_path: Path, *, force: bool = False) -> dict[str, Any]:
        resolved = str(csv_path.resolve())
        if not force and self._loaded_data_path == resolved:
            return {}
        res = self.rpc("data_load", {"path": resolved, "wait": True, "timeoutMs": 30000}, timeout_s=45.0)
        if not res.get("loaded"):
            raise HeadlessError(f"data_load failed for {resolved}: {res}")
        if "jasp_enc_hex_" in json.dumps(res):
            raise HeadlessError(f"D11 token leaked in data_load response for {resolved}")
        self._loaded_data_path = resolved
        return res

    def run_analysis_case(
        self,
        *,
        module: str,
        analysis: str,
        mode: str,
        raw_options: Mapping[str, Any],
        dataset_path: Path | None,
        timeout_s: float = 90.0,
        everything_on_skip: Sequence[str] = (),
        everything_on_overrides: Mapping[str, Any] | None = None,
        allow_plot_only: bool = False,
        allow_empty_tables: bool = False,
        collected_plots: list[dict[str, Any]] | None = None,
    ) -> CaseOutcome:
        t0 = time.time()
        analysis_id: int | None = None
        checkboxes_enabled = 0
        try:
            if dataset_path is not None:
                self.ensure_data_loaded(dataset_path)

            created = self.rpc("analysis_create", {"module": module, "analysis": analysis}, timeout_s=30.0)
            if "jasp_enc_hex_" in json.dumps(created):
                raise HeadlessError("D11 token leaked in analysis_create response")
            analysis_id = created.get("analysisId")
            if analysis_id is None:
                raise HeadlessError(f"analysis_create missing analysisId: {created}")
            create_meta = created.get("optionMeta") or {}
            if not isinstance(create_meta, dict):
                create_meta = {}

            if mode == "everything_on":
                # First apply minimal variables so Qt QML enables dependent checkboxes in optionMeta.
                min_opts = _coerce_option_values(raw_options, create_meta)
                if min_opts:
                    r_min = self.rpc(
                        "analysis_run",
                        {
                            "analysisId": analysis_id,
                            "options": min_opts,
                            "wait": True,
                            "timeoutMs": int(min(55.0, timeout_s) * 1000),
                            "optionMetaDelta": False,
                        },
                        timeout_s=timeout_s + 15.0,
                    )
                    meta_for_all = r_min.get("optionMeta") or create_meta
                else:
                    meta_for_all = create_meta
                run_opts, checkboxes_enabled = build_everything_on_options(
                    raw_options,
                    meta_for_all,
                    skip=everything_on_skip,
                    overrides=everything_on_overrides,
                )
            else:
                run_opts = _coerce_option_values(raw_options, create_meta)

            deadline = time.time() + timeout_s
            resp = self.rpc(
                "analysis_run",
                {
                    "analysisId": analysis_id,
                    "options": run_opts,
                    "wait": True,
                    "timeoutMs": int(min(55.0, max(5.0, deadline - time.time())) * 1000),
                },
                timeout_s=min(75.0, timeout_s + 15.0),
            )
            while resp.get("status") in ("running", "empty"):
                rem = deadline - time.time()
                if rem <= 0:
                    raise HeadlessError(f"timeout after {timeout_s:.0f}s")
                time.sleep(0.15)
                resp = self.rpc(
                    "analysis_results",
                    {"analysisId": analysis_id, "wait": True, "timeoutMs": int(min(55.0, rem) * 1000)},
                    timeout_s=min(75.0, rem + 15.0),
                )

            status = resp.get("status")
            if status != "complete":
                msg = resp.get("message") or ""
                res_err = (resp.get("results") or {}).get("errorMessage", "") if isinstance(resp.get("results"), dict) else ""
                raise HeadlessError(f"status={status!r} {msg} {res_err}".strip())

            # Verify zero D11 hex tokens leaked in RPC options/optionMeta, and zero leaked into user-visible results.
            rpc_meta_envelope = {k: v for k, v in resp.items() if k != "results"}
            if "jasp_enc_hex_" in json.dumps(rpc_meta_envelope):
                raise HeadlessError("D11 token leaked in RPC options/optionMeta response")

            results = resp.get("results")
            if not isinstance(results, dict) or not results:
                raise HeadlessError("status='complete' but results dict is missing/empty")

            try:
                assert_no_leaked_tokens(results)
            except AssertionError as exc:
                raise HeadlessError(f"D11 token leaked in user-visible results: {exc}") from exc

            tables, plots, errors, other_content = _collect_nodes_summary(results)
            if errors:
                err_txt = "; ".join(
                    f"{e.get('id', '?')}: {e.get('message') or e.get('content') or e}" for e in errors[:3]
                )
                raise HeadlessError(f"error node(s) in results: {err_txt[:400]}")

            has_populated_table = any(cnt > 0 for _, cnt in tables)
            if not allow_empty_tables and not has_populated_table:
                if allow_plot_only and (len(plots) > 0 or other_content > 0):
                    pass
                else:
                    hint_nodes = [
                        n.get("content", "")
                        for n in (results.get("nodes") or [])
                        if isinstance(n, dict) and n.get("type") == "callout"
                    ]
                    raise HeadlessError(
                        f"no populated table rows (tables={tables}, plots={len(plots)}, hints={hint_nodes[:2]})"
                    )

            if collected_plots is not None:
                for p in plots:
                    collected_plots.append(
                        {"label": f"{module}/{analysis}[{mode}]", "id": p["id"], "spec": p["spec"]}
                    )

            return CaseOutcome(
                module=module,
                analysis=analysis,
                mode=mode,
                passed=True,
                duration_s=time.time() - t0,
                tables=tables,
                plots=len(plots),
                checkboxes_enabled=checkboxes_enabled,
            )
        except Exception as exc:
            return CaseOutcome(
                module=module,
                analysis=analysis,
                mode=mode,
                passed=False,
                duration_s=time.time() - t0,
                error=str(exc),
                checkboxes_enabled=checkboxes_enabled,
            )
        finally:
            if analysis_id is not None:
                try:
                    self.rpc("analysis_remove", {"analysisId": analysis_id}, timeout_s=15.0)
                except Exception:
                    pass

    def replay_jasp_file(
        self,
        jasp_path: Path,
        *,
        timeout_s: float = 90.0,
        collected_plots: list[dict[str, Any]] | None = None,
    ) -> list[CaseOutcome]:
        """Load a `.jasp` workspace via `data_load` and validate every restored analysis."""
        resolved = jasp_path.resolve()
        self._loaded_data_path = None
        t0 = time.time()
        try:
            self.rpc("data_load", {"path": str(resolved), "wait": True, "timeoutMs": 30000}, timeout_s=45.0)
            listed = self.rpc("analyses_list", {}, timeout_s=15.0)
            analyses = listed.get("analyses") or []
            if not analyses:
                return [
                    CaseOutcome(
                        module="jasp-file",
                        analysis=resolved.name,
                        mode="jasp",
                        passed=False,
                        duration_s=time.time() - t0,
                        error=f"No analyses restored from {resolved.name}",
                    )
                ]

            ids = [int(a["id"]) for a in analyses]
            deadline = time.time() + timeout_s
            state: dict[str, Any] = {}
            while True:
                state = self.rpc(
                    "get_analyses_state",
                    {
                        "analysisIds": ids,
                        "include_options": True,
                        "include_results": True,
                        "options_meta_diff": False,
                    },
                    timeout_s=30.0,
                )
                entries = state.get("analyses") or []
                if all(e.get("status") not in ("running", "empty") for e in entries):
                    break
                if time.time() > deadline:
                    break
                time.sleep(0.2)

            outcomes: list[CaseOutcome] = []
            for entry in state.get("analyses") or []:
                mod = str(entry.get("module", "?"))
                ana = str(entry.get("name", "?"))
                st = entry.get("status")
                res = entry.get("results") or {}
                if st != "complete":
                    outcomes.append(
                        CaseOutcome(
                            module=mod,
                            analysis=f"{resolved.name}:{ana}",
                            mode="jasp",
                            passed=False,
                            duration_s=time.time() - t0,
                            error=f"status={st!r}",
                        )
                    )
                    continue
                rpc_meta_entry = {k: v for k, v in entry.items() if k != "results"}
                if "jasp_enc_hex_" in json.dumps(rpc_meta_entry):
                    outcomes.append(
                        CaseOutcome(
                            module=mod,
                            analysis=f"{resolved.name}:{ana}",
                            mode="jasp",
                            passed=False,
                            duration_s=time.time() - t0,
                            error="D11 token leaked in restored options/optionMeta",
                        )
                    )
                    continue
                try:
                    if isinstance(res, dict):
                        assert_no_leaked_tokens(res)
                except AssertionError as exc:
                    outcomes.append(
                        CaseOutcome(
                            module=mod,
                            analysis=f"{resolved.name}:{ana}",
                            mode="jasp",
                            passed=False,
                            duration_s=time.time() - t0,
                            error=f"D11 token leaked in restored results: {exc}",
                        )
                    )
                    continue
                tables, plots, errors, other_content = _collect_nodes_summary(res if isinstance(res, dict) else {})
                if errors:
                    outcomes.append(
                        CaseOutcome(
                            module=mod,
                            analysis=f"{resolved.name}:{ana}",
                            mode="jasp",
                            passed=False,
                            duration_s=time.time() - t0,
                            error=f"error nodes: {errors[:2]}",
                        )
                    )
                    continue
                if collected_plots is not None:
                    for p in plots:
                        collected_plots.append(
                            {"label": f"{resolved.name}:{mod}/{ana}", "id": p["id"], "spec": p["spec"]}
                        )
                outcomes.append(
                    CaseOutcome(
                        module=mod,
                        analysis=f"{resolved.name}:{ana}",
                        mode="jasp",
                        passed=bool(any(c > 0 for _, c in tables) or plots or other_content),
                        duration_s=time.time() - t0,
                        tables=tables,
                        plots=len(plots),
                        error="" if (any(c > 0 for _, c in tables) or plots or other_content) else "empty restored results",
                    )
                )
            return outcomes
        except Exception as exc:
            return [
                CaseOutcome(
                    module="jasp-file",
                    analysis=resolved.name,
                    mode="jasp",
                    passed=False,
                    duration_s=time.time() - t0,
                    error=str(exc),
                )
            ]


def _resolve_recipe_dataset(
    dataset_name: str | None,
    module_root: Path,
    fallback_debug_csv: Path | None,
) -> Path | None:
    if dataset_name is None:
        return None
    if not dataset_name:
        return fallback_debug_csv
    p = Path(dataset_name)
    if p.is_absolute() and p.is_file():
        return p
    for cand in (
        module_root / "tests" / "fixtures" / dataset_name,
        module_root / dataset_name,
    ):
        if cand.is_file():
            return cand.resolve()
    if dataset_name == "debug.csv" and fallback_debug_csv is not None:
        return fallback_debug_csv
    raise FileNotFoundError(f"Recipe dataset '{dataset_name}' not found under {module_root}")


def run_headless_suite(
    *,
    module_paths: Sequence[str | Path],
    binaries: HeadlessBinaries | None = None,
    bin_dir: str | Path | None = None,
    mode: str = "both",
    analysis_filter: Sequence[str] | None = None,
    jasp_files: Sequence[str | Path] = (),
    timeout_s: float = 90.0,
    check_vega_lite: bool = True,
    verbose: bool = True,
) -> tuple[list[CaseOutcome], tuple[int, int, int, str]]:
    """Run live-attach headless E2E tests for one or more Python NG module checkouts."""
    mod_paths = [Path(p).resolve() for p in module_paths]
    bins = binaries or resolve_headless_binaries(bin_dir=bin_dir)
    fallback_csv = _find_default_debug_csv(mod_paths)
    allowed_analyses = set(analysis_filter) if analysis_filter else None
    modes = ("minimal", "everything_on") if mode == "both" else (mode,)

    outcomes: list[CaseOutcome] = []
    collected_plots: list[dict[str, Any]] = []

    with HeadlessSession(binaries=bins, module_paths=mod_paths) as session:
        # Discover which analyses each attached module exposes so we verify 100% recipe coverage.
        ml = session.rpc("modules_list", {})
        live_analyses: dict[str, list[str]] = {}
        for entry in ml.get("modules") or []:
            if isinstance(entry, dict) and entry.get("name"):
                live_analyses[str(entry["name"])] = [
                    str(a["name"]) for a in (entry.get("analyses") or []) if isinstance(a, dict) and a.get("name")
                ]

        for mod_name, mod_root in session.expected_modules.items():
            recipe_file = mod_root / "tests" / "fixtures" / "headless_recipes.json"
            if not recipe_file.is_file():
                raise FileNotFoundError(
                    f"Missing recipe manifest {recipe_file} for module {mod_name}. "
                    "Add a headless_recipes.json defining minimal valid inputs per analysis."
                )
            spec = json.loads(recipe_file.read_text(encoding="utf-8"))
            default_ds_name = spec.get("default_dataset", "debug.csv")
            recipes: dict[str, Any] = spec.get("analyses") or {}

            # Ensure every live analysis exposed by QML Description.qml has a recipe (unless filtered).
            for live_name in live_analyses.get(mod_name, []):
                if allowed_analyses is not None and live_name not in allowed_analyses:
                    continue
                if live_name not in recipes:
                    outcomes.append(
                        CaseOutcome(
                            module=mod_name,
                            analysis=live_name,
                            mode="recipe",
                            passed=False,
                            duration_s=0.0,
                            error=f"Missing entry for '{live_name}' in {recipe_file.name}",
                        )
                    )

            for ana_name, cfg in recipes.items():
                if allowed_analyses is not None and ana_name not in allowed_analyses:
                    continue
                if not isinstance(cfg, dict):
                    continue
                if cfg.get("skip"):
                    continue

                ds_spec = cfg.get("dataset", default_ds_name)
                ds_path = _resolve_recipe_dataset(ds_spec, mod_root, fallback_csv)
                raw_opts = cfg.get("options") or {}
                eo_skip = cfg.get("everything_on_skip") or []
                eo_overrides = cfg.get("everything_on_overrides") or {}
                allow_plot_only = bool(cfg.get("allow_plot_only", False))
                allow_empty_tables = bool(cfg.get("allow_empty_tables", False))
                case_timeout = float(cfg.get("timeout_s", timeout_s))

                for m in modes:
                    if m == "everything_on" and cfg.get("skip_everything_on"):
                        continue
                    out = session.run_analysis_case(
                        module=mod_name,
                        analysis=ana_name,
                        mode=m,
                        raw_options=raw_opts,
                        dataset_path=ds_path,
                        timeout_s=case_timeout,
                        everything_on_skip=eo_skip,
                        everything_on_overrides=eo_overrides,
                        allow_plot_only=allow_plot_only,
                        allow_empty_tables=allow_empty_tables,
                        collected_plots=collected_plots,
                    )
                    outcomes.append(out)
                    if verbose:
                        tag = "PASS" if out.passed else "FAIL"
                        extra = f"tables={len(out.tables)}({sum(c for _, c in out.tables)} rows), plots={out.plots}"
                        if m == "everything_on":
                            extra += f", +cb={out.checkboxes_enabled}"
                        detail = extra if out.passed else out.error
                        print(f"  [{tag}] {mod_name}/{ana_name} [{m}] ({out.duration_s:.2f}s) — {detail}", flush=True)

        # Optional `.jasp` file replay
        expanded_jasp: list[Path] = []
        for jf in jasp_files:
            jp = Path(jf).resolve()
            if jp.is_dir():
                expanded_jasp.extend(sorted(jp.glob("*.jasp")))
            elif jp.is_file():
                expanded_jasp.append(jp)
        for jp in expanded_jasp:
            j_outs = session.replay_jasp_file(jp, timeout_s=timeout_s, collected_plots=collected_plots)
            outcomes.extend(j_outs)
            if verbose:
                for out in j_outs:
                    tag = "PASS" if out.passed else "FAIL"
                    print(
                        f"  [{tag}] {out.module}/{out.analysis} [jasp] ({out.duration_s:.2f}s) — "
                        f"{'ok' if out.passed else out.error}",
                        flush=True,
                    )

    vl_result = validate_vega_lite_specs(collected_plots) if check_vega_lite else (-1, 0, 0, "skipped (--no-vl-check)")
    return outcomes, vl_result


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jasp-test-headless",
        description="Live-attach headless E2E test runner for NEO JASP Python modules using JASPHeadless.",
    )
    parser.add_argument(
        "-p",
        "--module-path",
        action="append",
        dest="module_paths",
        required=True,
        help="Path to a Python NG module directory containing pyproject.toml (repeatable).",
    )
    parser.add_argument(
        "--bin-dir",
        default=None,
        help="Directory containing JASPHeadless + jasp-orchestrator (or set JASP_HEADLESS_DIR).",
    )
    parser.add_argument(
        "--mode",
        choices=("minimal", "everything_on", "both"),
        default="both",
        help="Which recipe modes to run (default: both).",
    )
    parser.add_argument(
        "-a",
        "--analysis",
        action="append",
        dest="analyses",
        default=None,
        help="Restrict to specific analysis function name(s) (repeatable).",
    )
    parser.add_argument(
        "--jasp",
        action="append",
        dest="jasp_files",
        default=[],
        help="Replay a .jasp file or directory of .jasp files (repeatable).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=90.0,
        help="Per-analysis timeout in seconds (default: 90).",
    )
    parser.add_argument(
        "--no-vl-check",
        action="store_true",
        help="Skip Node Vega-Lite v6 + Vega compilation check.",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Write a structured JSON report to this path.",
    )
    args = parser.parse_args(argv)

    outcomes, vl_result = run_headless_suite(
        module_paths=args.module_paths,
        bin_dir=args.bin_dir,
        mode=args.mode,
        analysis_filter=args.analyses,
        jasp_files=args.jasp_files,
        timeout_s=args.timeout,
        check_vega_lite=not args.no_vl_check,
        verbose=True,
    )

    passed = sum(1 for o in outcomes if o.passed)
    failed = [o for o in outcomes if not o.passed]
    vl_checked, vl_errs, vl_warns, vl_msg = vl_result

    print("\n=== JASPHeadless Live-Attach E2E Summary ===", flush=True)
    print(f"Cases: {passed}/{len(outcomes)} passed, {len(failed)} failed", flush=True)
    if vl_checked >= 0:
        print(f"Vega-Lite v6 + Vega: {vl_checked} unique spec(s), {vl_errs} error(s), {vl_warns} warning(s)", flush=True)
        if vl_msg:
            print(vl_msg, flush=True)
    else:
        print(f"Vega-Lite v6 + Vega: {vl_msg}", flush=True)

    if failed:
        print("\nFailures:", flush=True)
        for o in failed:
            print(f"  - {o.module}/{o.analysis} [{o.mode}]: {o.error}", flush=True)

    if args.report:
        Path(args.report).write_text(
            json.dumps(
                {
                    "passed": passed,
                    "failed": len(failed),
                    "total": len(outcomes),
                    "vega_lite": {
                        "checked": vl_checked,
                        "errors": vl_errs,
                        "warnings": vl_warns,
                        "detail": vl_msg,
                    },
                    "outcomes": [dataclasses.asdict(o) for o in outcomes],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return 0 if (not failed and vl_errs == 0 and vl_warns == 0) else 1


if __name__ == "__main__":
    raise SystemExit(cli_main())
