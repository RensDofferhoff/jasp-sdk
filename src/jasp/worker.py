"""NEO JASP Python Analysis Worker (`python -m jasp.worker`).

Speaks the exact NNG wire protocol of `jasp-orchestrator`:
  - Framing: `[u32 BE json_len][UTF-8 JSON][optional binary tail]`
  - Control handshake: `Req0` -> `register` -> `register_ack { ok, runner_id, channel_url }`
  - Data channel: `Pair1` -> `activity` (pull ready) <-> `work` / `abort` / `result` (streaming & terminal)
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import math
import os
import pdb
import queue
import re
import signal
import struct
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import polars as pl
from pydantic import BaseModel, ValidationError

from jasp.cache import LocalDiskCas
from jasp.custom_plots import render_saved_plot_recipe
from jasp.data import Dataset
from jasp.module import JaspModule, LazyJaspModule, discover_module_handles
from jasp.options import OptionError, OptionValidationError
from jasp.results import CalloutNode, NodeError, ResultDocument
from jasp.runtime import (
    CancelledError,
    ProgressEvent,
    StepStats,
    _inspect_analysis_signature,
    run_analysis,
)

FRAME_HEADER = struct.Struct(">I")
_TCP_URL_RE = re.compile(r"^tcp://(\[[^\]]+\]|[^:/]+):([0-9]+)$")
_IDLE_PREWARM_MODULES: tuple[str, ...] = ("jasp_graphs", "scipy.stats")


def _sdk_version() -> str:
    try:
        return importlib.metadata.version("jasp-sdk")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0"


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, float):
        if math.isnan(val):
            return "NaN"
        if math.isinf(val):
            return "Inf" if val > 0 else "-Inf"
        return val
    if isinstance(val, dict):
        return {k: _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_sanitize_json_value(v) for v in val]
    return val


def _doc_to_wire_dict(doc: ResultDocument) -> dict[str, Any]:
    return _sanitize_json_value(doc.model_dump(mode="json", exclude_none=True))


def pack_frame(payload: dict[str, Any], binary: bytes = b"") -> bytes:
    """Serialize a wire envelope into `[u32 BE json_len][JSON][binary]`."""
    raw_json = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return FRAME_HEADER.pack(len(raw_json)) + raw_json + binary


def unpack_frame(raw: bytes) -> tuple[dict[str, Any], bytes]:
    """Decode `[u32 BE json_len][JSON][binary]` into `(envelope_dict, binary_tail)`."""
    if len(raw) < 4:
        raise ValueError(f"Frame too short ({len(raw)} bytes)")
    (json_len,) = FRAME_HEADER.unpack_from(raw, 0)
    end = 4 + json_len
    if len(raw) < end:
        raise ValueError(f"Frame truncated: header claims {json_len} JSON bytes, got {len(raw) - 4}")
    msg = json.loads(raw[4:end].decode("utf-8"))
    return msg, raw[end:]


def _dir_to_file_uri(path: Path) -> str:
    uri = path.resolve().as_uri()
    return uri if uri.endswith("/") else uri + "/"


def normalize_nng_url(url: str) -> str:
    """Normalize an NNG URL for `pynng` (default NNG v1 expects `ipc://`, not `winpipe://`)."""
    cleaned = url.strip()
    if cleaned.startswith("winpipe://"):
        return "ipc://" + cleaned[len("winpipe://") :]
    return cleaned


def resolve_channel_url(channel_url: str, control_url: str) -> str:
    """Rewrite wildcard TCP data-channel hosts (`0.0.0.0` / `[::]`) to match `control_url`.

    Mirrors `jaspRunner::resolve_channel_url()` so remote, Docker, and WSL attaches work
    seamlessly when the orchestrator's dev TCP listener binds a wildcard address.
    """
    ch = channel_url.strip()
    if ch.startswith("tcp://0.0.0.0:") or ch.startswith("tcp://[::]:"):
        m_ctrl = _TCP_URL_RE.match(control_url.strip())
        m_ch = _TCP_URL_RE.match(ch)
        if m_ctrl and m_ch:
            return f"tcp://{m_ctrl.group(1)}:{m_ch.group(2)}"
    return ch


def _default_orch_roots(
    orch_root: str | Path | None = None,
    *,
    platform_name: str | None = None,
    env: dict[str, str] | None = None,
    home: Path | None = None,
    temp_dir: Path | None = None,
) -> list[Path]:
    env_map = env if env is not None else os.environ
    plat = platform_name if platform_name is not None else sys.platform
    home_dir = home if home is not None else Path.home()
    tmp_dir = temp_dir if temp_dir is not None else Path(tempfile.gettempdir())

    roots: list[Path] = []
    explicit = str(orch_root).strip() if orch_root is not None else env_map.get("JASP_ORCH_DIR_ROOT", "").strip()
    if explicit:
        roots.append(Path(explicit))
    else:
        if plat == "win32":
            local_app = env_map.get("LOCALAPPDATA", "").strip()
            if local_app:
                roots.append(Path(local_app) / "JASP" / "orchestrator")
        elif plat == "darwin":
            roots.append(home_dir / "Library" / "Application Support" / "JASP" / "orchestrator")
        else:
            xdg_data = env_map.get("XDG_DATA_HOME", "").strip()
            base_data = Path(xdg_data) if xdg_data else (home_dir / ".local" / "share")
            roots.append(base_data / "JASP" / "orchestrator")
        roots.append(tmp_dir / "jasp-orchestrator")
    return roots


def discover_worker_url(
    orch_root: str | Path | None = None,
    *,
    platform_name: str | None = None,
    env: dict[str, str] | None = None,
    home: Path | None = None,
    temp_dir: Path | None = None,
) -> str:
    """Resolve the running orchestrator worker control URL across Linux, macOS, and Windows.

    Lookup order (matching `jaspRunner::discover_worker_url()`):
      1. `JASP_ORCH_WORKER_URL`, then `JASP_ORCH_URL` environment variables.
      2. `<orch_root>/worker-url` written by `jasp-orchestrator` on startup.
      3. Windows fallback: `ipc://jasp-orch-worker`.
      4. Unix fallback: `<orch_root>/s/worker-ctrl.sock` if present.
    """
    env_map = env if env is not None else os.environ
    plat = platform_name if platform_name is not None else sys.platform

    for key in ("JASP_ORCH_WORKER_URL", "JASP_ORCH_URL"):
        env_url = env_map.get(key, "").strip()
        if env_url:
            return env_url

    roots = _default_orch_roots(
        orch_root,
        platform_name=plat,
        env=dict(env_map),
        home=home,
        temp_dir=temp_dir,
    )

    for root in roots:
        url_file = root / "worker-url"
        if url_file.is_file():
            url = url_file.read_text(encoding="utf-8").strip()
            if url:
                return url

    if plat == "win32":
        return "ipc://jasp-orch-worker"

    for root in roots:
        sock_path = root / "s" / "worker-ctrl.sock"
        if sock_path.exists():
            return f"ipc://{sock_path}"

    searched = "\n  ".join(str(r / "worker-url") for r in roots)
    raise RuntimeError(
        "Could not auto-discover a running JASP orchestrator worker endpoint.\n"
        f"Checked:\n  {searched}\n"
        "Make sure JASP / jasp-orchestrator is running, or copy the URL from\n"
        "JASP -> Preferences -> Advanced -> Developer mode and pass it explicitly:\n"
        '  jasp-dev --url "ipc:///..."   or   jasp.attach_dev_session("tcp://127.0.0.1:9556")'
    )


def _resolve_datasets_from_work(work: dict[str, Any]) -> dict[str, Dataset]:
    """Resolve all input datasets from `view_refs` (preferred per slot / dataset_id) and `dataset_paths`.

    When `dataset_slots` (`slot_name -> dataset_id`) is present, returns `{slot_name: Dataset}`
    preserving slot bindings — including independent per-slot filtered `view_refs` even when
    multiple slots bind the same underlying dataset (self-join with distinct per-slot filters).
    Otherwise returns `{dataset_id: Dataset}` in envelope order (empty dict for 0-input works).
    """
    by_id: dict[str, Dataset] = {}
    by_slot: dict[str, Dataset] = {}
    by_path_key: dict[tuple[str, str], Dataset] = {}

    def _open_ds(ds_id: str, path_str: str) -> Dataset:
        key = (ds_id, path_str)
        existing = by_path_key.get(key)
        if existing is not None:
            return existing
        # Do NOT pass `view_id` as `filter_hash`: `view_id` hashes the entire requested
        # column list, so removing/adding another dependent variable mints a new `view_id`
        # even when untouched columns and the active row filter are identical. Row/filter
        # identity is carried directly by the `jasp-table-v3` manifest's `view.row_mask_hash`.
        ds = Dataset(Path(path_str), dataset_id=ds_id)
        by_path_key[key] = ds
        return ds

    view_refs = work.get("view_refs")
    if isinstance(view_refs, list):
        for ref in view_refs:
            if isinstance(ref, dict) and ref.get("path"):
                ds_id = str(ref.get("dataset_id") or "ds-1")
                ds = _open_ds(ds_id, str(ref["path"]))
                slot = ref.get("slot")
                if isinstance(slot, str) and slot:
                    by_slot[slot] = ds
                if ds_id not in by_id:
                    by_id[ds_id] = ds

    dataset_paths = work.get("dataset_paths")
    if isinstance(dataset_paths, dict):
        for raw_id, path_str in dataset_paths.items():
            ds_id = str(raw_id)
            if path_str and ds_id not in by_id:
                by_id[ds_id] = _open_ds(ds_id, str(path_str))

    dataset_slots = work.get("dataset_slots")
    if isinstance(dataset_slots, dict) and dataset_slots:
        slotted: dict[str, Dataset] = {}
        for slot_name, raw_id in dataset_slots.items():
            slot_key = str(slot_name)
            ds_id = str(raw_id)
            if slot_key in by_slot:
                slotted[slot_key] = by_slot[slot_key]
            elif ds_id in by_id:
                slotted[slot_key] = by_id[ds_id]
        return slotted

    return by_id


def _decode_error_across_datasets(text: str, datasets: list[Dataset]) -> str:
    msg = text
    for ds in datasets:
        msg = ds.decode_text(msg)
    return msg


def _error_document(title: str, message: str, severity: str = "error") -> dict[str, Any]:
    is_warning = severity == "warning"
    node_error = NodeError(
        code="validation_error" if is_warning else "analysis_error",
        message=message,
    )
    doc = ResultDocument(
        status="error",
        nodes=[
            CalloutNode(
                id="worker_error",
                title=title,
                content=message,
                level=severity,  # type: ignore[arg-type]
                status="complete" if is_warning else "error",
                error=None if is_warning else node_error,
            )
        ],
    )
    d = _doc_to_wire_dict(doc)
    d["error"] = True
    d["errorMessage"] = message
    d["title"] = title
    return d


def _write_results_json_atomic(output_dir: str | None, results: dict[str, Any]) -> None:
    if not output_dir:
        return
    try:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        tmp = out_path / "results.json.tmp"
        dst = out_path / "results.json"
        tmp.write_text(json.dumps(results, allow_nan=False), encoding="utf-8")
        os.replace(tmp, dst)
    except Exception as exc:
        print(f"[py-worker] WARN: failed to write results.json in {output_dir}: {exc}", file=sys.stderr, flush=True)


def _field_alias_map(analysis_fn: Any) -> dict[str, str]:
    spec = getattr(analysis_fn, "__jasp_analysis__", None)
    opt_model = spec.options_model if spec is not None else None
    if opt_model is None:
        _, opt_model = _inspect_analysis_signature(analysis_fn)
    if opt_model is None or not (isinstance(opt_model, type) and issubclass(opt_model, BaseModel)):
        return {}
    mapping: dict[str, str] = {}
    for fname, finfo in opt_model.model_fields.items():
        if isinstance(finfo.alias, str) and finfo.alias:
            mapping[fname] = finfo.alias
        elif isinstance(finfo.validation_alias, str) and finfo.validation_alias:
            mapping[fname] = finfo.validation_alias
        else:
            mapping[fname] = fname
    return mapping


def _pydantic_validation_option_errors(
    exc: ValidationError,
    analysis_fn: Any,
    datasets: list[Dataset],
) -> list[dict[str, Any]]:
    alias_map = _field_alias_map(analysis_fn)
    out: list[dict[str, Any]] = []
    for err in exc.errors():
        loc = err.get("loc") or ()
        top_opt = alias_map.get(str(loc[0]), str(loc[0])) if loc else None
        ctx = err.get("ctx")
        inner = ctx.get("error") if isinstance(ctx, dict) else None
        if isinstance(inner, OptionValidationError) and inner.errors:
            for item in inner.errors:
                out.append(
                    OptionError(
                        option=item.option or top_opt or "",
                        message=_decode_error_across_datasets(item.message, datasets),
                        variable=(
                            _decode_error_across_datasets(item.variable, datasets)
                            if item.variable is not None
                            else None
                        ),
                        code=item.code,
                    ).to_wire_dict()
                )
            continue
        if top_opt is not None:
            raw_msg = str(err.get("msg") or str(exc))
            err_type = err.get("type")
            out.append(
                OptionError(
                    option=top_opt,
                    message=_decode_error_across_datasets(raw_msg, datasets),
                    code=str(err_type) if err_type else None,
                ).to_wire_dict()
            )
    return out


def _build_result_payload(
    status: str,
    results_dict: dict[str, Any],
    *,
    data_outputs: dict[str, Any] | None = None,
    option_errors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    result_payload: dict[str, Any] = {"results": results_dict}
    if status == "complete" and data_outputs is not None:
        result_payload["data_outputs"] = data_outputs
    if status == "validationError" and option_errors:
        result_payload["option_errors"] = option_errors
    return result_payload


def _resolve_module(
    modules: dict[str, JaspModule | LazyJaspModule],
    mod_name: str,
) -> JaspModule | None:
    """Resolve a module entry, lazily importing `LazyJaspModule` on first use."""
    entry = modules.get(mod_name)
    if entry is None:
        return None
    if isinstance(entry, LazyJaspModule):
        t0 = time.perf_counter()
        resolved = entry.resolve()
        modules[mod_name] = resolved
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[py-worker] lazy-loaded {resolved.name}@{resolved.version} ({dt_ms:.1f} ms)",
            flush=True,
        )
        return resolved
    return entry


def _execute_work_item_full(
    work: dict[str, Any],
    modules: dict[str, JaspModule | LazyJaspModule],
    *,
    cancel_event: threading.Event,
    on_progress: Any = None,
    on_partial_results: Any = None,
    use_cache: bool = True,
    cas_root: Path | None = None,
    post_mortem: bool = False,
) -> tuple[
    str,
    dict[str, Any],
    str,
    StepStats | None,
    dict[str, Any] | None,
    list[dict[str, Any]] | None,
]:
    """Execute one orchestrator `work` envelope and return
    `(status, results_dict, module_version, stats, data_outputs, option_errors)`."""
    payload = work.get("payload") or {}
    mod_name = str(payload.get("module") or "")
    analysis_name = str(payload.get("analysis") or "")
    options = payload.get("options") or {}
    req_ver = str(payload.get("module_version") or "")
    output_dir = work.get("output_dir")
    work_id = str(work.get("work_id") or "")

    try:
        mod = _resolve_module(modules, mod_name)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        return (
            "fatalError",
            _error_document(
                analysis_name or "Error",
                f"Failed to load Python module '{mod_name}': {type(exc).__name__}: {exc}",
            ),
            req_ver,
            None,
            None,
            None,
        )
    if mod is None:
        return (
            "fatalError",
            _error_document(analysis_name or "Error", f"Python module '{mod_name}' is not loaded in this worker."),
            req_ver,
            None,
            None,
            None,
        )

    try:
        analysis_fn = mod.get_analysis(analysis_name)
    except KeyError as exc:
        return (
            "fatalError",
            _error_document(analysis_name or "Error", str(exc)),
            mod.version,
            None,
            None,
            None,
        )

    cas: LocalDiskCas | None = None
    scratch_dir = Path(output_dir) if output_dir else Path.cwd()
    if use_cache:
        if cas_root is not None:
            safe_wid = re.sub(r"[^A-Za-z0-9_.-]+", "_", work_id) or "_default"
            cas = LocalDiskCas(cas_root / safe_wid)
        elif output_dir:
            # Share a per-analysis CAS directory across revisions (`<session>/<work_id>/.jasp_cas`)
            # so incremental option tweaks get instant `@jasp.step` cache hits and the janitor
            # reclaims it automatically when the analysis closes.
            cas = LocalDiskCas(Path(output_dir).parent / ".jasp_cas")

    resolved_datasets: dict[str, Dataset] = {}
    try:
        resolved_datasets = _resolve_datasets_from_work(work)
        spec = getattr(analysis_fn, "__jasp_analysis__", None)
        input_mode = spec.input_mode if spec is not None else "single"
        run_data: Dataset | dict[str, Dataset] | None
        if input_mode == "none":
            run_data = None
        elif input_mode == "multi":
            run_data = resolved_datasets
        else:
            first_ds = next(iter(resolved_datasets.values()), None)
            if first_ds is None:
                # Empty dataset fallback when a dataset-bound form runs before data is loaded.
                empty_path = scratch_dir / "_empty.json"
                first_ds = Dataset.from_polars(pl.DataFrame(), empty_path, dataset_id="empty")
                resolved_datasets = {first_ds.dataset_id: first_ds}
            run_data = first_ds
        raw_overrides = payload.get("limitOverrides")
        limit_overrides = (
            [str(x) for x in raw_overrides if x]
            if isinstance(raw_overrides, list)
            else None
        )
        out = run_analysis(
            analysis_fn,
            run_data,
            options,
            cache=cas,
            cancel_event=cancel_event,
            on_progress=on_progress,
            on_partial_results=on_partial_results,
            limit_overrides=limit_overrides,
            output_dir=output_dir,
        )
        doc_dict = _doc_to_wire_dict(out.document)
        return ("complete", doc_dict, mod.version, out.stats, out.data_outputs, None)
    except CancelledError:
        return (
            "aborted",
            {"title": "aborted", "errorMessage": "The analysis was aborted."},
            mod.version,
            None,
            None,
            None,
        )
    except OptionValidationError as exc:
        ds_list = list(resolved_datasets.values())
        decoded_errors = [
            OptionError(
                option=err.option,
                message=_decode_error_across_datasets(err.message, ds_list),
                variable=(
                    _decode_error_across_datasets(err.variable, ds_list)
                    if err.variable is not None
                    else None
                ),
                code=err.code,
            )
            for err in exc.errors
        ]
        wire_option_errors = [e.to_wire_dict() for e in decoded_errors]
        msg = (
            "\n".join(e.message for e in decoded_errors)
            if decoded_errors
            else _decode_error_across_datasets(str(exc), ds_list)
        )
        return (
            "validationError",
            _error_document(analysis_name or "Validation Error", msg, severity="warning"),
            mod.version,
            None,
            None,
            wire_option_errors or None,
        )
    except ValidationError as exc:
        ds_list = list(resolved_datasets.values())
        wire_option_errors = _pydantic_validation_option_errors(exc, analysis_fn, ds_list)
        msg = _decode_error_across_datasets(str(exc), ds_list)
        return (
            "validationError",
            _error_document(analysis_name or "Validation Error", msg, severity="warning"),
            mod.version,
            None,
            None,
            wire_option_errors or None,
        )
    except (ValueError, KeyError) as exc:
        msg = _decode_error_across_datasets(str(exc), list(resolved_datasets.values()))
        return (
            "validationError",
            _error_document(analysis_name or "Validation Error", msg, severity="warning"),
            mod.version,
            None,
            None,
            None,
        )
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        if post_mortem and sys.stdin is not None and sys.stdin.isatty():
            print("[dev-python] entering pdb post-mortem (type 'c' or 'q' to return error to JASP)", file=sys.stderr, flush=True)
            pdb.post_mortem(exc.__traceback__)
        raw_msg = f"{type(exc).__name__}: {exc}"
        msg = _decode_error_across_datasets(raw_msg, list(resolved_datasets.values()))
        return (
            "fatalError",
            _error_document(analysis_name or "Analysis Error", msg),
            mod.version,
            None,
            None,
            None,
        )


def _execute_work_item_with_stats(
    work: dict[str, Any],
    modules: dict[str, JaspModule | LazyJaspModule],
    *,
    cancel_event: threading.Event,
    on_progress: Any = None,
    on_partial_results: Any = None,
    use_cache: bool = True,
    cas_root: Path | None = None,
    post_mortem: bool = False,
) -> tuple[str, dict[str, Any], str, StepStats | None, dict[str, Any] | None]:
    """Execute one orchestrator `work` envelope and return `(status, results_dict, module_version, stats, data_outputs)`."""
    status, results_dict, mod_ver, stats, data_outputs, _option_errors = _execute_work_item_full(
        work,
        modules,
        cancel_event=cancel_event,
        on_progress=on_progress,
        on_partial_results=on_partial_results,
        use_cache=use_cache,
        cas_root=cas_root,
        post_mortem=post_mortem,
    )
    return status, results_dict, mod_ver, stats, data_outputs


def execute_plot_render_item(
    work: dict[str, Any],
    modules: dict[str, JaspModule | LazyJaspModule],
) -> tuple[str, dict[str, Any], str]:
    """Execute one orchestrator `kind: 'plot_render'` work envelope and return `(status, payload_dict, mod_ver)`."""
    payload = work.get("payload") or {}
    mod_name = str(payload.get("module") or "")
    req_ver = str(payload.get("module_version") or "")
    node_id = str(payload.get("node_id") or "")
    recipe_name = str(payload.get("recipe") or "")
    recipe_key = str(payload.get("recipe_key") or "")
    args_ref = str(payload.get("args_ref") or "")
    raw_data_refs = payload.get("data_refs")
    data_refs = (
        {str(k): str(v) for k, v in raw_data_refs.items()}
        if isinstance(raw_data_refs, dict)
        else None
    )
    fmt = str(payload.get("format") or "svg").strip().lower()
    width = max(64, int(payload.get("width") or 480))
    height = max(64, int(payload.get("height") or 320))
    dpi = max(72, int(payload.get("dpi") or 96))
    theme = payload.get("theme") if isinstance(payload.get("theme"), dict) else None
    params = payload.get("params") if isinstance(payload.get("params"), dict) else None
    output_dir_str = str(work.get("output_dir") or "")

    try:
        mod = _resolve_module(modules, mod_name)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        return (
            "fatalError",
            {"node_id": node_id, "error": f"Failed to load Python module '{mod_name}': {type(exc).__name__}: {exc}"},
            req_ver,
        )
    if mod is None:
        return (
            "fatalError",
            {"node_id": node_id, "error": f"Python module '{mod_name}' is not loaded in this worker."},
            req_ver,
        )
    if not output_dir_str:
        return (
            "fatalError",
            {"node_id": node_id, "error": "plot_render work missing output_dir."},
            mod.version,
        )

    try:
        recipe_def = mod.get_plot_recipe(recipe_name)
        asset_rel, _hit = render_saved_plot_recipe(
            recipe_def,
            output_dir=Path(output_dir_str),
            recipe_key=recipe_key,
            args_ref=args_ref,
            data_refs=data_refs,
            format=fmt,
            width=width,
            height=height,
            dpi=dpi,
            theme=theme,
            params=params,
        )
        return (
            "complete",
            {
                "node_id": node_id,
                "asset": asset_rel,
                "format": fmt,
                "width": width,
                "height": height,
                "dpi": dpi,
            },
            mod.version,
        )
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        return (
            "fatalError",
            {"node_id": node_id, "error": f"{type(exc).__name__}: {exc}"},
            mod.version,
        )


def execute_work_item_payload(
    work: dict[str, Any],
    modules: dict[str, JaspModule | LazyJaspModule],
    *,
    cancel_event: threading.Event,
    on_progress: Any = None,
    on_partial_results: Any = None,
    use_cache: bool = True,
    cas_root: Path | None = None,
    post_mortem: bool = False,
) -> tuple[str, dict[str, Any], str]:
    """Execute one orchestrator `work` envelope and return `(status, wire_payload, module_version)`.

    `wire_payload` matches the exact `result.payload` sent over NNG (`results`, plus optional
    `data_outputs` on `"complete"` and `option_errors` on `"validationError"`).
    """
    status, results_dict, mod_ver, _stats, data_outputs, option_errors = _execute_work_item_full(
        work,
        modules,
        cancel_event=cancel_event,
        on_progress=on_progress,
        on_partial_results=on_partial_results,
        use_cache=use_cache,
        cas_root=cas_root,
        post_mortem=post_mortem,
    )
    payload = _build_result_payload(
        status,
        results_dict,
        data_outputs=data_outputs,
        option_errors=option_errors,
    )
    return status, payload, mod_ver


def execute_work_item(
    work: dict[str, Any],
    modules: dict[str, JaspModule | LazyJaspModule],
    *,
    cancel_event: threading.Event,
    on_progress: Any = None,
    on_partial_results: Any = None,
    use_cache: bool = True,
    cas_root: Path | None = None,
    post_mortem: bool = False,
) -> tuple[str, dict[str, Any], str]:
    """Execute one orchestrator `work` envelope and return `(status, results_dict, module_version)`."""
    status, results_dict, mod_ver, _stats, _data_outputs, _option_errors = _execute_work_item_full(
        work,
        modules,
        cancel_event=cancel_event,
        on_progress=on_progress,
        on_partial_results=on_partial_results,
        use_cache=use_cache,
        cas_root=cas_root,
        post_mortem=post_mortem,
    )
    return status, results_dict, mod_ver


def _detect_ide() -> str | None:
    if os.environ.get("POSITRON") or os.environ.get("POSITRON_VERSION"):
        return "positron"
    if os.environ.get("VSCODE_PID") or os.environ.get("TERM_PROGRAM") == "vscode":
        return "vscode"
    if os.environ.get("PYCHARM_HOSTED"):
        return "pycharm"
    if os.environ.get("JPY_PARENT_PID"):
        return "jupyter"
    return None


def _is_interactive() -> bool:
    try:
        return bool((sys.stdin is not None and sys.stdin.isatty()) or hasattr(sys, "ps1"))
    except Exception:
        return False


def _is_debugger_attached() -> bool:
    if sys.gettrace() is not None:
        return True
    if hasattr(sys, "monitoring") and hasattr(sys.monitoring, "get_tool"):
        try:
            if sys.monitoring.get_tool(sys.monitoring.DEBUGGER_ID) is not None:
                return True
        except Exception:
            pass
    return False


def run_worker(
    control_url: str,
    *,
    dev: bool | None = None,
    module_filter: str | None = None,
    modules: dict[str, JaspModule | LazyJaspModule] | None = None,
    idle_timeout_s: float | None = 3600.0,
    priority: int | None = None,
    no_ui: bool = False,
    use_cache: bool = True,
    fresh_cas: bool | None = None,
    post_mortem: bool = False,
    prewarm: bool | None = None,
    on_registered: Callable[[str, str], None] | None = None,
) -> None:
    """Connect to `jasp-orchestrator`, register Python modules, and serve work until shutdown.

    Analyses execute directly on the calling (main) thread so `breakpoint()`, `pdb`, VS Code
    `debugpy`, PyCharm, and Jupyter debuggers work natively, while a lightweight background
    watcher thread polls the NNG socket for `< 50 ms` cooperative `abort` cancellation.
    """
    import pynng  # Imported lazily so unit tests without pynng can still import helpers.

    all_modules: dict[str, JaspModule | LazyJaspModule]
    if modules is not None:
        all_modules = dict(modules)
    else:
        all_modules = discover_module_handles()
    if module_filter:
        all_modules = {k: v for k, v in all_modules.items() if k == module_filter}

    if not all_modules:
        raise RuntimeError(
            "No JASP Python modules discovered under entry_points('jasp.modules'). "
            "Install a module (e.g. `uv sync`) or pass modules=... / --path <dir>."
        )

    is_provisioned = os.environ.get("JASP_ORCH_PROVISIONED", "") == "1"
    if dev is None:
        is_dev = (not is_provisioned) or (os.environ.get("JASP_RUNNER_DEV", "") == "1")
    else:
        is_dev = dev
    spawn_id = os.environ.get("JASP_ORCH_SPAWN_ID", "").strip()
    eff_priority = priority if priority is not None else (10 if is_dev else 0)
    eff_fresh_cas = fresh_cas if fresh_cas is not None else is_dev
    log_prefix = "[dev-python]" if is_dev else "[py-worker]"

    capabilities: list[dict[str, Any]] = []
    for mod in all_modules.values():
        cap: dict[str, Any] = {
            "kind": "analysis_ng",
            "name": mod.name,
            "version": mod.version,
        }
        if not no_ui and mod.ui_dir is not None and mod.ui_dir.is_dir():
            resolved_ui = mod.ui_dir.resolve()
            if resolved_ui.name != mod.name:
                print(
                    f"{log_prefix} WARN: ui_dir leaf folder '{resolved_ui.name}' does not match "
                    f"module name '{mod.name}'; JASP Desktop requires the directory name to equal "
                    f"the module name ({resolved_ui}).",
                    file=sys.stderr,
                    flush=True,
                )
            cap["base_uri"] = _dir_to_file_uri(resolved_ui)
        capabilities.append(cap)

    env_meta: dict[str, Any] = {
        "runtime": "python",
        "python_version": ".".join(str(x) for x in sys.version_info[:3]),
        "sdk_version": _sdk_version(),
        "interactive": _is_interactive(),
        "view_formats": ["jasp-table-v3"],
        "result_schemas": ["neo-v2"],
    }
    ide = _detect_ide()
    if ide is not None:
        env_meta["ide"] = ide

    req_runner_id = f"dev-python-{os.getpid()}" if is_dev else f"py-runner-{os.getpid()}"
    reg_msg: dict[str, Any] = {
        "v": 1,
        "id": f"py-reg-{os.getpid()}-{int(time.time() * 1000)}",
        "type": "register",
        "runner_id": req_runner_id,
        "capabilities": capabilities,
        "priority": eff_priority,
        "dev": is_dev,
        "environment": env_meta,
    }
    if spawn_id:
        reg_msg["spawn_id"] = spawn_id

    dial_control_url = normalize_nng_url(control_url)
    if is_dev:
        print(f"{log_prefix} serving {len(all_modules)} module(s):", flush=True)
        for mod, cap in zip(all_modules.values(), capabilities):
            ui_desc = cap.get("base_uri", "no-ui (uses host UI)")
            print(f"  - {mod.name}@{mod.version} ({ui_desc})", flush=True)
        cas_desc = "off (--no-cache)" if not use_cache else ("fresh per-attach temp dir" if eff_fresh_cas else "shared session dir")
        print(f"{log_prefix} step CAS: {cas_desc} | priority={eff_priority}", flush=True)
        print(f"{log_prefix} dialling orchestrator at {dial_control_url}", flush=True)
    else:
        print(
            f"{log_prefix} dialling orchestrator at {dial_control_url} "
            f"(modules={[f'{m.name}@{m.version}' for m in all_modules.values()]}, dev={is_dev}, spawn_id={spawn_id or '-'})",
            flush=True,
        )

    with pynng.Req0(dial=dial_control_url, send_timeout=5000, recv_timeout=10000) as req:
        req.recv_max_size = 0
        req.send(pack_frame(reg_msg))
        ack_raw = req.recv()
        ack, _ = unpack_frame(ack_raw)

    if not ack.get("ok"):
        raise RuntimeError(f"Registration rejected by orchestrator: {ack.get('reason', ack)}")

    runner_id = str(ack.get("runner_id") or reg_msg["runner_id"])
    raw_channel_url = str(ack.get("channel_url") or "")
    if not raw_channel_url:
        raise RuntimeError(f"register_ack missing channel_url: {ack}")
    channel_url = normalize_nng_url(resolve_channel_url(raw_channel_url, dial_control_url))

    if on_registered is not None:
        on_registered(runner_id, channel_url)

    print(f"{log_prefix} attached as {runner_id} on {channel_url}", flush=True)
    if is_dev:
        print(f"{log_prefix} ready -- run analyses in JASP (press Ctrl+C / Stop to detach cleanly)", flush=True)

    stop_requested = threading.Event()
    pipe_closed = threading.Event()
    worker_exiting = threading.Event()
    executing = threading.Event()
    active_cancel_lock = threading.Lock()
    active_cancel_ref: list[threading.Event | None] = [None]
    active_work_id_ref: list[str | None] = [None]

    def _cancel_active_work() -> None:
        with active_cancel_lock:
            if active_cancel_ref[0] is not None:
                active_cancel_ref[0].set()

    # On POSIX (especially macOS, which lacks Linux PR_SET_PDEATHSIG and Windows Job Objects),
    # watch the spawning orchestrator PID when provisioned so even a worker busy inside native
    # C/Rust code cannot survive as an orphan if `jasp-orchestrator` crashes or is SIGKILLed.
    if not is_dev and hasattr(os, "getppid"):
        raw_ppid = os.environ.get("JASP_ORCH_PARENT_PID", "").strip()
        try:
            expected_ppid = int(raw_ppid) if raw_ppid else 0
        except ValueError:
            expected_ppid = 0
        if expected_ppid > 1 and os.getppid() == expected_ppid:

            def _watch_parent_death() -> None:
                parent_dead = False
                if sys.platform == "darwin":
                    try:
                        import select

                        kq = select.kqueue()
                        try:
                            changelist: list[Any] = [
                                select.kevent(
                                    expected_ppid,
                                    filter=select.KQ_FILTER_PROC,
                                    flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                                    fflags=select.KQ_NOTE_EXIT,
                                )
                            ]
                            while not worker_exiting.is_set():
                                fired = kq.control(changelist, 1, 0.5)
                                changelist = []  # already registered
                                if fired or os.getppid() != expected_ppid:
                                    parent_dead = True
                                    break
                        finally:
                            kq.close()
                    except Exception:
                        # Seatbelt or OS denied kqueue(EVFILT_PROC); fall back to getppid() poll.
                        pass
                if not parent_dead:
                    while not worker_exiting.is_set():
                        if os.getppid() != expected_ppid:
                            parent_dead = True
                            break
                        worker_exiting.wait(timeout=0.5)
                if parent_dead and not worker_exiting.is_set():
                    print(
                        f"{log_prefix} parent orchestrator (pid={expected_ppid}) died; aborting and exiting",
                        file=sys.stderr,
                        flush=True,
                    )
                    pipe_closed.set()
                    stop_requested.set()
                    _cancel_active_work()
                    # Give cooperative cancellation a short grace window; if stuck in native
                    # code (e.g. long C++/Rust FFI call), hard-exit so we never become an orphan.
                    if not worker_exiting.wait(timeout=2.0):
                        os._exit(1)

            threading.Thread(
                target=_watch_parent_death,
                name="jasp-parent-watchdog",
                daemon=True,
            ).start()

    prev_sigint: Any = None
    prev_sigterm: Any = None
    installed_signals = False

    def _on_signal(signum: int, frame: Any) -> None:
        if (
            is_dev
            and signum == signal.SIGINT
            and executing.is_set()
            and (_is_debugger_attached() or post_mortem)
        ):
            # Let Ctrl+C interrupt a live pdb / IDE debugger prompt instead of killing the worker.
            if callable(prev_sigint):
                prev_sigint(signum, frame)
                return
            raise KeyboardInterrupt
        print(f"\n{log_prefix} received signal {signum}; detaching cleanly", flush=True)
        stop_requested.set()
        with active_cancel_lock:
            if active_cancel_ref[0] is not None:
                active_cancel_ref[0].set()

    if threading.current_thread() is threading.main_thread():
        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _on_signal)
        if hasattr(signal, "SIGTERM"):
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _on_signal)
        installed_signals = True

    send_lock = threading.Lock()
    seq_counter = 0

    def next_id(prefix: str) -> str:
        nonlocal seq_counter
        seq_counter += 1
        return f"{prefix}-{os.getpid()}-{seq_counter}"

    dev_cas_tmp: tempfile.TemporaryDirectory[str] | None = None
    cas_root: Path | None = None
    if use_cache and eff_fresh_cas:
        dev_cas_tmp = tempfile.TemporaryDirectory(prefix=f"jasp-dev-cas-{os.getpid()}-")
        cas_root = Path(dev_cas_tmp.name)

    has_idle_limit = idle_timeout_s is not None and math.isfinite(idle_timeout_s)
    eff_prewarm = (
        prewarm
        if prewarm is not None
        else ((not is_dev) and ((not has_idle_limit) or float(idle_timeout_s) >= 5.0))  # type: ignore[arg-type]
    )
    prewarm_queue: list[str] = list(_IDLE_PREWARM_MODULES) if eff_prewarm else []

    try:
        with pynng.Pair1(dial=channel_url, send_timeout=5000, recv_timeout=250) as sock:
            sock.recv_max_size = 0
            inbox: queue.Queue[dict[str, Any] | None] = queue.Queue()

            def _on_pipe_remove(_pipe: Any) -> None:
                pipe_closed.set()
                _cancel_active_work()
                inbox.put(None)

            sock.add_post_pipe_remove_cb(_on_pipe_remove)

            # Single persistent reader thread owns sock.recv() for the life of the socket,
            # giving < 1 ms cooperative abort latency with zero per-run thread spawn or join stall.
            def _reader_loop() -> None:
                while not pipe_closed.is_set() and not stop_requested.is_set():
                    try:
                        raw_in = sock.recv()
                    except pynng.Timeout:
                        continue
                    except pynng.Closed:
                        pipe_closed.set()
                        _cancel_active_work()
                        break
                    except Exception as exc:
                        if not pipe_closed.is_set() and not stop_requested.is_set():
                            print(f"{log_prefix} recv error ({exc}); exiting", flush=True)
                        pipe_closed.set()
                        _cancel_active_work()
                        break

                    try:
                        msg_in, _ = unpack_frame(raw_in)
                    except Exception as exc:
                        print(f"{log_prefix} WARN: bad frame: {exc}", file=sys.stderr, flush=True)
                        continue

                    if msg_in.get("type") == "abort":
                        abort_wid = str(msg_in.get("work_id") or "")
                        matched = False
                        with active_cancel_lock:
                            if active_work_id_ref[0] == abort_wid and active_cancel_ref[0] is not None:
                                active_cancel_ref[0].set()
                                matched = True
                        if matched:
                            print(f"{log_prefix} abort received for work_id={abort_wid}", flush=True)
                        else:
                            inbox.put(msg_in)
                        continue

                    inbox.put(msg_in)
                inbox.put(None)

            reader_thread = threading.Thread(
                target=_reader_loop,
                name="jasp-pair-reader",
                daemon=True,
            )
            reader_thread.start()

            def send_envelope(msg: dict[str, Any]) -> None:
                frame = pack_frame(msg)
                with send_lock:
                    sock.send(frame)

            def send_activity() -> None:
                send_envelope({"v": 1, "id": next_id("py-act"), "type": "activity"})

            last_work_time = time.monotonic()

            try:
                while not stop_requested.is_set() and not pipe_closed.is_set():
                    try:
                        send_activity()
                    except Exception as exc:
                        print(f"{log_prefix} activity send failed ({exc}); exiting", flush=True)
                        break

                    # Wait for next work envelope while checking pipe/signal/idle state.
                    # While idle with no queued work, incrementally pre-warm the shared plotting
                    # and stats core (`jasp_graphs` -> numpy+altair, `scipy.stats`) so the user's
                    # first analysis does not pay shared library import latency.
                    work: dict[str, Any] | None = None
                    while not stop_requested.is_set() and not pipe_closed.is_set():
                        if has_idle_limit and (time.monotonic() - last_work_time) > float(idle_timeout_s):  # type: ignore[arg-type]
                            print(f"{log_prefix} idle timeout reached; detaching", flush=True)
                            stop_requested.set()
                            break
                        poll_timeout = 0.02 if prewarm_queue else 0.25
                        try:
                            msg = inbox.get(timeout=poll_timeout)
                        except queue.Empty:
                            if prewarm_queue:
                                target = prewarm_queue.pop(0)
                                if target not in sys.modules:
                                    t_pw = time.perf_counter()
                                    try:
                                        importlib.import_module(target)
                                        dt_pw = (time.perf_counter() - t_pw) * 1000.0
                                        print(
                                            f"{log_prefix} pre-warmed {target} ({dt_pw:.1f} ms)",
                                            flush=True,
                                        )
                                    except Exception:
                                        pass
                            continue
                        except KeyboardInterrupt:
                            print(f"\n{log_prefix} interrupted; detaching cleanly", flush=True)
                            stop_requested.set()
                            break

                        if msg is None:
                            pipe_closed.set()
                            break

                        mtype = msg.get("type", "")
                        if mtype == "work":
                            work = msg
                            break
                        if mtype == "abort":
                            print(
                                f"{log_prefix} raced abort ignored at loop-top (work_id={msg.get('work_id')})",
                                flush=True,
                            )
                        else:
                            print(f"{log_prefix} ignoring unexpected message type={mtype!r}", flush=True)

                    if work is None:
                        break

                    last_work_time = time.monotonic()
                    work_id = str(work.get("work_id") or "")
                    revision = work.get("revision", 0)
                    session_id = str(work.get("session_id") or "")
                    reply_to = work.get("id")
                    work_kind = str(work.get("kind") or "analysis_ng")

                    if work_kind == "plot_render":
                        recipe_name = str((work.get("payload") or {}).get("recipe") or "?")
                        t0 = time.perf_counter()
                        status, pr_payload, mod_ver = execute_plot_render_item(work, all_modules)
                        terminal_pr: dict[str, Any] = {
                            "v": 1,
                            "id": next_id("py-pr"),
                            "reply_to": reply_to,
                            "session_id": session_id,
                            "type": "result",
                            "work_id": work_id,
                            "revision": revision,
                            "status": status,
                            "kind": "plot_render",
                            "module_version": mod_ver,
                            "payload": pr_payload,
                        }
                        if status != "complete" and pr_payload.get("error"):
                            terminal_pr["message"] = str(pr_payload["error"])
                        try:
                            send_envelope(terminal_pr)
                        except Exception as exc:
                            print(f"{log_prefix} failed to send plot_render result ({exc}); exiting", flush=True)
                            break
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        print(
                            f"{log_prefix} -> plot_render work_id={work_id} recipe={recipe_name} status={status} ({dt_ms:.1f} ms)",
                            flush=True,
                        )
                        continue

                    analysis_name = str((work.get("payload") or {}).get("analysis") or "?")

                    print(
                        f"{log_prefix} <- work work_id={work_id} rev={revision} analysis={analysis_name}",
                        flush=True,
                    )
                    t0 = time.perf_counter()

                    cancel_event = threading.Event()

                    def on_progress(ev: ProgressEvent) -> None:
                        if cancel_event.is_set():
                            return
                        val = int(round(ev.fraction * 100)) if ev.fraction is not None else 0
                        val = max(0, min(100, val))
                        # Progress-only frame: leave `payload.results` as None so Desktop takes
                        # its lightweight `setProgress` path instead of re-sending & re-parsing
                        # the entire accumulated ResultDocument on every progress tick.
                        partial: dict[str, Any] = {
                            "v": 1,
                            "id": next_id("py-prog"),
                            "reply_to": reply_to,
                            "session_id": session_id,
                            "type": "result",
                            "work_id": work_id,
                            "revision": revision,
                            "status": "running",
                            "kind": "analysis_ng",
                            "progress": {"value": val, "label": ev.message, "phase": "compute"},
                            "payload": {"results": None},
                        }
                        try:
                            send_envelope(partial)
                        except Exception:
                            pass

                    def on_partial_results(doc: ResultDocument) -> None:
                        if cancel_event.is_set():
                            return
                        doc_dict = _doc_to_wire_dict(doc)
                        partial: dict[str, Any] = {
                            "v": 1,
                            "id": next_id("py-part"),
                            "reply_to": reply_to,
                            "session_id": session_id,
                            "type": "result",
                            "work_id": work_id,
                            "revision": revision,
                            "status": "running",
                            "kind": "analysis_ng",
                            "payload": {"results": doc_dict},
                        }
                        try:
                            send_envelope(partial)
                        except Exception:
                            pass

                    with active_cancel_lock:
                        active_work_id_ref[0] = work_id
                        active_cancel_ref[0] = cancel_event
                    executing.set()

                    stats: StepStats | None = None
                    data_outputs: dict[str, Any] | None = None
                    option_errors: list[dict[str, Any]] | None = None
                    try:
                        (
                            status,
                            results_dict,
                            mod_ver,
                            stats,
                            data_outputs,
                            option_errors,
                        ) = _execute_work_item_full(
                            work,
                            all_modules,
                            cancel_event=cancel_event,
                            on_progress=on_progress,
                            on_partial_results=on_partial_results,
                            use_cache=use_cache,
                            cas_root=cas_root,
                            post_mortem=post_mortem,
                        )
                    except KeyboardInterrupt:
                        print(f"\n{log_prefix} analysis interrupted; detaching cleanly", flush=True)
                        stop_requested.set()
                        cancel_event.set()
                        status, results_dict, mod_ver = (
                            "aborted",
                            {"title": "aborted", "errorMessage": "The analysis was aborted."},
                            str((work.get("payload") or {}).get("module_version") or ""),
                        )
                    finally:
                        executing.clear()
                        with active_cancel_lock:
                            active_work_id_ref[0] = None
                            active_cancel_ref[0] = None

                    if pipe_closed.is_set():
                        print(f"{log_prefix} orchestrator pipe closed during work_id={work_id}; exiting", flush=True)
                        break

                    if cancel_event.is_set() and status != "aborted":
                        status = "aborted"
                        results_dict = {"title": "aborted", "errorMessage": "The analysis was aborted."}
                        data_outputs = None
                        option_errors = None

                    if status != "aborted":
                        _write_results_json_atomic(work.get("output_dir"), results_dict)

                    result_payload = _build_result_payload(
                        status,
                        results_dict,
                        data_outputs=data_outputs,
                        option_errors=option_errors,
                    )

                    terminal: dict[str, Any] = {
                        "v": 1,
                        "id": next_id("py-res"),
                        "reply_to": reply_to,
                        "session_id": session_id,
                        "type": "result",
                        "work_id": work_id,
                        "revision": revision,
                        "status": status,
                        "kind": "analysis_ng",
                        "module_version": mod_ver,
                        "payload": result_payload,
                    }
                    try:
                        send_envelope(terminal)
                    except Exception as exc:
                        print(f"{log_prefix} failed to send terminal result ({exc}); exiting", flush=True)
                        break

                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    cas_note = ""
                    if is_dev and stats is not None and use_cache:
                        cas_note = f", cas: {stats.hits} hit(s), {stats.misses_persisted} persisted"
                    print(
                        f"{log_prefix} -> result work_id={work_id} rev={revision} status={status} ({dt_ms:.1f} ms{cas_note})",
                        flush=True,
                    )
            except KeyboardInterrupt:
                print(f"\n{log_prefix} interrupted; detaching cleanly", flush=True)
                stop_requested.set()

            if stop_requested.is_set() and not pipe_closed.is_set():
                try:
                    send_envelope(
                        {
                            "v": 1,
                            "id": next_id("py-dereg"),
                            "type": "deregister",
                            "runner_id": runner_id,
                        }
                    )
                    # Wait briefly for NNG to flush and the orchestrator to close the peer pipe.
                    pipe_closed.wait(timeout=0.15)
                except Exception:
                    pass
        reader_thread.join(timeout=1.0)
    finally:
        worker_exiting.set()
        if installed_signals and threading.current_thread() is threading.main_thread():
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_sigterm)
        if dev_cas_tmp is not None:
            dev_cas_tmp.cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NEO JASP Python Analysis Worker")
    parser.add_argument("--url", default=None, help="Orchestrator worker control URL (e.g. ipc://... or tcp://...)")
    parser.add_argument("--dev", action="store_true", help="Register as an interactive developer worker")
    parser.add_argument("--module", default=None, help="Restrict registration to a single module name")
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=None,
        help="Idle exit timeout in seconds (default: infinite with --dev, 3600s when provisioned)",
    )
    parser.add_argument("--no-cache", action="store_true", help="Disable @jasp.step disk CAS caching")
    parser.add_argument("--no-ui", action="store_true", help="Do not advertise local ui_dir base_uri")
    parser.add_argument("--pdb", action="store_true", help="Enter pdb post-mortem on unhandled errors (TTY only)")
    args = parser.parse_args(argv)

    is_dev_flag = True if args.dev else None
    is_provisioned = os.environ.get("JASP_ORCH_PROVISIONED", "") == "1"
    effective_dev = args.dev or (not is_provisioned) or (os.environ.get("JASP_RUNNER_DEV", "") == "1")
    idle_timeout = args.idle_timeout if args.idle_timeout is not None else (None if effective_dev else 3600.0)

    try:
        url = args.url or discover_worker_url()
        run_worker(
            url,
            dev=is_dev_flag,
            module_filter=args.module,
            idle_timeout_s=idle_timeout,
            no_ui=args.no_ui,
            use_cache=not args.no_cache,
            post_mortem=args.pdb,
        )
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"[py-worker] fatal error: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
