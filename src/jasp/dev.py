"""Interactive developer session attacher (`jasp.attach_dev_session` & `jasp-dev` CLI).

Python counterpart to `jaspRunner::attach_dev_session()` in R/RStudio.
Works seamlessly from terminal (`uv run jasp-dev`), VS Code / Positron F5 debugging,
PyCharm Run/Debug, Jupyter / IPython notebooks, and remote/Docker TCP sessions.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import sys
import tomllib
from pathlib import Path
from typing import Any, Callable, Sequence

from jasp.module import ENTRY_POINT_GROUP, JaspModule, discover_modules
from jasp.worker import discover_worker_url, run_worker


def _load_object_spec(spec: str) -> JaspModule:
    """Load a `JaspModule` from an entry-point style `'pkg.mod:ATTR'` string."""
    mod_path, _, attr = spec.partition(":")
    if not mod_path or not attr:
        raise ValueError(f"Invalid module spec '{spec}'; expected 'package.module:ATTR'")
    mod = importlib.import_module(mod_path.strip())
    obj: Any = mod
    for part in attr.strip().split("."):
        obj = getattr(obj, part)
    if not isinstance(obj, JaspModule):
        raise TypeError(f"Entry '{spec}' resolved to {type(obj).__name__}, expected JaspModule")
    return obj


def _load_modules_from_path(module_path: Path) -> dict[str, JaspModule]:
    """Load JASP Python module(s) from a local directory containing `pyproject.toml`."""
    root = module_path.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Module path does not exist or is not a directory: {root}")

    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        raise FileNotFoundError(f"No pyproject.toml found in module path: {root}")

    src_dir = root / "src"
    sys_dir = str(src_dir if src_dir.is_dir() else root)
    if sys_dir not in sys.path:
        sys.path.insert(0, sys_dir)

    meta = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    ep_table = (meta.get("project") or {}).get("entry-points") or {}
    jasp_eps = ep_table.get(ENTRY_POINT_GROUP)
    if not isinstance(jasp_eps, dict) or not jasp_eps:
        raise RuntimeError(
            f"{pyproject} does not declare any [project.entry-points.\"{ENTRY_POINT_GROUP}\"] entries."
        )

    loaded: dict[str, JaspModule] = {}
    for _ep_name, target in jasp_eps.items():
        if not isinstance(target, str):
            continue
        jmod = _load_object_spec(target)
        loaded[jmod.name] = jmod
    return loaded


def resolve_dev_modules(
    *,
    modules: Sequence[str | JaspModule] | str | JaspModule | None = None,
    module_paths: Sequence[str | Path] | str | Path | None = None,
    ui_dir: str | Path | None = None,
) -> dict[str, JaspModule]:
    """Resolve the dictionary of `JaspModule` objects to advertise in a dev session.

    Supports:
      - `modules=None`: all installed `jasp.modules` entry points (plus any `module_paths`).
      - `modules=MODULE` or `[MODULE, ...]`: direct in-memory `JaspModule` object(s).
      - `modules="jaspTTestsNeo"` or `["jaspTTestsNeo"]`: filter discovered modules by name.
      - `modules="jasp_ttests:MODULE"`: direct `package.module:ATTR` import spec.
      - `module_paths`: load module(s) straight from local checkout directory(ies) with `pyproject.toml`.
      - `ui_dir`: override `ui_dir` when serving a single module.
    """
    discovered: dict[str, JaspModule] = {}
    if module_paths is not None:
        raw_paths = [module_paths] if isinstance(module_paths, (str, Path)) else list(module_paths)
        for p in raw_paths:
            discovered.update(_load_modules_from_path(Path(p)))

    if modules is None:
        if not discovered:
            discovered.update(discover_modules())
        resolved = discovered
    else:
        items: list[str | JaspModule] = (
            [modules] if isinstance(modules, (str, JaspModule)) else list(modules)
        )
        # Lazy-discover installed entry points only if we encounter a plain module-name filter.
        installed: dict[str, JaspModule] | None = None
        resolved = {}
        for item in items:
            if isinstance(item, JaspModule):
                resolved[item.name] = item
            elif isinstance(item, str):
                text = item.strip()
                if not text:
                    continue
                if ":" in text:
                    jmod = _load_object_spec(text)
                    resolved[jmod.name] = jmod
                elif text in discovered:
                    resolved[text] = discovered[text]
                else:
                    if installed is None:
                        installed = discover_modules()
                    if text in installed:
                        resolved[text] = installed[text]
                    else:
                        avail = sorted(set(discovered) | set(installed))
                        raise KeyError(
                            f"JASP Python module '{text}' not found "
                            f"(available: {avail or 'none'}). "
                            "Install it (`uv sync`), pass --path <dir>, or pass a 'pkg:ATTR' spec."
                        )
            else:
                raise TypeError(f"Unsupported module entry type: {type(item).__name__}")

    if not resolved:
        raise RuntimeError(
            "No JASP Python modules found to serve.\n"
            "Install a module in your active venv (`uv sync` / `uv pip install -e .`), "
            "pass --path /path/to/module, or pass a JaspModule directly to attach_dev_session(modules=MODULE)."
        )

    if ui_dir is not None:
        if len(resolved) != 1:
            raise ValueError(
                f"ui_dir override can only be used when serving a single module (got {sorted(resolved)})."
            )
        only_name, only_mod = next(iter(resolved.items()))
        resolved[only_name] = dataclasses.replace(only_mod, ui_dir=Path(ui_dir).resolve())

    return resolved


def _maybe_start_debugpy(port: int, *, host: str = "127.0.0.1", wait: bool = False) -> None:
    try:
        import debugpy  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "debugpy is required for --debug-port / debug_port. "
            "Install it in your dev environment (`uv pip install debugpy`)."
        ) from exc

    debugpy.listen((host, port))
    print(f"[dev-python] debugpy listening on {host}:{port}", flush=True)
    if wait:
        print("[dev-python] waiting for IDE debugger to attach...", flush=True)
        debugpy.wait_for_client()
        print("[dev-python] debugger attached", flush=True)


def attach_dev_session(
    url: str | None = None,
    *,
    modules: Sequence[str | JaspModule] | str | JaspModule | None = None,
    module_paths: Sequence[str | Path] | str | Path | None = None,
    ui_dir: str | Path | None = None,
    no_ui: bool = False,
    use_cache: bool = True,
    post_mortem: bool = False,
    debug_port: int | None = None,
    debug_host: str = "127.0.0.1",
    wait_for_debugger: bool = False,
    idle_timeout_s: float | None = None,
    priority: int = 10,
    on_registered: Callable[[str, str], None] | None = None,
) -> None:
    """Attach this Python process to a running JASP orchestrator as an interactive dev worker.

    Mirrors `jaspRunner::attach_dev_session()` in R/RStudio:
      - Auto-discovers the running orchestrator's local IPC worker endpoint when `url` is `None`.
      - Registers with `dev=True` and `priority=10` so JASP routes matching analyses to this
        process (overriding bundled/installed workers) and exempts it from hang timeouts.
      - Runs analyses on the main thread so VS Code, Positron, PyCharm, Jupyter, and `pdb`
        breakpoints work natively.
      - Uses a fresh per-attach `LocalDiskCas` directory (deleted on detach) so `@jasp.step`
        caching & serialization run for real without ever serving stale blobs from prior runs.
      - Press `Ctrl+C` (or Stop in IDE / Jupyter) to cleanly deregister and detach.
    """
    if debug_port is not None:
        _maybe_start_debugpy(debug_port, host=debug_host, wait=wait_for_debugger)

    control_url = url.strip() if (url is not None and url.strip()) else discover_worker_url()
    resolved = resolve_dev_modules(modules=modules, module_paths=module_paths, ui_dir=ui_dir)

    run_worker(
        control_url,
        dev=True,
        modules=resolved,
        idle_timeout_s=idle_timeout_s,
        priority=priority,
        no_ui=no_ui,
        use_cache=use_cache,
        fresh_cas=use_cache,
        post_mortem=post_mortem,
        on_registered=on_registered,
    )


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jasp-dev",
        description="Attach a live Python developer worker to a running JASP orchestrator.",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Orchestrator worker control URL (default: auto-discover local IPC endpoint)",
    )
    parser.add_argument(
        "-m",
        "--module",
        action="append",
        dest="modules",
        default=None,
        help="Module name or 'pkg.mod:ATTR' spec to serve (repeatable; default: all discovered)",
    )
    parser.add_argument(
        "-p",
        "--path",
        action="append",
        dest="paths",
        default=None,
        help="Local module checkout directory containing pyproject.toml (repeatable)",
    )
    parser.add_argument(
        "--ui-dir",
        default=None,
        help="Override UI directory path (valid when serving a single module)",
    )
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Omit base_uri (keep host's local UI; ideal for remote/Docker/WSL attaches)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable @jasp.step CAS caching (default: fresh per-attach CAS enabled)",
    )
    parser.add_argument(
        "--pdb",
        action="store_true",
        help="Drop into pdb post-mortem on unhandled analysis exceptions (interactive TTY)",
    )
    parser.add_argument(
        "--debug-port",
        type=int,
        default=None,
        help="Start debugpy.listen() on this port for remote IDE attach",
    )
    parser.add_argument(
        "--debug-host",
        default="127.0.0.1",
        help="Bind host for --debug-port (default: 127.0.0.1; use 0.0.0.0 inside containers)",
    )
    parser.add_argument(
        "--wait-for-debugger",
        action="store_true",
        help="Pause startup until an IDE attaches to --debug-port",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=None,
        help="Optional idle detach timeout in seconds (default: infinite)",
    )
    parser.add_argument(
        "--priority",
        type=int,
        default=10,
        help="Dev runner routing priority (default: 10, matching jaspRunner)",
    )
    args = parser.parse_args(argv)

    try:
        attach_dev_session(
            args.url,
            modules=args.modules,
            module_paths=args.paths,
            ui_dir=args.ui_dir,
            no_ui=args.no_ui,
            use_cache=not args.no_cache,
            post_mortem=args.pdb,
            debug_port=args.debug_port,
            debug_host=args.debug_host,
            wait_for_debugger=args.wait_for_debugger,
            idle_timeout_s=args.idle_timeout,
            priority=args.priority,
        )
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"[dev-python] error: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(cli_main())
