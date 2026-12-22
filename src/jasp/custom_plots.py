"""Generalized, language-agnostic Custom Plot Recipe system for NEO JASP Python SDK.

Design principles (mirrored 1:1 in R `jaspNg`):
  1. Zero closures / zero pickle: a recipe is a top-level named pure function
     `(args, data, ctx) -> bytes | str | Path`.
  2. Small structured plot inputs live in plain JSON (`recipes/<key>.json`); large
     tabular plot data lives in Arrow IPC sidecars (`recipes/<key>_<name>.arrow`).
  3. Format-typed (`"svg"`, `"png"`, or future extensible viewer kinds like `"gltf"`).
  4. `resizable` defaults to `True` (critical for crisp raster PNG resize & 300-DPI
     export); authors can opt out with `resizable=False`.
  5. Rendering library agnostic: return raw SVG/PNG bytes from any library, or use
     optional clearly-named convenience helpers like `matplotlib_render_helper(fig, ctx)`
     or `rgba_array_to_png(rgba, dpi=ctx.dpi)`.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import polars as pl
import pyarrow as pa
from pydantic import BaseModel, Field

PlotParamType = Literal["number", "boolean", "select", "string", "color"]

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_\-]+")


def _safe_token(raw: str, fallback: str = "item", max_len: int = 48) -> str:
    cleaned = _SAFE_TOKEN_RE.sub("_", str(raw or "")).strip("_")
    if not cleaned:
        cleaned = fallback
    return cleaned[:max_len]


def _digest_hex(data: bytes, length: int = 16) -> str:
    try:
        import blake3  # type: ignore[import-not-found]

        return blake3.blake3(data).hexdigest()[:length]
    except Exception:
        return hashlib.blake2b(data, digest_size=16).hexdigest()[:length]


class PlotParam(BaseModel):
    """Declarative UI control descriptor for a custom plot recipe parameter."""

    key: str
    label: str
    type: PlotParamType = "string"
    default: int | float | bool | str | None = None
    min: int | float | None = None
    max: int | float | None = None
    step: int | float | None = None
    options: list[str | dict[str, str]] | None = None
    description: str | None = None


def plot_param(
    key: str,
    label: str,
    *,
    default: int | float | bool | str | None = None,
    type: PlotParamType | None = None,
    choices: Sequence[str | tuple[str, str] | dict[str, str]] | None = None,
    min: int | float | None = None,
    max: int | float | None = None,
    step: int | float | None = None,
    color: bool = False,
    description: str | None = None,
) -> PlotParam:
    """Ergonomic constructor for a declarative custom-plot `PlotParam`."""
    inferred_type: PlotParamType
    norm_options: list[str | dict[str, str]] | None = None
    if choices is not None:
        inferred_type = "select"
        norm_options = []
        for item in choices:
            if isinstance(item, str):
                norm_options.append(item)
            elif isinstance(item, tuple) and len(item) == 2:
                norm_options.append({"value": str(item[0]), "label": str(item[1])})
            elif isinstance(item, dict) and "value" in item:
                norm_options.append(
                    {"value": str(item["value"]), "label": str(item.get("label", item["value"]))}
                )
            else:
                raise TypeError(f"Unsupported choice specification: {item!r}")
        if default is None and norm_options:
            first = norm_options[0]
            default = first if isinstance(first, str) else first["value"]
    elif type is not None:
        inferred_type = type
    elif color:
        inferred_type = "color"
    elif isinstance(default, bool):
        inferred_type = "boolean"
    elif isinstance(default, (int, float)):
        inferred_type = "number"
    else:
        inferred_type = "string"

    return PlotParam(
        key=str(key),
        label=str(label),
        type=inferred_type,
        default=default,
        min=min,
        max=max,
        step=step,
        options=norm_options,
        description=description,
    )


class CustomPlotRecipeSpec(BaseModel):
    """Wire metadata attached to `CustomPlotNode.recipe` in `neo-v2`."""

    name: str
    key: str
    argsRef: str
    dataRefs: dict[str, str] | None = None
    resizable: bool = True
    lockAspectRatio: bool = False
    params: list[PlotParam] = Field(default_factory=list)


@dataclass(frozen=True)
class PlotRenderContext:
    """Typed render context passed to every custom plot recipe function."""

    width: int = 480
    height: int = 320
    dpi: int = 96
    format: str = "svg"
    theme: dict[str, Any] = field(default_factory=lambda: {"mode": "light"})
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def width_in(self) -> float:
        return max(0.5, float(self.width) / 96.0)

    @property
    def height_in(self) -> float:
        return max(0.5, float(self.height) / 96.0)

    @property
    def pixel_width(self) -> int:
        return max(1, int(round(float(self.width) * float(self.dpi) / 96.0)))

    @property
    def pixel_height(self) -> int:
        return max(1, int(round(float(self.height) * float(self.dpi) / 96.0)))

    @property
    def is_dark(self) -> bool:
        return str(self.theme.get("mode", "light")).lower() == "dark"

    @property
    def background(self) -> str:
        bg = self.theme.get("background")
        if isinstance(bg, str) and bg:
            return bg
        return "#111827" if self.is_dark else "#ffffff"

    @property
    def foreground(self) -> str:
        fg = self.theme.get("foreground")
        if isinstance(fg, str) and fg:
            return fg
        return "#f3f4f6" if self.is_dark else "#111827"


RecipeCallable = Callable[[dict[str, Any], dict[str, pl.DataFrame], PlotRenderContext], bytes | str | Path]


@dataclass(frozen=True)
class PlotRecipeDefinition:
    """Registered server-side custom plot recipe definition."""

    name: str
    fn: RecipeCallable
    format: str = "svg"
    resizable: bool = True
    lock_aspect_ratio: bool = False
    params: tuple[PlotParam, ...] = ()

    def default_params(self) -> dict[str, Any]:
        return {p.key: p.default for p in self.params if p.default is not None}

    def merge_params(self, overrides: Mapping[str, Any] | None) -> dict[str, Any]:
        merged = self.default_params()
        if overrides:
            for k, v in overrides.items():
                if v is not None:
                    merged[str(k)] = v
        return merged


_GLOBAL_PLOT_RECIPES: dict[str, PlotRecipeDefinition] = {}


def plot_recipe(
    name: str,
    *,
    format: str = "svg",
    resizable: bool = True,
    lock_aspect_ratio: bool = False,
    params: Sequence[PlotParam] = (),
) -> Callable[[RecipeCallable], RecipeCallable]:
    """Register a top-level pure custom plot recipe `(args, data, ctx) -> bytes | str | Path`.

    Recipes are strictly closure-free: `args` is persisted as plain JSON and `data`
    tables as Arrow IPC sidecars inside `results_<rev>/recipes/`.
    """
    clean_name = str(name).strip()
    if not clean_name:
        raise ValueError("plot_recipe() requires a non-empty recipe name.")
    clean_fmt = str(format).strip().lower()
    if not clean_fmt:
        raise ValueError("plot_recipe() requires a non-empty format (e.g. 'svg' or 'png').")

    def decorator(fn: RecipeCallable) -> RecipeCallable:
        defn = PlotRecipeDefinition(
            name=clean_name,
            fn=fn,
            format=clean_fmt,
            resizable=bool(resizable),
            lock_aspect_ratio=bool(lock_aspect_ratio),
            params=tuple(params),
        )
        setattr(fn, "__jasp_plot_recipe__", defn)
        _GLOBAL_PLOT_RECIPES[clean_name] = defn
        return fn

    return decorator


def get_registered_plot_recipe(name: str) -> PlotRecipeDefinition | None:
    return _GLOBAL_PLOT_RECIPES.get(name)


def sanitize_plain_json(value: Any, *, path: str = "args") -> Any:
    """Validate and normalize `args` into strictly plain JSON (rejecting closures/functions/DataFrames)."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    # Support numpy scalar types cleanly without requiring numpy at import time.
    type_mod = type(value).__module__
    if type_mod == "numpy":
        if hasattr(value, "item") and getattr(value, "ndim", 1) == 0:
            return sanitize_plain_json(value.item(), path=path)
        if hasattr(value, "tolist"):
            return sanitize_plain_json(value.tolist(), path=path)
    if isinstance(value, (pl.DataFrame, pl.LazyFrame, pa.Table)):
        raise TypeError(
            f"Custom plot recipe '{path}' contains a DataFrame/Arrow table. "
            "Pass tabular data via `data={'name': df}` so it is stored as an Arrow IPC sidecar."
        )
    if callable(value):
        raise TypeError(
            f"Custom plot recipe '{path}' contains a callable/closure ({value!r}). "
            "Recipes must be closure-free: pass only plain JSON values in `args` and DataFrames in `data`."
        )
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(f"Custom plot recipe '{path}' dict keys must be strings, got {type(k).__name__}.")
            out[k] = sanitize_plain_json(v, path=f"{path}.{k}")
        return out
    if isinstance(value, (list, tuple)):
        return [sanitize_plain_json(v, path=f"{path}[{i}]") for i, v in enumerate(value)]
    raise TypeError(
        f"Custom plot recipe '{path}' contains non-JSON-serializable value of type {type(value).__name__}. "
        "Pass plain JSON primitives/lists/dicts in `args` and DataFrames in `data`."
    )


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
    tmp.write_bytes(payload)
    os.replace(tmp, target)


def _resolve_safe_rel_path(base_dir: Path, rel_path: str) -> Path:
    clean = str(rel_path or "").replace("\\", "/").strip()
    if not clean or clean.startswith("/") or ".." in Path(clean).parts:
        raise ValueError(f"Unsafe relative recipe path: {rel_path!r}")
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / clean).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Recipe path escapes results directory: {rel_path!r}") from exc
    return candidate


def _coerce_dataframe(value: Any, name: str) -> pl.DataFrame:
    if isinstance(value, pl.DataFrame):
        return value
    if isinstance(value, pl.LazyFrame):
        return value.collect()
    if isinstance(value, pa.Table):
        return pl.from_arrow(value)  # type: ignore[return-value]
    raise TypeError(
        f"Custom plot recipe data['{name}'] must be a Polars DataFrame/LazyFrame or PyArrow Table, "
        f"got {type(value).__name__}."
    )


def _coerce_rendered_bytes(result: bytes | str | Path) -> bytes:
    if isinstance(result, bytes):
        return result
    if isinstance(result, bytearray):
        return bytes(result)
    if isinstance(result, str):
        return result.encode("utf-8")
    if isinstance(result, Path):
        return result.read_bytes()
    raise TypeError(
        f"Custom plot recipe must return bytes, str (e.g. SVG text), or Path; got {type(result).__name__}."
    )


def default_dpi_for_format(fmt: str) -> int:
    """Default display DPI: 192 (2x HiDPI/Retina) for raster PNG, 96 for vector SVG."""
    return 192 if str(fmt).strip().lower() == "png" else 96


def persist_and_render_initial_recipe(
    recipe_def: PlotRecipeDefinition,
    *,
    output_dir: Path,
    args: Mapping[str, Any] | None = None,
    data: Mapping[str, Any] | None = None,
    format_override: str | None = None,
    width: int = 480,
    height: int = 320,
    dpi: int | None = None,
    resizable: bool | None = None,
    lock_aspect_ratio: bool | None = None,
    theme: dict[str, Any] | None = None,
) -> tuple[str, str, int, CustomPlotRecipeSpec]:
    """Save `recipes/<key>.json` + optional Arrow sidecars, execute initial render, return `(format, asset_rel, recipe_spec)`."""
    plain_args = sanitize_plain_json(dict(args or {}), path="args")
    args_bytes = json.dumps(plain_args, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

    data_frames: dict[str, pl.DataFrame] = {}
    data_ipc_bytes: dict[str, bytes] = {}
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(recipe_def.name.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(args_bytes)

    if data:
        for raw_name in sorted(data.keys()):
            safe_name = _safe_token(raw_name, fallback="table")
            df = _coerce_dataframe(data[raw_name], raw_name)
            data_frames[raw_name] = df
            buf = io.BytesIO()
            df.write_ipc(buf, compression="lz4")
            raw_ipc = buf.getvalue()
            data_ipc_bytes[safe_name] = raw_ipc
            hasher.update(b"\x01")
            hasher.update(raw_name.encode("utf-8"))
            hasher.update(b"\x02")
            hasher.update(raw_ipc)

    recipe_key = hasher.hexdigest()[:16]
    fmt = str(format_override or recipe_def.format).strip().lower()
    args_rel = f"recipes/{recipe_key}.json"
    args_abs = output_dir / args_rel
    if not args_abs.exists():
        _atomic_write_bytes(args_abs, args_bytes)

    data_refs: dict[str, str] = {}
    if data:
        for raw_name in sorted(data.keys()):
            safe_name = _safe_token(raw_name, fallback="table")
            rel = f"recipes/{recipe_key}_{safe_name}.arrow"
            abs_p = output_dir / rel
            if not abs_p.exists():
                _atomic_write_bytes(abs_p, data_ipc_bytes[safe_name])
            data_refs[raw_name] = rel

    eff_dpi = int(dpi) if dpi is not None else default_dpi_for_format(fmt)
    eff_theme = dict(theme) if theme else {"mode": "light"}
    ctx = PlotRenderContext(
        width=int(width),
        height=int(height),
        dpi=eff_dpi,
        format=fmt,
        theme=eff_theme,
        params=recipe_def.default_params(),
    )
    rendered_bytes = _coerce_rendered_bytes(recipe_def.fn(plain_args, data_frames, ctx))
    asset_hash = _digest_hex(rendered_bytes, 12)
    safe_rname = _safe_token(recipe_def.name, fallback="plot", max_len=32)
    asset_rel = f"plots/{safe_rname}_{recipe_key}_{asset_hash}.{fmt}"
    asset_abs = output_dir / asset_rel
    if not asset_abs.exists():
        _atomic_write_bytes(asset_abs, rendered_bytes)

    eff_resizable = recipe_def.resizable if resizable is None else bool(resizable)
    eff_lock = recipe_def.lock_aspect_ratio if lock_aspect_ratio is None else bool(lock_aspect_ratio)
    spec = CustomPlotRecipeSpec(
        name=recipe_def.name,
        key=recipe_key,
        argsRef=args_rel,
        dataRefs=data_refs if data_refs else None,
        resizable=eff_resizable,
        lockAspectRatio=eff_lock,
        params=list(recipe_def.params),
    )
    return fmt, asset_rel, eff_dpi, spec


def render_saved_plot_recipe(
    recipe_def: PlotRecipeDefinition,
    *,
    output_dir: Path,
    recipe_key: str,
    args_ref: str,
    data_refs: Mapping[str, str] | None = None,
    format: str | None = None,
    width: int = 480,
    height: int = 320,
    dpi: int = 96,
    theme: Mapping[str, Any] | None = None,
    params: Mapping[str, Any] | None = None,
) -> tuple[str, bool]:
    """Re-render a saved custom plot recipe into `renders/<hash>.<fmt>` with CAS cache reuse.

    Returns `(asset_rel_path, cache_hit)`.
    """
    fmt = str(format or recipe_def.format).strip().lower()
    merged_params = recipe_def.merge_params(params)
    theme_dict = dict(theme) if isinstance(theme, Mapping) else {"mode": "light"}

    cache_key_payload = json.dumps(
        {
            "recipe": recipe_def.name,
            "key": str(recipe_key),
            "format": fmt,
            "width": int(width),
            "height": int(height),
            "dpi": int(dpi),
            "theme": theme_dict,
            "params": merged_params,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    render_hash = _digest_hex(cache_key_payload, 16)
    safe_rname = _safe_token(recipe_def.name, fallback="plot", max_len=32)
    render_rel = f"renders/{safe_rname}_{render_hash}.{fmt}"
    render_abs = output_dir / render_rel
    if render_abs.is_file() and render_abs.stat().st_size > 0:
        return render_rel, True

    args_abs = _resolve_safe_rel_path(output_dir, args_ref)
    if not args_abs.is_file():
        raise FileNotFoundError(f"Saved recipe args file not found: {args_ref}")
    args_obj = json.loads(args_abs.read_text(encoding="utf-8"))
    if not isinstance(args_obj, dict):
        raise ValueError(f"Saved recipe args file must contain a JSON object: {args_ref}")

    data_frames: dict[str, pl.DataFrame] = {}
    if data_refs:
        for tbl_name, rel_arrow in data_refs.items():
            arrow_abs = _resolve_safe_rel_path(output_dir, rel_arrow)
            if not arrow_abs.is_file():
                raise FileNotFoundError(f"Saved recipe Arrow sidecar not found: {rel_arrow}")
            data_frames[str(tbl_name)] = pl.read_ipc(arrow_abs)

    ctx = PlotRenderContext(
        width=int(width),
        height=int(height),
        dpi=int(dpi),
        format=fmt,
        theme=theme_dict,
        params=merged_params,
    )
    rendered_bytes = _coerce_rendered_bytes(recipe_def.fn(args_obj, data_frames, ctx))
    _atomic_write_bytes(render_abs, rendered_bytes)
    return render_rel, False


# ── Optional Clearly-Named Convenience Rendering Helpers ─────────────────────


def matplotlib_render_helper(
    fig: Any,
    ctx: PlotRenderContext,
    *,
    close: bool = True,
    tight: bool = True,
    transparent: bool = False,
) -> bytes:
    """Optional helper for `matplotlib.figure.Figure` inside a `@jasp.plot_recipe`.

    Applies `ctx.width`/`ctx.height`/`ctx.dpi`/`ctx.format` (`"svg"` or `"png"`) and
    theme background automatically, returning raw bytes. Requires `matplotlib` only
    when called.
    """
    fmt = ctx.format.lower()
    if fmt not in ("svg", "png"):
        raise ValueError(f"matplotlib_render_helper supports 'svg' and 'png', got {fmt!r}.")
    if hasattr(fig, "set_size_inches"):
        fig.set_size_inches(ctx.width_in, ctx.height_in)
    buf = io.BytesIO()
    save_kwargs: dict[str, Any] = {
        "format": fmt,
        "dpi": int(ctx.dpi),
        "transparent": bool(transparent),
    }
    if not transparent:
        save_kwargs["facecolor"] = ctx.background
    if tight:
        save_kwargs["bbox_inches"] = "tight"
    fig.savefig(buf, **save_kwargs)
    if close:
        try:
            import matplotlib.pyplot as plt  # type: ignore[import-not-found]

            plt.close(fig)
        except Exception:
            pass
    return buf.getvalue()


def rgba_array_to_png(rgba: Any, *, dpi: int = 96) -> bytes:
    """Encode an `(H, W, 4)` uint8 RGBA NumPy array directly into PNG bytes (zero PIL/matplotlib deps).

    Embeds a standard `pHYs` chunk matching `dpi` so PDF/Word exporters preserve physical size.
    """
    import numpy as np

    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"rgba_array_to_png expects shape (H, W, 4), got {arr.shape!r}")
    height, width, _ = arr.shape
    if height <= 0 or width <= 0:
        raise ValueError("rgba_array_to_png requires positive width and height")

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    # Prepend filter byte 0 (None) to every scanline in one vectorized op.
    scanlines = np.empty((height, width * 4 + 1), dtype=np.uint8)
    scanlines[:, 0] = 0
    scanlines[:, 1:] = arr.reshape(height, width * 4)
    compressed = zlib.compress(scanlines.tobytes(), level=3)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    ppm = max(1, int(round(float(dpi) / 0.0254)))
    phys = struct.pack(">IIB", ppm, ppm, 1)

    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"pHYs", phys)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )
