"""Zero-copy Arrow dataset handles over unified `jasp-table-v3` manifests (pure Polars, zero pyarrow)."""

from __future__ import annotations

import io
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

import blake3
import polars as pl
from pydantic import BaseModel, Field, PrivateAttr

TABLE_FORMAT_VERSION = "jasp-table-v3"
INLINE_LEVELS_THRESHOLD = 256

_VIEW_CAST_SUFFIXES = ("_scale", "_nominal", "_ordinal", "_unstructured")
_VALID_VIEW_CASTS = frozenset({"scale", "nominal", "ordinal", "unstructured"})
_TOKEN_PREFIX = "jasp_enc_hex_"
_TOKEN_SUFFIX = "_end"
_TOKEN_RE = re.compile(r"^jasp_enc_hex_((?:[0-9a-f]{2})+)_end$")
_TOKEN_ALIAS_RE = re.compile(r"^jasp_enc_hex_((?:[0-9a-f]{2})+)_end(?:_(?:scale|nominal|ordinal|unstructured))$")
_EMBEDDED_TOKEN_RE = re.compile(
    r"jasp_enc_hex_((?:[0-9a-f]{2})+)_end(?:_(?:scale|nominal|ordinal|unstructured))?"
)
_SAFE_SLUG_CHARS_RE = re.compile(r"[^A-Za-z0-9_\-]+")
_VALID_TABLE_KINDS = frozenset({"dataset", "view"})
_VALID_MEASURES = frozenset({"scale", "ordinal", "nominal", "unstructured"})
_VALID_SEMANTICS = frozenset({"currency", "percent", "fixed", "scientific", "unit"})

# Canonical 10 physical Arrow data types in `jasp-table-v3` -> wire names exposed on `ColumnMeta`.
_V3_DATA_TYPE_TO_WIRE: dict[str, str] = {
    "float64": "float64",
    "int64": "int64",
    "decimal128": "decimal",
    "date32": "date",
    "timestamp": "datetime",
    "time64": "time",
    "duration": "duration",
    "boolean": "boolean",
    "dictionary": "categorical",
    "utf8": "text",
}

# Normalize either canonical v3 physical type names or wire-name shorthands to canonical v3 names.
_ANY_DATA_TYPE_TO_V3: dict[str, str] = {
    "float64": "float64",
    "float32": "float64",
    "double": "float64",
    "float": "float64",
    "int64": "int64",
    "int32": "int64",
    "integer": "int64",
    "decimal128": "decimal128",
    "decimal": "decimal128",
    "date32": "date32",
    "date": "date32",
    "timestamp": "timestamp",
    "datetime": "timestamp",
    "time64": "time64",
    "time": "time64",
    "duration": "duration",
    "boolean": "boolean",
    "bool": "boolean",
    "dictionary": "dictionary",
    "categorical": "dictionary",
    "utf8": "utf8",
    "string": "utf8",
    "text": "utf8",
}

# Structural keys in `ResultDocument` JSON that must stay encoded/path-safe/stable.
_RESULT_STRUCTURAL_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "key",
        "col",
        "field",
        "dataRef",
        "rowsRef",
        "asset",
        "recipeKey",
        "recipe",
        "argsRef",
        "dataRefs",
        "format",
        "name",
        "schemaVersion",
        "type",
        "kind",
        "status",
        "stepId",
        "metric",
        "url",
        "outputKey",
        "targetDatasetId",
        "output_key",
        "dataset_id",
        "token",
    }
)


@dataclass(frozen=True)
class ColumnMeta:
    """Three-axis column descriptor (physical Arrow store, semantic format, measurement level)."""

    name: str
    display_name: str
    measure: str                      # "scale" | "ordinal" | "nominal"
    data_type: str                    # "float64" | "int64" | "decimal" | "date" | "datetime" | "time" | "duration" | "boolean" | "categorical" | "text"
    semantic: str | None = None       # "currency" | "percent" | "fixed" | "scientific" | "unit"
    currency_code: str | None = None
    timezone: str | None = None
    decimals: int | None = None
    decimal_scale: int | None = None
    duration_unit: str | None = None
    unit_label: str | None = None
    date_format: str | None = None
    description: str | None = None
    labels: dict[str, str] | None = None
    empty_values: tuple[str, ...] | None = None
    ordered: bool = False


def _normalize_measure(raw: Any) -> str | None:
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val in _VALID_MEASURES:
            return val
    return None


def _normalize_semantic(raw: Any) -> str | None:
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val in _VALID_SEMANTICS:
            return val
    return None


def _normalize_nonempty_str(raw: Any) -> str | None:
    if isinstance(raw, str):
        val = raw.strip()
        if val:
            return val
    return None


def _normalize_nonneg_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return raw if raw >= 0 else None
    if isinstance(raw, str):
        s = raw.strip()
        if s:
            try:
                v = int(s)
                return v if v >= 0 else None
            except ValueError:
                return None
    return None


def _normalize_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if s:
            try:
                return int(s)
            except ValueError:
                return None
    return None


def _normalize_v3_data_type(raw: Any) -> str | None:
    if isinstance(raw, str):
        return _ANY_DATA_TYPE_TO_V3.get(raw.strip().lower())
    return None


def _default_measure_for_v3_data_type(v3_data_type: str) -> str:
    """Match Rust `ColumnArrowType::default_measure` in `wire::table_manifest`."""
    if v3_data_type in ("float64", "int64", "decimal128", "date32", "timestamp", "duration"):
        return "scale"
    if v3_data_type == "time64":
        return "ordinal"
    if v3_data_type == "utf8":
        return "unstructured"
    return "nominal"


def _infer_v3_data_type_from_polars(dtype: pl.DataType, *, has_levels: bool = False) -> str:
    """Map a Polars DataType to one of the 10 canonical `jasp-table-v3` physical types."""
    if dtype.is_float():
        return "float64"
    if dtype.is_integer():
        return "int64"
    if isinstance(dtype, pl.Decimal) or dtype == pl.Decimal:
        return "decimal128"
    if dtype == pl.Date:
        return "date32"
    if isinstance(dtype, pl.Datetime) or dtype == pl.Datetime:
        return "timestamp"
    if dtype == pl.Time:
        return "time64"
    if isinstance(dtype, pl.Duration) or dtype == pl.Duration:
        return "duration"
    if dtype == pl.Boolean:
        return "boolean"
    if isinstance(dtype, pl.Enum) or dtype == pl.Categorical:
        return "dictionary"
    if dtype == pl.String:
        return "dictionary" if has_levels else "utf8"
    if dtype == pl.Null:
        return "float64"
    return "utf8"


def _normalize_column_format(
    fmt: Mapping[str, Any] | None = None,
    legacy_meta: Mapping[str, str] | None = None,
    *,
    decimal_scale: int | None = None,
    timezone: str | None = None,
) -> dict[str, Any]:
    """Build a canonical `ColumnFormat` dict (omitting None/default values) from structured
    `format` and/or legacy `jasp:*` metadata dicts."""
    src_fmt = fmt if isinstance(fmt, Mapping) else {}
    src_leg = legacy_meta if isinstance(legacy_meta, Mapping) else {}

    out: dict[str, Any] = {}

    eff_scale = _normalize_int(src_fmt.get("decimal_scale"))
    if eff_scale is None:
        eff_scale = _normalize_int(src_leg.get("jasp:decimal_scale"))
    if eff_scale is None and decimal_scale is not None:
        eff_scale = int(decimal_scale)
    if eff_scale is not None:
        out["decimal_scale"] = eff_scale

    eff_sem = _normalize_semantic(src_fmt.get("semantic"))
    if eff_sem is None:
        eff_sem = _normalize_semantic(src_leg.get("jasp:semantic"))
    if eff_sem is not None:
        out["semantic"] = eff_sem

    raw_cc = _normalize_nonempty_str(src_fmt.get("currency_code")) or _normalize_nonempty_str(
        src_leg.get("jasp:currency_code")
    )
    if raw_cc is not None:
        out["currency_code"] = raw_cc.upper()

    eff_tz = (
        _normalize_nonempty_str(src_fmt.get("timezone"))
        or _normalize_nonempty_str(src_leg.get("jasp:timezone"))
        or _normalize_nonempty_str(timezone)
    )
    if eff_tz is not None:
        out["timezone"] = eff_tz

    eff_dec = _normalize_nonneg_int(src_fmt.get("decimals"))
    if eff_dec is None:
        eff_dec = _normalize_nonneg_int(src_leg.get("jasp:decimals"))
    if eff_dec is not None:
        out["decimals"] = eff_dec

    raw_du = _normalize_nonempty_str(src_fmt.get("duration_unit")) or _normalize_nonempty_str(
        src_leg.get("jasp:duration_unit")
    )
    if raw_du is not None:
        out["duration_unit"] = raw_du.lower()

    eff_unit = (
        _normalize_nonempty_str(src_fmt.get("unit_label"))
        or _normalize_nonempty_str(src_fmt.get("unit"))
        or _normalize_nonempty_str(src_leg.get("jasp:unit_label"))
        or _normalize_nonempty_str(src_leg.get("jasp:unit"))
    )
    if eff_unit is not None:
        out["unit_label"] = eff_unit

    eff_df = _normalize_nonempty_str(src_fmt.get("date_format")) or _normalize_nonempty_str(
        src_leg.get("jasp:date_format")
    )
    if eff_df is not None:
        out["date_format"] = eff_df

    return out


def _column_meta_from_v3_entry(entry: Mapping[str, Any]) -> ColumnMeta:
    """Build a three-axis `ColumnMeta` directly from a `jasp-table-v3` `TableColumn` entry."""
    phys = str(entry["name"])
    disp = _normalize_nonempty_str(entry.get("display_name")) or phys

    raw_dt = str(entry["data_type"]).strip().lower()
    if raw_dt not in _V3_DATA_TYPE_TO_WIRE:
        raise ValueError(f"Unsupported jasp-table-v3 data_type {raw_dt!r} on column {phys!r}")
    wire_dt = _V3_DATA_TYPE_TO_WIRE[raw_dt]

    measure = _normalize_measure(entry.get("measure"))
    if measure is None:
        raise ValueError(
            f"Invalid jasp-table-v3 measure {entry.get('measure')!r} on column {phys!r}"
        )

    raw_fmt = entry.get("format")
    if raw_fmt is not None and not isinstance(raw_fmt, Mapping):
        raise ValueError(f"Column {phys!r} 'format' must be a JSON object or null")
    fmt = raw_fmt if isinstance(raw_fmt, Mapping) else {}

    semantic = _normalize_semantic(fmt.get("semantic"))
    raw_cc = _normalize_nonempty_str(fmt.get("currency_code"))
    currency_code = raw_cc.upper() if raw_cc else None
    timezone = _normalize_nonempty_str(fmt.get("timezone"))
    decimals = _normalize_nonneg_int(fmt.get("decimals"))
    decimal_scale = _normalize_int(fmt.get("decimal_scale"))
    raw_du = _normalize_nonempty_str(fmt.get("duration_unit"))
    duration_unit = raw_du.lower() if raw_du else None
    unit_label = _normalize_nonempty_str(fmt.get("unit_label"))
    date_format = _normalize_nonempty_str(fmt.get("date_format"))

    description = _normalize_nonempty_str(entry.get("description"))

    raw_labels = entry.get("labels")
    labels: dict[str, str] | None = None
    if isinstance(raw_labels, Mapping) and raw_labels:
        labels = {str(k): str(v) for k, v in raw_labels.items()}

    raw_empty = entry.get("empty_values")
    empty_values: tuple[str, ...] | None = None
    if isinstance(raw_empty, list) and raw_empty:
        empty_values = tuple(str(v) for v in raw_empty)

    return ColumnMeta(
        name=phys,
        display_name=disp,
        measure=measure,
        data_type=wire_dt,
        semantic=semantic,
        currency_code=currency_code,
        timezone=timezone,
        decimals=decimals,
        decimal_scale=decimal_scale,
        duration_unit=duration_unit,
        unit_label=unit_label,
        date_format=date_format,
        description=description,
        labels=labels,
        empty_values=empty_values,
        ordered=(measure == "ordinal"),
    )


# ── Path Validation & Content-Addressed Levels Blob Helpers ──────────────────


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def _resolve_manifest_blob_path(
    raw_path: Any,
    manifest_dir: Path,
    *,
    allow_absolute: bool,
    expected_ext: str,
    label: str,
) -> Path:
    """Validate and resolve a `jasp-table-v3` blob path against `manifest_dir`.

    - Rejects empty strings, null bytes, wrong extensions, and `..` traversal in ALL paths.
    - Rejects backslashes and drive-like colons in relative paths, verifying containment inside
      `manifest_dir`.
    - Permits safe absolute paths ONLY when `allow_absolute=True` (`kind == "view"`).
    """
    if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
        raise ValueError(f"Invalid {label} path: {raw_path!r}")
    if not raw_path.lower().endswith(expected_ext):
        raise ValueError(f"Unsafe {label} path {raw_path!r}: expected '{expected_ext}' extension")

    # Reject `..` segments regardless of slash style (POSIX or Windows).
    normalized_segs = raw_path.replace("\\", "/").split("/")
    if ".." in normalized_segs:
        raise ValueError(f"Unsafe {label} path {raw_path!r}: '..' path traversal is forbidden")

    p = Path(raw_path)
    if p.is_absolute():
        if not allow_absolute:
            raise ValueError(
                f"Absolute {label} path {raw_path!r} is not permitted in kind='dataset' manifests"
            )
        if ".." in p.parts:
            raise ValueError(f"Unsafe absolute {label} path {raw_path!r}")
        return p

    if "\\" in raw_path or ":" in raw_path or raw_path.startswith("/"):
        raise ValueError(f"Unsafe relative {label} path {raw_path!r}")

    base_resolved = manifest_dir.resolve()
    candidate = (base_resolved / p).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Relative {label} path {raw_path!r} escapes manifest directory") from exc
    return candidate


def _levels_compact_json(levels: Sequence[str]) -> bytes:
    return json.dumps(
        [str(lv) for lv in levels],
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def levels_blob_hash(levels: Sequence[str]) -> str:
    """Deterministic 24-char lowercase hex BLAKE3 hash matching Rust `wire::table_manifest::levels_blob_hash`."""
    h = blake3.blake3(b"jasp-levels-v1\x00")
    h.update(_levels_compact_json(levels))
    return h.hexdigest()[:24]


def levels_blob_rel_path(levels: Sequence[str]) -> str:
    """Deterministic relative path `"meta/levels_<blake3_24>.json"`."""
    return f"meta/levels_{levels_blob_hash(levels)}.json"


def write_levels_blob(base_dir: str | Path, levels: Sequence[str]) -> str:
    """Atomically write compact UTF-8 JSON levels to `<base_dir>/meta/levels_<blake3_24>.json`.

    Content-addressed and idempotent: skips rewriting if the exact file already exists.
    Returns the relative path `"meta/levels_<24hex>.json"`.
    """
    compact = _levels_compact_json(levels)
    h = blake3.blake3(b"jasp-levels-v1\x00")
    h.update(compact)
    rel_path = f"meta/levels_{h.hexdigest()[:24]}.json"
    abs_path = Path(base_dir) / rel_path
    if not abs_path.is_file():
        _atomic_write_bytes(abs_path, compact)
    return rel_path


def store_column_levels(
    base_dir: str | Path,
    levels: Sequence[str] | None,
) -> tuple[list[str] | None, str | None]:
    """Apply `jasp-table-v3` invariant T5 (`INLINE_LEVELS_THRESHOLD = 256`):
    - `None` -> `(None, None)`
    - `len(levels) <= 256` -> `(list(levels), None)` (no `meta/` directory created)
    - `len(levels) > 256`  -> `(None, "meta/levels_<24hex>.json")`
    """
    if levels is None:
        return None, None
    lvls = [str(lv) for lv in levels]
    if len(lvls) <= INLINE_LEVELS_THRESHOLD:
        return lvls, None
    return None, write_levels_blob(base_dir, lvls)


def resolve_column_levels(
    col_entry: Mapping[str, Any],
    manifest_dir: str | Path,
    *,
    allow_absolute: bool = False,
) -> list[str] | None:
    """Resolve ordered factor levels from a `TableColumn` / `ColumnDescriptor` entry.

    - Enforces mutual exclusion between `levels` and `levels_blob`.
    - Returns inline `levels` immediately when present.
    - When `levels_blob` is present, validates the path, reads bytes via `Path.read_bytes()`
      (opening and closing 1 FD immediately — O(1) FDs), and parses the JSON string array.
    """
    inline = col_entry.get("levels")
    blob_ref = col_entry.get("levels_blob")
    col_label = str(col_entry.get("name") or col_entry.get("display_name") or "<column>")

    if inline is not None and blob_ref is not None:
        raise ValueError(
            f"Column {col_label!r} sets both 'levels' and 'levels_blob' (mutually exclusive)"
        )

    if inline is not None:
        if not isinstance(inline, list):
            raise ValueError(f"Column {col_label!r} 'levels' must be a JSON array")
        return [str(v) for v in inline]

    if blob_ref is not None:
        resolved = _resolve_manifest_blob_path(
            blob_ref,
            Path(manifest_dir),
            allow_absolute=allow_absolute,
            expected_ext=".json",
            label=f"column '{col_label}' levels_blob",
        )
        raw = resolved.read_bytes()
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, list):
            raise ValueError(f"Levels blob '{resolved}' must contain a JSON array of strings")
        return [str(v) for v in parsed]

    return None


# ── D11 Column Token Encoding / Decoding & Factor Ordering Helpers ───────────


def _d11_encode_name(display_name: str) -> str:
    return f"{_TOKEN_PREFIX}{display_name.encode('utf-8').hex()}{_TOKEN_SUFFIX}"


def decode_jasp_token(value: str) -> str | None:
    """Stateless D11 hex decoder for `jasp_enc_hex_<hex>_end` or `jasp_enc_hex_<hex>_end_<type>`.

    Prefer schema-gated `Dataset.decode_text` / `jasp.decode` at runtime; this helper is
    exposed for inspection and diagnostics.
    """
    if not value.startswith(_TOKEN_PREFIX):
        return None
    m = _TOKEN_RE.match(value) or _TOKEN_ALIAS_RE.match(value)
    if m is None:
        return None
    try:
        return bytes.fromhex(m.group(1)).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None


def slug_node_id(raw_id: str) -> str:
    """Replace embedded D11 `jasp_enc_hex_<hex>_end` tokens in a structural node ID with a
    clean, deterministic, path-safe ASCII slug.

    Plain IDs without D11 tokens are returned untouched. When a decoded column name contains
    characters outside `[A-Za-z0-9_-]` (e.g. spaces, punctuation, Unicode), a deterministic
    6-hex BLAKE3 suffix of the original token is appended to prevent collisions between names
    like `"My Score (%)"` and `"My Score ($)"`.
    """
    if not raw_id or _TOKEN_PREFIX not in raw_id:
        return raw_id

    def _replace(m: re.Match[str]) -> str:
        full = m.group(0)
        try:
            decoded = bytes.fromhex(m.group(1)).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            return full
        cleaned = _SAFE_SLUG_CHARS_RE.sub("_", decoded).strip("_")
        digest = blake3.blake3(full.encode("utf-8")).hexdigest()[:6]
        if _TOKEN_PREFIX in cleaned:
            return f"col_{digest}"
        if cleaned == decoded and cleaned:
            return cleaned
        return f"{cleaned}_{digest}" if cleaned else f"col_{digest}"

    return _EMBEDDED_TOKEN_RE.sub(_replace, raw_id)


def safe_slug_id(prefix: str, text: str = "", idx: int | None = None) -> str:
    """Create a deterministic D11-token-free ASCII node ID (e.g. `safe_slug_id('plot', col, 0)`)."""
    slug = slug_node_id(str(text))
    cleaned = _SAFE_SLUG_CHARS_RE.sub("_", slug).strip("_")
    if idx is not None:
        return f"{prefix}_{idx}_{cleaned}" if cleaned else f"{prefix}_{idx}"
    return f"{prefix}_{cleaned}" if cleaned else prefix


def format_term_display(
    term: str | Sequence[str],
    display_fn: Callable[[str], str] | None = None,
    *,
    sep: str = " * ",
) -> str:
    """Format a model term (column token or interaction tuple) into a readable display label."""
    fn = display_fn if display_fn is not None else (lambda s: decode_jasp_token(s) or s)
    if isinstance(term, str):
        parts = [p.strip() for p in re.split(r"\s*[:*×]\s*", term) if p.strip()]
        return sep.join(fn(p) for p in parts) if parts else fn(term)
    return sep.join(fn(str(p)) for p in term if str(p))


def format_level_value(val: Any) -> str:
    """Format a factor level cleanly (`0`/`1` ints without `.0`, booleans as `TRUE`/`FALSE`, strings intact)."""
    if val is None:
        return ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if math.isfinite(val) and val.is_integer():
            return str(int(val))
        return str(val)
    # Handle numpy scalar types without eagerly importing numpy
    type_name = type(val).__module__
    if type_name == "numpy":
        py_val = val.item()
        return format_level_value(py_val)
    return str(val)


def series_to_numeric(series: pl.Series) -> pl.Series:
    """Cast a Polars `Series` (numeric, Decimal, Boolean, String/Enum/Categorical) to `Float64` (`strict=False`)."""
    dtype = series.dtype
    if dtype == pl.Float64:
        return series
    if dtype.is_numeric() or isinstance(dtype, pl.Decimal) or dtype == pl.Boolean:
        return series.cast(pl.Float64, strict=False)
    if isinstance(dtype, (pl.Enum, pl.Categorical)):
        return series.cast(pl.String).str.strip_chars().cast(pl.Float64, strict=False)
    if dtype == pl.String:
        return series.str.strip_chars().cast(pl.Float64, strict=False)
    return series.cast(pl.Float64, strict=False)


def series_to_factor_labels(series: pl.Series) -> list[str | None]:
    """Convert a Polars `Series` to clean string factor labels (`None` for nulls/NaNs, ints without `.0`)."""
    dtype = series.dtype
    if dtype.is_float():
        out: list[str | None] = []
        for v in series.to_list():
            if v is None or (isinstance(v, float) and math.isnan(v)):
                out.append(None)
            else:
                out.append(format_level_value(v))
        return out
    return [None if v is None else format_level_value(v) for v in series.to_list()]


def factor_levels(series: pl.Series, *, observed_only: bool = True) -> list[str]:
    """Return canonical JASP factor level order for a Polars `Series`.

    Preserves explicit JASP / manifest level order when `series` has `pl.Enum` dtype
    (automatically produced by `jasp.Dataset` for `data_type == "dictionary"` columns), sorts
    numeric, boolean, and temporal (`Date`, `Datetime`, `Time`, `Duration`) columns in
    native ascending order, and falls back to alphabetical order for plain string /
    unordered `pl.Categorical` columns.
    """
    dtype = series.dtype
    if isinstance(dtype, pl.Enum):
        cats = [str(c) for c in dtype.categories.to_list()]
        if not observed_only:
            return cats
        obs = set(series.drop_nulls().cast(pl.String).unique().to_list())
        return [c for c in cats if c in obs]

    clean = series.drop_nulls()
    if dtype.is_float():
        clean = clean.drop_nans()
    if clean.len() == 0:
        return []
    if isinstance(dtype, pl.Duration):
        return [str(v) for v in clean.unique().sort().to_list()]
    if dtype.is_numeric() or dtype == pl.Boolean or dtype.is_temporal():
        return [str(v) for v in clean.unique().sort().cast(pl.String).to_list()]
    return sorted(str(v) for v in clean.cast(pl.String).unique().to_list())


def factor_codes(
    series: pl.Series,
    levels: Sequence[str] | None = None,
) -> tuple[list[str], list[int | None]]:
    """Return `(levels, codes)` mapping each observation in `series` to its 0-based level index.

    Nulls, IEEE `NaN`s, and values not in explicit `levels` map to `None`. Uses `factor_levels`
    when `levels` is omitted so JASP's factor ordering is preserved automatically.
    """
    lvls = [str(lv) for lv in levels] if levels is not None else factor_levels(series, observed_only=True)
    idx_map = {lv: i for i, lv in enumerate(lvls)}
    s = series.fill_nan(None) if series.dtype.is_float() else series
    if isinstance(s.dtype, pl.Duration):
        str_vals = [str(v) if v is not None else None for v in s.to_list()]
    else:
        str_vals = s.cast(pl.String).to_list()
    codes = [idx_map.get(v) if v is not None else None for v in str_vals]
    return lvls, codes


def _compile_token_regex(token_to_display: dict[str, str]) -> re.Pattern[str] | None:
    """Build a single-pass, schema-gated, boundary-guarded regex over known D11 tokens."""
    if not token_to_display:
        return None
    keys = sorted(token_to_display.keys(), key=len, reverse=True)
    parts: list[str] = []
    for k in keys:
        escaped = re.escape(k)
        if k.endswith(_TOKEN_SUFFIX) or any(k.endswith(s) for s in _VIEW_CAST_SUFFIXES):
            parts.append(escaped)
        else:
            parts.append(f"{escaped}(?![0-9a-f])")
    return re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(parts) + r")")


# ── Pure-Polars Blob Scanner ─────────────────────────────────────────────────


def _scan_blobs_polars(
    col_specs: Sequence[tuple[str, str, str, list[str] | None]],
) -> pl.LazyFrame:
    """Build a lazy Polars scan over `(path, blob_col, out_name, enum_levels)` tuples grouped
    by distinct `.arrow` blob path so each blob file is opened ONCE, preserving exact requested
    column order and casting `dictionary` columns directly to `pl.Enum(levels)`."""
    if not col_specs:
        return pl.DataFrame().lazy()

    by_path: dict[str, list[tuple[int, str, str, list[str] | None]]] = {}
    for out_idx, (path, blob_col, out_name, enum_levels) in enumerate(col_specs):
        by_path.setdefault(path, []).append((out_idx, blob_col, out_name, enum_levels))

    scans: list[pl.LazyFrame] = []
    emitted_order: list[int] = []
    for path, items in by_path.items():
        exprs = []
        for _, blob_col, out_name, enum_levels in items:
            expr = pl.col(blob_col)
            if enum_levels:
                expr = expr.cast(pl.Enum(enum_levels))
            exprs.append(expr.alias(out_name))
        scans.append(pl.scan_ipc(path).select(exprs))
        emitted_order.extend(out_idx for out_idx, _, _, _ in items)

    lf = scans[0] if len(scans) == 1 else pl.concat(scans, how="horizontal")
    if emitted_order != list(range(len(col_specs))):
        lf = lf.select([out_name for _, _, out_name, _ in col_specs])
    return lf


# ── Pure-Polars `jasp-table-v3` Manifest Writer ──────────────────────────────


def _hash_polars_column_v3(
    *,
    name: str,
    v3_data_type: str,
    measure: str,
    fmt: dict[str, Any],
    levels: Sequence[str] | None,
    labels: Mapping[str, str] | None,
    description: str | None,
    empty_values: Sequence[str] | None,
    series: pl.Series,
) -> str:
    """Deterministic per-column BLAKE3 content hash for `write_table_manifest_v3` / `Dataset.from_polars`."""
    h = blake3.blake3(b"jasp-col-v3\x00")
    h.update(name.encode("utf-8"))
    h.update(b"\x00")
    h.update(v3_data_type.encode("utf-8"))
    h.update(b"\x00")
    h.update(measure.encode("utf-8"))
    h.update(b"\x00")
    meta_canon = json.dumps(
        {
            "format": fmt,
            "levels": list(levels) if levels is not None else None,
            "labels": dict(sorted(labels.items())) if labels else None,
            "description": description,
            "empty_values": list(empty_values) if empty_values else None,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    h.update(meta_canon)
    h.update(b"\x00")
    buf = io.BytesIO()
    pl.DataFrame([series.alias("c")]).write_ipc(buf, compression="uncompressed")
    h.update(buf.getvalue())
    return h.hexdigest()


def write_table_manifest_v3(
    df: pl.DataFrame,
    manifest_path: str | Path,
    *,
    dataset_id: str = "ds-1",
    dataset_uid: str | None = None,
    kind: Literal["dataset", "view"] = "dataset",
    revision: int = 0,
    row_rev: int = 0,
    column_types: Mapping[str, str] | None = None,
    column_data_types: Mapping[str, str] | None = None,
    column_formats: Mapping[str, Mapping[str, Any]] | None = None,
    column_metadata: Mapping[str, Mapping[str, str]] | None = None,
    levels: Mapping[str, Sequence[str]] | None = None,
    labels: Mapping[str, Mapping[Any, str]] | None = None,
    descriptions: Mapping[str, str] | None = None,
    empty_values: Mapping[str, Sequence[str]] | None = None,
    display_names: Mapping[str, str] | None = None,
    encode_d11: bool = False,
    strings_as_dictionary: bool = False,
    row_ids: Sequence[int] | None = None,
    base_rows: int | None = None,
    base_row_rev: int | None = None,
    view_id: str | None = None,
    view_casts: Mapping[str, str] | None = None,
    row_mask_hash: str | None = None,
) -> tuple[Path, dict[str, str]]:
    """Write a pure-Polars `jasp-table-v3` manifest JSON (`dataset` or `view`), pure `.arrow`
    blob (`cols/g_<16hex>.arrow`), optional `rows/r_<16hex>.arrow`, and content-addressed
    `meta/levels_<24hex>.json` for any categorical column with `> 256` levels.

    Returns `(manifest_path, display_to_token)`.
    """
    if kind not in _VALID_TABLE_KINDS:
        raise ValueError(f"Invalid table kind {kind!r}; expected 'dataset' or 'view'")

    p = Path(manifest_path)
    if p.suffix.lower() != ".json":
        p = (p / "rev_0.json") if (p.exists() and p.is_dir()) else p.with_suffix(".json")
    base_dir = p.parent
    base_dir.mkdir(parents=True, exist_ok=True)

    eff_uid = (
        dataset_uid
        if dataset_uid is not None
        else blake3.blake3(
            f"jasp-polars-ds-v3\x00{dataset_id}\x00{df.height}".encode("utf-8")
        ).hexdigest()[:16]
    )

    blob_series: list[pl.Series] = []
    col_records: list[dict[str, Any]] = []
    display_to_token: dict[str, str] = {}
    used_names: set[str] = {c for c in df.columns if c}

    for idx, orig_name in enumerate(df.columns):
        series = df.get_column(orig_name)
        dtype = series.dtype
        legacy_meta = column_metadata.get(orig_name) if column_metadata else None
        fmt_override = column_formats.get(orig_name) if column_formats else None

        eff_name = orig_name
        if not eff_name:
            cand = f"V{idx + 1}"
            suffix = 2
            while cand in used_names:
                cand = f"V{idx + 1}_{suffix}"
                suffix += 1
            eff_name = cand
            used_names.add(eff_name)

        disp_name = (
            str(display_names[orig_name])
            if (display_names is not None and orig_name in display_names)
            else (
                _normalize_nonempty_str(legacy_meta.get("jasp:display_name"))
                if legacy_meta
                else None
            )
            or eff_name
        )

        explicit_lvls = levels.get(orig_name) if (levels is not None and orig_name in levels) else None
        explicit_dt_raw = (
            column_data_types[orig_name]
            if (column_data_types is not None and orig_name in column_data_types)
            else (legacy_meta.get("jasp:data_type") if legacy_meta else None)
        )
        explicit_dt = _normalize_v3_data_type(explicit_dt_raw) if explicit_dt_raw is not None else None
        if explicit_dt_raw is not None and explicit_dt is None:
            raise ValueError(f"Unknown data_type {explicit_dt_raw!r} for column {orig_name!r}")

        if explicit_dt is not None:
            v3_dt = explicit_dt
        elif explicit_lvls is not None:
            v3_dt = "dictionary"
        elif strings_as_dictionary and dtype == pl.String:
            v3_dt = "dictionary"
        else:
            v3_dt = _infer_v3_data_type_from_polars(dtype, has_levels=False)

        raw_measure = (
            column_types[orig_name]
            if (column_types is not None and orig_name in column_types)
            else (
                (legacy_meta.get("jasp:measure") or legacy_meta.get("jasp:type"))
                if legacy_meta
                else None
            )
        )
        measure = _normalize_measure(raw_measure) if raw_measure is not None else None
        if raw_measure is not None and measure is None:
            raise ValueError(
                f"Invalid measure {raw_measure!r} for column {orig_name!r}; expected 'scale', 'ordinal', or 'nominal'"
            )
        if measure is None:
            measure = _default_measure_for_v3_data_type(v3_dt)

        # Normalize storage series for pure `.arrow` blob (zero Polars private `_PL_ENUM_*` metadata).
        store_series = series
        inferred_lvls: list[str] | None = None
        if isinstance(dtype, pl.Enum):
            inferred_lvls = [str(c) for c in dtype.categories.to_list()]
            store_series = series.cast(pl.String)
        elif dtype == pl.Categorical:
            # Unordered pl.Categorical has no declared factor order; match jasp.factor_levels()
            # and R's factor() alphabetical default unless explicit `levels=` were supplied.
            inferred_lvls = sorted(
                dict.fromkeys(str(v) for v in series.drop_nulls().cast(pl.String).to_list())
            )
            store_series = series.cast(pl.String)
        elif v3_dt == "dictionary" and dtype == pl.String:
            inferred_lvls = list(dict.fromkeys(str(v) for v in series.drop_nulls().to_list()))
        elif dtype == pl.Null:
            store_series = series.cast(pl.Float64)

        col_levels: list[str] | None = None
        if v3_dt == "dictionary":
            if explicit_lvls is not None:
                col_levels = [str(lv) for lv in explicit_lvls]
            elif inferred_lvls is not None:
                col_levels = inferred_lvls
            else:
                col_levels = list(dict.fromkeys(str(v) for v in series.drop_nulls().cast(pl.String).to_list()))

        dec_scale: int | None = None
        if isinstance(dtype, pl.Decimal) and dtype.scale is not None:
            dec_scale = int(dtype.scale)
        dt_tz: str | None = None
        if isinstance(dtype, pl.Datetime) and dtype.time_zone:
            dt_tz = str(dtype.time_zone)

        fmt_dict = _normalize_column_format(
            fmt_override,
            legacy_meta,
            decimal_scale=dec_scale,
            timezone=dt_tz,
        )

        # Physical column identity & view cast metadata.
        view_col_meta: dict[str, str] | None = None
        if encode_d11:
            tok = _d11_encode_name(disp_name)
            display_to_token[disp_name] = tok
            if kind == "view":
                cast_str = (
                    str(view_casts[orig_name])
                    if (view_casts is not None and orig_name in view_casts)
                    else measure
                )
                phys_name = f"{tok}_{cast_str}" if cast_str in _VALID_VIEW_CASTS else tok
                view_col_meta = {"source_token": tok, "cast": cast_str}
            else:
                phys_name = tok
        else:
            phys_name = eff_name
            display_to_token[disp_name] = phys_name
            if kind == "view":
                cast_str = (
                    str(view_casts[orig_name])
                    if (view_casts is not None and orig_name in view_casts)
                    else "native"
                )
                view_col_meta = {"source_token": eff_name, "cast": cast_str}

        col_labels: dict[str, str] | None = None
        if kind == "dataset" and labels is not None and orig_name in labels and labels[orig_name]:
            col_labels = {str(k): str(v) for k, v in labels[orig_name].items()}

        col_empty: list[str] | None = None
        if kind == "dataset" and empty_values is not None and orig_name in empty_values and empty_values[orig_name]:
            col_empty = [str(v) for v in empty_values[orig_name]]

        col_desc = (
            _normalize_nonempty_str(descriptions[orig_name])
            if (descriptions is not None and orig_name in descriptions)
            else None
        )

        inline_lvls, levels_blob_rel = (
            store_column_levels(base_dir, col_levels) if v3_dt == "dictionary" else (None, None)
        )

        col_hash = _hash_polars_column_v3(
            name=phys_name,
            v3_data_type=v3_dt,
            measure=measure,
            fmt=fmt_dict,
            levels=col_levels,
            labels=col_labels,
            description=col_desc,
            empty_values=col_empty,
            series=store_series,
        )

        blob_col = f"c{idx}"
        blob_series.append(store_series.alias(blob_col))

        entry: dict[str, Any] = {
            "name": phys_name,
            "display_name": disp_name,
            "measure": measure,
            "data_type": v3_dt,
            "nullable": True,
            "col_hash": col_hash,
            "blob": "",  # filled once blob hash is known
            "blob_col": blob_col,
        }
        if fmt_dict:
            entry["format"] = fmt_dict
        if inline_lvls is not None:
            entry["levels"] = inline_lvls
        elif levels_blob_rel is not None:
            entry["levels_blob"] = levels_blob_rel
        if col_labels is not None:
            entry["labels"] = col_labels
        if col_desc is not None:
            entry["description"] = col_desc
        if col_empty is not None:
            entry["empty_values"] = col_empty
        if view_col_meta is not None:
            entry["view"] = view_col_meta
        col_records.append(entry)

    if blob_series:
        blob_df = pl.DataFrame(blob_series)
        buf = io.BytesIO()
        blob_df.write_ipc(buf, compression="lz4")
        raw_blob = buf.getvalue()
        blob_hash = blake3.blake3(raw_blob).hexdigest()[:16]
        rel_blob = f"cols/g_{blob_hash}.arrow"
        abs_blob = base_dir / rel_blob
        if not abs_blob.is_file():
            _atomic_write_bytes(abs_blob, raw_blob)
        for entry in col_records:
            entry["blob"] = rel_blob

    manifest: dict[str, Any] = {
        "format_version": TABLE_FORMAT_VERSION,
        "kind": kind,
        "dataset_id": dataset_id,
        "dataset_uid": eff_uid,
        "revision": int(revision),
        "rows": int(df.height),
        "row_rev": int(row_rev),
        "columns": col_records,
    }

    if kind == "view":
        eff_row_ids = [int(i) for i in row_ids] if row_ids is not None else list(range(df.height))
        if len(eff_row_ids) != df.height:
            raise ValueError(
                f"write_table_manifest_v3: len(row_ids) ({len(eff_row_ids)}) != df.height ({df.height})"
            )
        row_df = pl.DataFrame({"__base_row": pl.Series(eff_row_ids, dtype=pl.Int32)})
        rbuf = io.BytesIO()
        row_df.write_ipc(rbuf, compression="lz4")
        raw_row_blob = rbuf.getvalue()
        eff_rmh = (
            row_mask_hash
            if row_mask_hash
            else blake3.blake3(b"jasp-rowmask-v3\x00" + raw_row_blob).hexdigest()
        )
        rel_row_blob = f"rows/r_{eff_rmh[:16]}.arrow"
        abs_row_blob = base_dir / rel_row_blob
        if not abs_row_blob.is_file():
            _atomic_write_bytes(abs_row_blob, raw_row_blob)
        eff_base_rows = int(base_rows) if base_rows is not None else max(df.height, (max(eff_row_ids) + 1) if eff_row_ids else 0)
        eff_base_row_rev = int(base_row_rev) if base_row_rev is not None else int(row_rev)
        manifest["view"] = {
            "view_id": view_id or f"v_{eff_rmh[:12]}",
            "row_mask_hash": eff_rmh,
            "base_row": {
                "blob": rel_row_blob,
                "blob_col": "__base_row",
                "base_rows": eff_base_rows,
                "base_row_rev": eff_base_row_rev,
            },
            "spec": {},
        }
    else:
        manifest["storage"] = {
            "next_rev": int(revision) + 1,
            "filters": [],
        }

    manifest_bytes = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
    _atomic_write_bytes(p, manifest_bytes)
    return p, display_to_token


# ── Unified `jasp-table-v3` Fingerprints & Dataset Handles ───────────────────


class DatasetFingerprints(BaseModel):
    """Unified `jasp-table-v3` metadata, column aliases, and per-column BLAKE3 fingerprints."""

    dataset_id: str
    row_structure_hash: str
    filter_hash: str = ""
    table_kind: Literal["dataset", "view"] = "dataset"
    manifest_dir: str = "."
    col_hashes: dict[str, str] = Field(default_factory=dict)
    column_aliases: dict[str, str] = Field(default_factory=dict)
    cast_aliases: dict[str, dict[str, str]] = Field(default_factory=dict)
    token_to_display: dict[str, str] = Field(default_factory=dict)
    base_row_column: str | None = None
    column_paths: dict[str, str] = Field(default_factory=dict)
    column_blob_cols: dict[str, str] = Field(default_factory=dict)
    column_data_types: dict[str, str] = Field(default_factory=dict)
    ordered_fields: tuple[str, ...] = Field(default_factory=tuple)
    base_row_path: str | None = None
    num_rows: int = 0
    base_rows: int = 0
    base_row_rev: int | None = None
    column_metas: dict[str, ColumnMeta] = Field(default_factory=dict)

    _token_regex: re.Pattern[str] | None = PrivateAttr(default=None)
    _token_regex_ready: bool = PrivateAttr(default=False)
    _column_entries: dict[str, dict[str, Any]] = PrivateAttr(default_factory=dict)
    _resolved_levels_cache: dict[str, list[str] | None] = PrivateAttr(default_factory=dict)

    @classmethod
    def from_manifest(
        cls,
        path: str | Path,
        *,
        dataset_id: str | None = None,
        filter_hash: str = "",
    ) -> "DatasetFingerprints":
        """Parse and validate a unified `jasp-table-v3` JSON manifest (`dataset` or `view`) in O(1)
        without opening any `.arrow` or `levels_blob` files."""
        p = Path(path)
        try:
            manifest = json.loads(p.read_bytes().decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Failed to parse jasp-table-v3 JSON manifest '{p}': {exc}") from exc

        if not isinstance(manifest, dict):
            raise ValueError(f"Table manifest '{p}' must contain a JSON object")

        fmt = manifest.get("format_version")
        if fmt != TABLE_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported manifest format_version {fmt!r} in '{p}' "
                f"(expected {TABLE_FORMAT_VERSION!r})"
            )

        kind = manifest.get("kind")
        if kind not in _VALID_TABLE_KINDS:
            raise ValueError(f"Table manifest '{p}' has invalid kind {kind!r} (expected 'dataset' or 'view')")

        is_view = kind == "view"
        if not is_view and manifest.get("view") is not None:
            raise ValueError(f"Table manifest '{p}': kind='dataset' must not carry a 'view' block")
        if is_view and manifest.get("storage") is not None:
            raise ValueError(f"Table manifest '{p}': kind='view' must not carry a 'storage' block")

        raw_cols = manifest.get("columns")
        if not isinstance(raw_cols, list):
            raise ValueError(f"Table manifest '{p}' missing 'columns' array")

        manifest_dir = p.parent
        eff_dataset_id = (
            dataset_id
            if (dataset_id is not None and dataset_id != "")
            else str(manifest.get("dataset_id") or "ds-1")
        )
        dataset_uid = str(manifest.get("dataset_uid") or "")
        raw_rows = manifest.get("rows", 0)
        num_rows = int(raw_rows) if isinstance(raw_rows, (int, float)) else 0
        raw_row_rev = manifest.get("row_rev", 0)
        row_rev = int(raw_row_rev) if isinstance(raw_row_rev, (int, float)) else 0

        alias: dict[str, str] = {}
        token_aliases: dict[str, str] = {}
        display_aliases: dict[str, str] = {}
        cast_aliases: dict[str, dict[str, str]] = {}
        token_to_display: dict[str, str] = {}
        column_paths: dict[str, str] = {}
        column_blob_cols: dict[str, str] = {}
        column_data_types: dict[str, str] = {}
        ordered_fields: list[str] = []
        phys_hashes: dict[str, str] = {}
        column_metas: dict[str, ColumnMeta] = {}
        column_entries: dict[str, dict[str, Any]] = {}

        for entry in raw_cols:
            if not isinstance(entry, dict):
                raise ValueError(f"Table manifest '{p}': every column entry must be a JSON object")

            phys = entry.get("name")
            if not isinstance(phys, str) or not phys:
                raise ValueError(f"Table manifest '{p}': column missing non-empty 'name'")

            # Invariants T2 & T4: kind-specific field guards.
            if is_view:
                if entry.get("storage") is not None:
                    raise ValueError(
                        f"Table manifest '{p}': kind='view' column '{phys}' must not carry 'storage'"
                    )
                if entry.get("labels") is not None:
                    raise ValueError(
                        f"Table manifest '{p}': kind='view' column '{phys}' must not carry 'labels'"
                    )
                if entry.get("empty_values") is not None:
                    raise ValueError(
                        f"Table manifest '{p}': kind='view' column '{phys}' must not carry 'empty_values'"
                    )
            else:
                if entry.get("view") is not None:
                    raise ValueError(
                        f"Table manifest '{p}': kind='dataset' column '{phys}' must not carry 'view'"
                    )

            # Invariant T5: mutual exclusion of `levels` and `levels_blob`, plus eager path validation.
            if entry.get("levels") is not None and entry.get("levels_blob") is not None:
                raise ValueError(
                    f"Table manifest '{p}': column '{phys}' sets both 'levels' and 'levels_blob'"
                )
            if entry.get("levels_blob") is not None:
                _resolve_manifest_blob_path(
                    entry["levels_blob"],
                    manifest_dir,
                    allow_absolute=is_view,
                    expected_ext=".json",
                    label=f"column '{phys}' levels_blob",
                )

            blob_col = entry.get("blob_col")
            if not isinstance(blob_col, str) or not blob_col:
                raise ValueError(f"Table manifest '{p}': column '{phys}' missing non-empty 'blob_col'")

            resolved_blob = _resolve_manifest_blob_path(
                entry.get("blob"),
                manifest_dir,
                allow_absolute=is_view,
                expected_ext=".arrow",
                label=f"column '{phys}' blob",
            )

            col_hash = entry.get("col_hash")
            if not isinstance(col_hash, str) or not col_hash:
                raise ValueError(f"Table manifest '{p}': column '{phys}' missing non-empty 'col_hash'")

            meta = _column_meta_from_v3_entry(entry)
            v3_dt = str(entry["data_type"]).strip().lower()

            column_paths[phys] = str(resolved_blob)
            column_blob_cols[phys] = blob_col
            column_data_types[phys] = v3_dt
            ordered_fields.append(phys)
            alias[phys] = phys
            phys_hashes[phys] = col_hash
            column_metas[phys] = meta
            column_entries[phys] = entry

            disp = meta.display_name
            if disp:
                display_aliases.setdefault(disp, phys)
                if phys != disp:
                    token_to_display[phys] = disp

            view_meta = entry.get("view")
            if isinstance(view_meta, dict):
                src_tok = view_meta.get("source_token")
                raw_cast = view_meta.get("cast")
                base_tok = src_tok if isinstance(src_tok, str) and src_tok else None
                eff_cast: str | None = None
                if isinstance(raw_cast, str):
                    rc = raw_cast.strip().lower()
                    if rc in _VALID_VIEW_CASTS:
                        eff_cast = rc
                    elif rc == "native" and meta.measure in _VALID_VIEW_CASTS:
                        eff_cast = meta.measure

                if base_tok is not None:
                    token_aliases.setdefault(base_tok, phys)
                    if disp and base_tok != disp:
                        token_to_display.setdefault(base_tok, disp)
                    if disp:
                        token_to_display[phys] = disp
                    if eff_cast is not None:
                        cast_aliases.setdefault(base_tok, {})[eff_cast] = phys
                        if disp:
                            cast_aliases.setdefault(disp, {}).setdefault(eff_cast, phys)

        # Resolution priority matches `data_runner/src/projection.rs`:
        # physical column name > source token > display name.
        for tok, phys in token_aliases.items():
            alias.setdefault(tok, phys)
        for disp, phys in display_aliases.items():
            alias.setdefault(disp, phys)

        # Row structure & view base_row metadata.
        base_row_col: str | None = None
        base_row_path: str | None = None
        base_rows = num_rows
        base_row_rev: int | None = row_rev
        row_h: str

        view_block = manifest.get("view")
        if is_view and isinstance(view_block, dict):
            rmh = view_block.get("row_mask_hash")
            if isinstance(rmh, str) and rmh:
                row_h = rmh
            else:
                rh = blake3.blake3(b"jasp-baserow-v3\x00")
                rh.update(dataset_uid.encode("utf-8"))
                rh.update(b"\x00")
                rh.update(str(row_rev).encode("utf-8"))
                row_h = rh.hexdigest()

            br = view_block.get("base_row")
            if isinstance(br, dict):
                br_col = br.get("blob_col")
                if not isinstance(br_col, str) or not br_col:
                    raise ValueError(f"Table manifest '{p}': view.base_row missing 'blob_col'")
                br_resolved = _resolve_manifest_blob_path(
                    br.get("blob"),
                    manifest_dir,
                    allow_absolute=True,
                    expected_ext=".arrow",
                    label="view.base_row.blob",
                )
                base_row_col = br_col
                base_row_path = str(br_resolved)
                if isinstance(br.get("base_rows"), (int, float)):
                    base_rows = int(br["base_rows"])
                if isinstance(br.get("base_row_rev"), (int, float)):
                    base_row_rev = int(br["base_row_rev"])
        else:
            rh = blake3.blake3(b"jasp-baserow-v3\x00")
            rh.update(dataset_uid.encode("utf-8"))
            rh.update(b"\x00")
            rh.update(str(row_rev).encode("utf-8"))
            row_h = rh.hexdigest()

        col_hashes: dict[str, str] = dict(phys_hashes)
        for logical, phys in alias.items():
            if phys in phys_hashes:
                col_hashes[logical] = phys_hashes[phys]

        fp = cls(
            dataset_id=eff_dataset_id,
            row_structure_hash=row_h,
            filter_hash=filter_hash,
            table_kind=kind,
            manifest_dir=str(manifest_dir),
            col_hashes=col_hashes,
            column_aliases=alias,
            cast_aliases=cast_aliases,
            token_to_display=token_to_display,
            base_row_column=base_row_col,
            column_paths=column_paths,
            column_blob_cols=column_blob_cols,
            column_data_types=column_data_types,
            ordered_fields=tuple(ordered_fields),
            base_row_path=base_row_path,
            num_rows=num_rows,
            base_rows=base_rows,
            base_row_rev=base_row_rev,
            column_metas=column_metas,
        )
        fp._column_entries = column_entries
        return fp

    def resolve_physical(self, column: str) -> str:
        return self.column_aliases.get(column, column)

    def resolve_levels(self, column: str) -> list[str] | None:
        """Lazily resolve and cache ordered factor levels for `column` (O(1) FDs)."""
        phys = self.resolve_physical(column)
        if phys in self._resolved_levels_cache:
            return self._resolved_levels_cache[phys]
        entry = self._column_entries.get(phys)
        if entry is None:
            return None
        lvls = resolve_column_levels(
            entry,
            Path(self.manifest_dir),
            allow_absolute=(self.table_kind == "view"),
        )
        self._resolved_levels_cache[phys] = lvls
        return lvls

    def column_meta(self, column: str) -> ColumnMeta:
        """Return three-axis `ColumnMeta` for `column` in O(1) (accepting storage token or display name)."""
        phys = self.resolve_physical(column)
        meta = self.column_metas.get(phys)
        if meta is not None:
            return meta
        raise KeyError(f"Column '{column}' not found in dataset '{self.dataset_id}'")

    def resolve_cast(self, column: str, cast: str) -> str:
        """Return the pre-cast view field for `(column, cast)` when bare `column` would resolve elsewhere.

        When the view has only one cast for `column` (or `column` already resolves to `cast`),
        returns `column` unchanged so bare cross-option references (e.g. `modelTerms`) stay aligned.
        """
        if not column or cast not in _VALID_VIEW_CASTS:
            return column
        casts = self.cast_aliases.get(column)
        if not casts:
            return column
        target = casts.get(cast)
        if not target or self.resolve_physical(column) == target:
            return column
        return target

    def _get_token_regex(self) -> re.Pattern[str] | None:
        if not self._token_regex_ready:
            self._token_regex = _compile_token_regex(self.token_to_display)
            self._token_regex_ready = True
        return self._token_regex

    def display_name(self, column: str) -> str:
        """Schema-gated exact lookup from a JASP storage token to its display name."""
        return self.token_to_display.get(column, column)

    def decode_text(self, text: str) -> str:
        """Schema-gated single-pass lax decode replacing known D11 tokens in `text`."""
        tmap = self.token_to_display
        if not text or not tmap or _TOKEN_PREFIX not in text:
            return text
        exact = tmap.get(text)
        if exact is not None:
            return exact
        pattern = self._get_token_regex()
        if pattern is None:
            return text
        return pattern.sub(lambda m: tmap[m.group(0)], text)

    def decode_result_tree(
        self,
        obj: Any,
        *,
        skip_keys: frozenset[str] = _RESULT_STRUCTURAL_KEYS,
        in_place: bool = False,
    ) -> Any:
        """Recursively decode known D11 column tokens in an outgoing result JSON tree.

        Preserves structural keys (`id`, `key`, `col`, `field`, `asset`, `dataRef`, etc.) and
        all dictionary keys so node IDs, column keys, and Vega-Lite field paths remain safe.
        """
        tmap = self.token_to_display
        if not tmap:
            return obj

        prefix = _TOKEN_PREFIX
        exact_get = tmap.get
        decode = self.decode_text

        if in_place:
            def _walk_inplace(val: Any) -> Any:
                t = type(val)
                if t is str:
                    if prefix not in val:
                        return val
                    exact = exact_get(val)
                    return exact if exact is not None else decode(val)
                if t is dict:
                    for k, v in val.items():
                        if k in skip_keys:
                            continue
                        tv = type(v)
                        if tv is int or tv is float or tv is bool or v is None:
                            continue
                        nv = _walk_inplace(v)
                        if nv is not v:
                            val[k] = nv
                    return val
                if t is list:
                    for i, item in enumerate(val):
                        ti = type(item)
                        if ti is int or ti is float or ti is bool or item is None:
                            continue
                        ni = _walk_inplace(item)
                        if ni is not item:
                            val[i] = ni
                    return val
                if isinstance(val, str):
                    return decode(val)
                return val

            return _walk_inplace(obj)

        def _walk(val: Any) -> Any:
            t = type(val)
            if t is str:
                if prefix not in val:
                    return val
                exact = exact_get(val)
                return exact if exact is not None else decode(val)
            if t is dict:
                return {
                    k: (v if k in skip_keys else _walk(v))
                    for k, v in val.items()
                }
            if t is list:
                return [_walk(item) for item in val]
            if t is int or t is float or t is bool or val is None:
                return val
            if isinstance(val, str):
                return decode(val)
            if isinstance(val, list):
                return [_walk(item) for item in val]
            if isinstance(val, dict):
                return {
                    k: (v if k in skip_keys else _walk(v))
                    for k, v in val.items()
                }
            return val

        return _walk(obj)

    def fingerprint_for_columns(self, columns: Sequence[str] | None = None) -> str:
        """Compute a sound BLAKE3 fingerprint for either a column subset or all columns."""
        h = blake3.blake3()
        h.update(b"jasp-data-v1\x00")
        h.update(self.dataset_id.encode("utf-8"))
        h.update(b"\x00")
        h.update(self.row_structure_hash.encode("utf-8"))
        h.update(b"\x00")
        h.update(self.filter_hash.encode("utf-8"))
        h.update(b"\x00")

        if columns is None:
            keys = sorted(self.col_hashes.keys())
        else:
            keys = sorted(set(columns))
            missing = [c for c in keys if c not in self.col_hashes]
            if missing:
                raise KeyError(f"Column(s) not present in dataset '{self.dataset_id}': {missing}")

        for col in keys:
            h.update(col.encode("utf-8"))
            h.update(b"=")
            h.update(self.col_hashes[col].encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()


class DatasetView:
    """Enforced column-projected lazy handle over a `jasp-table-v3` dataset or view manifest.

    A @jasp.step receiving a DatasetView can ONLY read the projected columns, making its
    per-column cache key provably sound.
    """

    def __init__(
        self,
        path: str | Path,
        fingerprints: DatasetFingerprints,
        columns: Sequence[str],
    ) -> None:
        self._path = Path(path)
        self._fingerprints = fingerprints
        seen: set[str] = set()
        ordered: list[str] = []
        for c in columns:
            if c not in fingerprints.col_hashes:
                raise KeyError(f"Column '{c}' not found in dataset '{fingerprints.dataset_id}'")
            if c not in seen:
                seen.add(c)
                ordered.append(c)
        self._columns: tuple[str, ...] = tuple(ordered)
        self._fingerprint: str = fingerprints.fingerprint_for_columns(self._columns)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def dataset_id(self) -> str:
        return self._fingerprints.dataset_id

    @property
    def columns(self) -> tuple[str, ...]:
        return self._columns

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def num_rows(self) -> int:
        return self._fingerprints.num_rows

    @property
    def num_cols(self) -> int:
        return len(self._columns)

    @property
    def base_rows(self) -> int:
        return self._fingerprints.base_rows

    @property
    def base_row_rev(self) -> int | None:
        return self._fingerprints.base_row_rev

    @property
    def base_row_path(self) -> str | None:
        return self._fingerprints.base_row_path

    def display_name(self, column: str) -> str:
        """Map a column storage token to its human-readable display name."""
        return self._fingerprints.display_name(column)

    def resolve_cast(self, column: str, cast: str) -> str:
        """Resolve `(column, cast)` to its materialized view cast field when disambiguation is needed."""
        return self._fingerprints.resolve_cast(column, cast)

    def decode_text(self, text: str) -> str:
        """Decode any known D11 column tokens embedded in `text`."""
        return self._fingerprints.decode_text(text)

    def column_meta(self, column: str) -> ColumnMeta:
        """Return three-axis `ColumnMeta` for a projected column (accepting token or display name)."""
        phys = self._fingerprints.resolve_physical(column)
        allowed_phys = {self._fingerprints.resolve_physical(c) for c in self._columns}
        if column not in self._columns and phys not in allowed_phys:
            raise PermissionError(
                f"Cannot inspect column_meta('{column}') outside projected DatasetView {list(self._columns)}"
            )
        return self._fingerprints.column_meta(column)

    def select(self, columns: Iterable[str]) -> "DatasetView":
        """Narrow this view further; attempting to access columns outside this view raises PermissionError."""
        req = list(columns)
        disallowed = [c for c in req if c not in self._columns]
        if disallowed:
            raise PermissionError(
                f"Cannot select column(s) {disallowed} outside projected DatasetView {list(self._columns)}"
            )
        return DatasetView(self._path, self._fingerprints, req)

    def _physical_and_rename(self) -> tuple[list[str], dict[str, str]]:
        phys_cols: list[str] = []
        rename_map: dict[str, str] = {}
        seen_phys: set[str] = set()
        for logical in self._columns:
            phys = self._fingerprints.resolve_physical(logical)
            if phys not in seen_phys:
                seen_phys.add(phys)
                phys_cols.append(phys)
            if phys != logical:
                rename_map[phys] = logical
        return phys_cols, rename_map

    def scan_polars(self, *, include_row_id: bool = False) -> pl.LazyFrame:
        """Return a lazy Polars scan restricted strictly to the projected columns.

        When `include_row_id=True`, includes a `__row_id` (`Int32`) column containing each row's
        0-based index in the base dataset (surviving active filters and subsequent `drop_nulls()`).
        """
        phys_cols, rename_map = self._physical_and_rename()
        specs: list[tuple[str, str, str, list[str] | None]] = []
        for phys in phys_cols:
            enum_lvls = (
                self._fingerprints.resolve_levels(phys)
                if self._fingerprints.column_data_types.get(phys) == "dictionary"
                else None
            )
            specs.append(
                (
                    self._fingerprints.column_paths[phys],
                    self._fingerprints.column_blob_cols[phys],
                    rename_map.get(phys, phys),
                    enum_lvls,
                )
            )

        if include_row_id and self._fingerprints.base_row_column and self._fingerprints.base_row_path:
            specs = [
                (
                    self._fingerprints.base_row_path,
                    self._fingerprints.base_row_column,
                    "__row_id",
                    None,
                ),
                *specs,
            ]
            return _scan_blobs_polars(specs).with_columns(pl.col("__row_id").cast(pl.Int32))

        if not specs:
            if include_row_id:
                return pl.DataFrame(
                    {"__row_id": pl.Series(list(range(self.num_rows)), dtype=pl.Int32)}
                ).lazy()
            return pl.DataFrame().lazy()

        lf = _scan_blobs_polars(specs)
        if include_row_id:
            lf = lf.with_row_index("__row_id").with_columns(pl.col("__row_id").cast(pl.Int32))
        return lf

    def to_polars(self, *, include_row_id: bool = False) -> pl.DataFrame:
        """Read only the projected columns from pure Arrow IPC blobs, renamed to requested logical names."""
        return self.scan_polars(include_row_id=include_row_id).collect()

    def base_row_ids(self) -> list[int] | None:
        """Return original 0-based dataset row indices if the view carries `__base_row`."""
        brc = self._fingerprints.base_row_column
        brp = self._fingerprints.base_row_path
        if not brc or not brp:
            return None
        return pl.read_ipc(brp, columns=[brc]).get_column(brc).to_list()


class Dataset:
    """Full dataset handle backed by a unified `jasp-table-v3` dataset or view JSON manifest."""

    def __init__(
        self,
        path: str | Path,
        fingerprints: DatasetFingerprints | None = None,
        *,
        dataset_id: str | None = None,
        filter_hash: str = "",
    ) -> None:
        self._path = Path(path)
        self._fingerprints = (
            fingerprints
            if fingerprints is not None
            else DatasetFingerprints.from_manifest(
                self._path, dataset_id=dataset_id, filter_hash=filter_hash
            )
        )
        self._fingerprint = self._fingerprints.fingerprint_for_columns(None)

    @classmethod
    def from_polars(
        cls,
        df: pl.DataFrame,
        path: str | Path,
        *,
        dataset_id: str = "ds-1",
        filter_hash: str = "",
        column_types: Mapping[str, str] | None = None,
        column_data_types: Mapping[str, str] | None = None,
        column_formats: Mapping[str, Mapping[str, Any]] | None = None,
        column_metadata: Mapping[str, Mapping[str, str]] | None = None,
        levels: Mapping[str, Sequence[str]] | None = None,
        labels: Mapping[str, Mapping[Any, str]] | None = None,
        descriptions: Mapping[str, str] | None = None,
        empty_values: Mapping[str, Sequence[str]] | None = None,
    ) -> "Dataset":
        """Write a Polars DataFrame as a real `jasp-table-v3` JSON manifest + pure Polars `.arrow`
        blob (and `meta/levels_<24hex>.json` for any categorical column with `> 256` levels)."""
        manifest_path, _ = write_table_manifest_v3(
            df,
            path,
            dataset_id=dataset_id,
            kind="dataset",
            column_types=column_types,
            column_data_types=column_data_types,
            column_formats=column_formats,
            column_metadata=column_metadata,
            levels=levels,
            labels=labels,
            descriptions=descriptions,
            empty_values=empty_values,
        )
        return cls(manifest_path, dataset_id=dataset_id, filter_hash=filter_hash)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def dataset_id(self) -> str:
        return self._fingerprints.dataset_id

    @property
    def fingerprints(self) -> DatasetFingerprints:
        return self._fingerprints

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(self._fingerprints.col_hashes.keys())

    @property
    def display_columns(self) -> tuple[str, ...]:
        """Ordered human-readable display column names (decoding D11 storage tokens if present)."""
        ordered = self._fingerprints.ordered_fields or tuple(self._fingerprints.col_hashes.keys())
        return tuple(self.display_name(c) for c in ordered)

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def num_rows(self) -> int:
        return self._fingerprints.num_rows

    @property
    def num_cols(self) -> int:
        return len(self._fingerprints.ordered_fields)

    @property
    def base_rows(self) -> int:
        return self._fingerprints.base_rows

    @property
    def base_row_rev(self) -> int | None:
        return self._fingerprints.base_row_rev

    @property
    def base_row_path(self) -> str | None:
        return self._fingerprints.base_row_path

    def display_name(self, column: str) -> str:
        """Map a column storage token to its human-readable display name."""
        return self._fingerprints.display_name(column)

    def resolve_cast(self, column: str, cast: str) -> str:
        """Resolve `(column, cast)` to its materialized view cast field when disambiguation is needed."""
        return self._fingerprints.resolve_cast(column, cast)

    def decode_text(self, text: str) -> str:
        """Decode any known D11 column tokens embedded in `text`."""
        return self._fingerprints.decode_text(text)

    def decode_result_tree(self, obj: Any, *, in_place: bool = False) -> Any:
        """Recursively decode known D11 column tokens in an outgoing result JSON tree."""
        return self._fingerprints.decode_result_tree(obj, in_place=in_place)

    def column_meta(self, column: str) -> ColumnMeta:
        """Return three-axis `ColumnMeta` for `column` (accepting storage token or display name)."""
        return self._fingerprints.column_meta(column)

    def select(self, columns: Iterable[str]) -> DatasetView:
        """Create an enforced DatasetView restricted to `columns` (enables column-granular caching)."""
        return DatasetView(self._path, self._fingerprints, list(columns))

    def scan_polars(self, *, include_row_id: bool = False) -> pl.LazyFrame:
        specs: list[tuple[str, str, str, list[str] | None]] = []
        for phys in self._fingerprints.ordered_fields:
            enum_lvls = (
                self._fingerprints.resolve_levels(phys)
                if self._fingerprints.column_data_types.get(phys) == "dictionary"
                else None
            )
            specs.append(
                (
                    self._fingerprints.column_paths[phys],
                    self._fingerprints.column_blob_cols[phys],
                    phys,
                    enum_lvls,
                )
            )

        if include_row_id and self._fingerprints.base_row_column and self._fingerprints.base_row_path:
            specs = [
                (
                    self._fingerprints.base_row_path,
                    self._fingerprints.base_row_column,
                    "__row_id",
                    None,
                ),
                *specs,
            ]
            return _scan_blobs_polars(specs).with_columns(pl.col("__row_id").cast(pl.Int32))

        if not specs:
            if include_row_id:
                return pl.DataFrame(
                    {"__row_id": pl.Series(list(range(self.num_rows)), dtype=pl.Int32)}
                ).lazy()
            return pl.DataFrame().lazy()

        lf = _scan_blobs_polars(specs)
        if include_row_id:
            lf = lf.with_row_index("__row_id").with_columns(pl.col("__row_id").cast(pl.Int32))
        return lf

    def to_polars(self, *, include_row_id: bool = False, display_names: bool = False) -> pl.DataFrame:
        df = self.scan_polars(include_row_id=include_row_id).collect()
        if display_names and self._fingerprints.token_to_display:
            rename_map: dict[str, str] = {}
            used: set[str] = set()
            for col in df.columns:
                if col == "__row_id":
                    used.add(col)
                    continue
                disp = self.display_name(col)
                candidate = disp
                suffix = 2
                while candidate in used:
                    candidate = f"{disp}_{suffix}"
                    suffix += 1
                used.add(candidate)
                if candidate != col:
                    rename_map[col] = candidate
            if rename_map:
                df = df.rename(rename_map)
        return df

    def base_row_ids(self) -> list[int] | None:
        """Return original 0-based dataset row indices if the view carries `__base_row`."""
        brc = self._fingerprints.base_row_column
        brp = self._fingerprints.base_row_path
        if not brc or not brp:
            return None
        return pl.read_ipc(brp, columns=[brc]).get_column(brc).to_list()
