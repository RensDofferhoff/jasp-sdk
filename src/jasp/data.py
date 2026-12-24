"""Zero-copy Arrow dataset handles with enforced column projection and BLAKE3 fingerprinting."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import blake3
import polars as pl
import pyarrow as pa
import pyarrow.feather as pa_feather
import pyarrow.ipc as pa_ipc
from pydantic import BaseModel, Field, PrivateAttr

_VIEW_CAST_SUFFIXES = ("_scale", "_nominal", "_ordinal")
_VALID_VIEW_CASTS = frozenset({"scale", "nominal", "ordinal"})
_TOKEN_PREFIX = "jasp_enc_hex_"
_TOKEN_SUFFIX = "_end"
_TOKEN_RE = re.compile(r"^jasp_enc_hex_((?:[0-9a-f]{2})+)_end$")
_TOKEN_ALIAS_RE = re.compile(r"^jasp_enc_hex_((?:[0-9a-f]{2})+)_end(?:_(?:scale|nominal|ordinal))$")
_EMBEDDED_TOKEN_RE = re.compile(
    r"jasp_enc_hex_((?:[0-9a-f]{2})+)_end(?:_(?:scale|nominal|ordinal))?"
)
_SAFE_SLUG_CHARS_RE = re.compile(r"[^A-Za-z0-9_\-]+")
_VIEW_FORMAT_VERSION = "av2"
_DATASET_FORMAT_VERSION = "ds2"
_VALID_MEASURES = frozenset({"scale", "ordinal", "nominal"})
_VALID_SEMANTICS = frozenset({"currency", "percent", "fixed", "scientific", "unit"})
_DS2_ARROW_TYPE_TO_WIRE: dict[str, str] = {
    "float64": "float64",
    "double": "float64",
    "float": "float64",
    "float32": "float64",
    "int64": "int64",
    "int32": "int64",
    "int16": "int64",
    "int8": "int64",
    "uint64": "int64",
    "uint32": "int64",
    "integer": "int64",
    "decimal128": "decimal",
    "decimal256": "decimal",
    "decimal": "decimal",
    "date32": "date",
    "date64": "date",
    "date": "date",
    "timestamp": "datetime",
    "datetime": "datetime",
    "time64": "time",
    "time32": "time",
    "time": "time",
    "duration": "duration",
    "boolean": "boolean",
    "bool": "boolean",
    "dictionary": "categorical",
    "categorical": "categorical",
    "utf8": "text",
    "large_utf8": "text",
    "string": "text",
    "text": "text",
}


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


def _default_measure_for_data_type(data_type: str, *, ordered_dict: bool = False) -> str:
    if data_type == "categorical":
        return "ordinal" if ordered_dict else "nominal"
    if data_type == "time":
        return "ordinal"
    if data_type in ("boolean", "text"):
        return "nominal"
    return "scale"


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


def _classify_pyarrow_type(t: pa.DataType) -> tuple[str, int | None, str | None, bool]:
    """Return `(data_type, decimal_scale, arrow_tz, ordered_dict)` for an Arrow DataType."""
    if pa.types.is_floating(t):
        return ("float64", None, None, False)
    if pa.types.is_integer(t):
        return ("int64", None, None, False)
    if pa.types.is_decimal(t):
        return ("decimal", int(t.scale), None, False)
    if pa.types.is_date(t):
        return ("date", None, None, False)
    if pa.types.is_timestamp(t):
        tz = str(t.tz).strip() if getattr(t, "tz", None) else None
        return ("datetime", None, tz or None, False)
    if pa.types.is_time(t):
        return ("time", None, None, False)
    if pa.types.is_duration(t):
        return ("duration", None, None, False)
    if pa.types.is_boolean(t):
        return ("boolean", None, None, False)
    if pa.types.is_dictionary(t):
        return ("categorical", None, None, bool(getattr(t, "ordered", False)))
    if (
        pa.types.is_string(t)
        or pa.types.is_large_string(t)
        or (hasattr(pa.types, "is_string_view") and pa.types.is_string_view(t))
    ):
        return ("text", None, None, False)
    return ("text", None, None, False)


def _decode_field_metadata(field: pa.Field) -> dict[str, str]:
    if not field.metadata:
        return {}
    return {
        k.decode("utf-8", errors="replace"): v.decode("utf-8", errors="replace")
        for k, v in field.metadata.items()
    }


def _column_meta_from_arrow_field(
    field: pa.Field,
    *,
    name_override: str | None = None,
    display_name_override: str | None = None,
    measure_override: str | None = None,
    entry_overrides: dict[str, Any] | None = None,
) -> ColumnMeta:
    meta = _decode_field_metadata(field)
    ov = entry_overrides or {}
    # `av2` manifests carry authoritative `jasp:*` metadata in `entry["metadata"]`,
    # which is essential for zero-copy hardlinked `ds2` base blobs (`bg_*.arrow`) whose
    # raw Arrow fields omit `jasp:*` field metadata so metadata flips stay manifest-only.
    raw_ov_meta = ov.get("metadata")
    if isinstance(raw_ov_meta, dict):
        for mk, mv in raw_ov_meta.items():
            if isinstance(mk, str) and isinstance(mv, str):
                meta[mk] = mv

    name = name_override or field.name
    display_name = (
        display_name_override
        or _normalize_nonempty_str(meta.get("jasp:display_name"))
        or name
    )

    data_type, decimal_scale, arrow_tz, ordered_dict = _classify_pyarrow_type(field.type)
    if decimal_scale is None:
        decimal_scale = _normalize_int(ov.get("decimal_scale"))

    measure = (
        _normalize_measure(meta.get("jasp:measure"))
        or _normalize_measure(meta.get("jasp:type"))
        or _normalize_measure(measure_override)
        or _default_measure_for_data_type(data_type, ordered_dict=ordered_dict)
    )
    semantic = _normalize_semantic(meta.get("jasp:semantic")) or _normalize_semantic(ov.get("semantic"))

    raw_cc = _normalize_nonempty_str(meta.get("jasp:currency_code")) or _normalize_nonempty_str(
        ov.get("currency_code")
    )
    currency_code = raw_cc.upper() if raw_cc else None

    timezone = (
        _normalize_nonempty_str(meta.get("jasp:timezone"))
        or _normalize_nonempty_str(ov.get("timezone"))
        or arrow_tz
    )
    decimals = _normalize_nonneg_int(meta.get("jasp:decimals"))
    if decimals is None:
        decimals = _normalize_nonneg_int(ov.get("decimals"))

    raw_du = _normalize_nonempty_str(meta.get("jasp:duration_unit")) or _normalize_nonempty_str(
        ov.get("duration_unit")
    )
    duration_unit = raw_du.lower() if raw_du else None

    unit_label = (
        _normalize_nonempty_str(meta.get("jasp:unit"))
        or _normalize_nonempty_str(meta.get("jasp:unit_label"))
        or _normalize_nonempty_str(ov.get("unit_label"))
        or _normalize_nonempty_str(ov.get("unit"))
    )
    date_format = _normalize_nonempty_str(meta.get("jasp:date_format")) or _normalize_nonempty_str(
        ov.get("date_format")
    )

    return ColumnMeta(
        name=name,
        display_name=display_name,
        measure=measure,
        data_type=data_type,
        semantic=semantic,
        currency_code=currency_code,
        timezone=timezone,
        decimals=decimals,
        decimal_scale=decimal_scale,
        duration_unit=duration_unit,
        unit_label=unit_label,
        date_format=date_format,
    )


def _column_meta_from_ds2_entry(entry: dict[str, Any]) -> ColumnMeta:
    extra = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
    phys = str(entry["name"])
    disp = (
        _normalize_nonempty_str(entry.get("display_name"))
        or _normalize_nonempty_str(extra.get("jasp:display_name"))
        or phys
    )

    raw_atype = str(entry.get("arrow_type") or entry.get("data_type") or "").strip().lower()
    data_type = _DS2_ARROW_TYPE_TO_WIRE.get(raw_atype, "float64")
    ordered_dict = bool(entry.get("blob_dict_ordered", False))

    measure = (
        _normalize_measure(entry.get("level"))
        or _normalize_measure(entry.get("measure"))
        or _normalize_measure(entry.get("type"))
        or _normalize_measure(extra.get("jasp:measure"))
        or _normalize_measure(extra.get("jasp:type"))
        or _default_measure_for_data_type(data_type, ordered_dict=ordered_dict)
    )
    semantic = _normalize_semantic(entry.get("semantic")) or _normalize_semantic(
        extra.get("jasp:semantic")
    )
    raw_cc = _normalize_nonempty_str(entry.get("currency_code")) or _normalize_nonempty_str(
        extra.get("jasp:currency_code")
    )
    currency_code = raw_cc.upper() if raw_cc else None

    timezone = _normalize_nonempty_str(entry.get("timezone")) or _normalize_nonempty_str(
        extra.get("jasp:timezone")
    )
    decimals = _normalize_nonneg_int(entry.get("decimals"))
    if decimals is None:
        decimals = _normalize_nonneg_int(extra.get("jasp:decimals"))
    decimal_scale = _normalize_int(entry.get("decimal_scale"))

    raw_du = _normalize_nonempty_str(entry.get("duration_unit")) or _normalize_nonempty_str(
        extra.get("jasp:duration_unit")
    )
    duration_unit = raw_du.lower() if raw_du else None

    unit_label = (
        _normalize_nonempty_str(entry.get("unit_label"))
        or _normalize_nonempty_str(entry.get("unit"))
        or _normalize_nonempty_str(extra.get("jasp:unit"))
    )
    date_format = _normalize_nonempty_str(entry.get("date_format")) or _normalize_nonempty_str(
        extra.get("jasp:date_format")
    )

    return ColumnMeta(
        name=phys,
        display_name=disp,
        measure=measure,
        data_type=data_type,
        semantic=semantic,
        currency_code=currency_code,
        timezone=timezone,
        decimals=decimals,
        decimal_scale=decimal_scale,
        duration_unit=duration_unit,
        unit_label=unit_label,
        date_format=date_format,
    )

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


def decode_jasp_token(value: str) -> str | None:
    """Stateless D11 hex decoder for `jasp_enc_hex_<hex>_end` or `jasp_enc_hex_<hex>_end_<type>`.

    Prefer schema-gated `Dataset.decode_text` / `jasp.decode` (backed by the view manifest's
    `token_map`) at runtime; this helper is exposed for inspection and diagnostics.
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


def factor_levels(series: pl.Series, *, observed_only: bool = True) -> list[str]:
    """Return canonical JASP factor level order for a Polars `Series`.

    Preserves explicit JASP / Arrow dictionary order when `series` has `pl.Enum` dtype
    (automatically produced by `jasp.Dataset` for Arrow Dictionary factor columns), sorts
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
    """Build a single-pass, schema-gated, boundary-guarded regex over known D11 tokens.

    Mirrors R's `alias_decode_lax`:
    - Only tokens present in `token_to_display` are matched (strict schema gate).
    - Sorted longest-first so `<token>_scale` matches before `<token>`, and longer hex
      tokens match before shorter prefixes.
    - Left boundary `(?<![A-Za-z0-9_])` prevents false matches mid-identifier (`x` + token).
    - Canonical `_end`-terminated tokens (and view-cast aliases) need no right lookahead,
      so concatenated suffixes like `..._end0` or `..._endfemale` decode cleanly.
    - Legacy unterminated tokens still keep `(?![0-9a-f])` as a defensive right boundary.
    - Single-pass replacement guarantees literal columns named `jasp_enc_hex_...` are
      decoded once and never double-decoded.
    """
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


def _extract_arrow_column_mapping(
    schema: pa.Schema,
) -> tuple[dict[str, str], dict[str, str], str | None]:
    """Build logical-name -> physical-field and token -> display-name maps for base/plain Arrow IPC.

    Supports:
    1. Pass-through NEO base dataset caches (fields named `<storage_token>` with
       `jasp:display_name` metadata).
    2. Plain Arrow/Feather tables where physical field names are already the logical column names.

    Resolution priority matches `data_runner/src/projection.rs` (`resolve_column`):
    physical field name > display name bridge.
    """
    alias: dict[str, str] = {}
    display_aliases: dict[str, str] = {}
    token_to_display: dict[str, str] = {}
    base_row_col = "__base_row" if "__base_row" in schema.names else None

    for field in schema:
        phys = field.name
        if phys == base_row_col:
            continue
        alias[phys] = phys
        if field.metadata and b"jasp:display_name" in field.metadata:
            disp = field.metadata[b"jasp:display_name"].decode("utf-8", errors="replace")
            if disp:
                display_aliases.setdefault(disp, phys)
                if phys != disp:
                    token_to_display[phys] = disp

    for disp, phys in display_aliases.items():
        alias.setdefault(disp, phys)

    return alias, token_to_display, base_row_col


def _hash_arrow_array(arr: pa.Array | pa.ChunkedArray, field: pa.Field) -> str:
    """Compute a deterministic BLAKE3 hash over an Arrow column's schema metadata and buffers."""
    h = blake3.blake3()
    h.update(field.name.encode("utf-8"))
    h.update(b"\x00")
    h.update(str(field.type).encode("utf-8"))
    h.update(b"\x00")
    if field.metadata:
        for k in sorted(field.metadata.keys()):
            h.update(k)
            h.update(b"=")
            h.update(field.metadata[k])
            h.update(b"\x00")

    chunks = arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]
    for chunk in chunks:
        h.update(str(len(chunk)).encode("ascii"))
        h.update(b":")
        for buf in chunk.buffers():
            if buf is None:
                h.update(b"\x00")
            else:
                h.update(b"\x01")
                h.update(memoryview(buf))
    return h.hexdigest()


def _resolve_blob_col_index(schema: pa.Schema, blob_col: str, path: str) -> int:
    idx = schema.get_field_index(blob_col)
    if idx >= 0:
        return idx
    raise KeyError(f"Blob '{path}' missing column '{blob_col}' (available: {schema.names})")


def _read_blobs_pyarrow(col_specs: Sequence[tuple[str, str, str]]) -> pa.Table:
    """Read `(path, blob_col, out_name)` columns grouped by distinct blob path (opening each
    blob once even when multiple selected columns share a clumped `.arrow` file)."""
    if not col_specs:
        return pa.table({})

    by_path: dict[str, list[tuple[int, str, str]]] = {}
    for out_idx, (path, blob_col, out_name) in enumerate(col_specs):
        by_path.setdefault(path, []).append((out_idx, blob_col, out_name))

    fields: list[pa.Field | None] = [None] * len(col_specs)
    arrays: list[pa.ChunkedArray | None] = [None] * len(col_specs)

    for path, items in by_path.items():
        with pa.memory_map(path, "r") as source:
            tbl = pa_ipc.open_file(source).read_all()
        schema = tbl.schema
        for out_idx, blob_col, out_name in items:
            idx = _resolve_blob_col_index(schema, blob_col, path)
            field = schema.field(idx)
            if out_name != field.name:
                field = field.with_name(out_name)
            fields[out_idx] = field
            arrays[out_idx] = tbl.column(idx)

    return pa.Table.from_arrays(
        [a for a in arrays if a is not None],
        schema=pa.schema([f for f in fields if f is not None]),
    )


def _arrow_dict_levels(
    path: str | Path,
    col_names: Sequence[str],
    cache: dict[tuple[str, str], list[str] | None] | None = None,
) -> dict[str, list[str]]:
    """Extract ordered string dictionary levels for Arrow `Dictionary(Int*, Utf8*)` columns.

    Polars 2.0 downgrades standard Arrow dictionary columns (written by Rust `jasp-data-runner`
    or PyArrow without Polars's `_PL_ENUM_VALUES2` metadata) to unordered `pl.Categorical`,
    discarding JASP's factor level order. Casting them to `pl.Enum(levels)` preserves exact
    R `factor(levels = ...)` ordering across all Python NG modules.
    """
    path_str = str(path)
    out: dict[str, list[str]] = {}
    missing: list[str] = []
    for name in col_names:
        if cache is not None and (path_str, name) in cache:
            cached = cache[(path_str, name)]
            if cached:
                out[name] = cached
        else:
            missing.append(name)
    if not missing:
        return out

    # Fast Rust-only schema check: only open PyArrow for columns Polars actually loaded as
    # unordered `pl.Categorical` (numeric, string, and `_PL_ENUM_VALUES2` columns cost zero I/O).
    pl_schema = pl.scan_ipc(path_str).collect_schema()
    cat_cols: list[str] = []
    for name in missing:
        if pl_schema.get(name) == pl.Categorical:
            cat_cols.append(name)
        elif cache is not None:
            cache[(path_str, name)] = None
    if not cat_cols:
        return out

    tbl = pa_feather.read_table(path_str, columns=cat_cols, memory_map=True)
    for cname in cat_cols:
        field = tbl.schema.field(cname)
        # Respect Polars's own explicit unordered `pl.Categorical` marker (`_PL_CATEGORICAL2`);
        # promote standard Arrow Dictionary columns (from Rust jasp-data-runner / PyArrow / R)
        # to `pl.Enum(levels)` so JASP factor level order is never lost.
        if field.metadata and b"_PL_CATEGORICAL2" in field.metadata:
            if cache is not None:
                cache[(path_str, cname)] = None
            continue
        col = tbl.column(cname)
        ordered: dict[str, None] = {}
        for chunk in col.chunks:
            if isinstance(chunk, pa.DictionaryArray):
                for val in chunk.dictionary.to_pylist():
                    if val is not None:
                        ordered.setdefault(str(val), None)
        levels = list(ordered.keys())
        if cache is not None:
            cache[(path_str, cname)] = levels if levels else None
        if levels:
            out[cname] = levels
    return out


def _scan_blobs_polars(
    col_specs: Sequence[tuple[str, str, str]],
    dict_levels_cache: dict[tuple[str, str], list[str] | None] | None = None,
) -> pl.LazyFrame:
    """Build a lazy Polars scan over `(path, blob_col, out_name)` columns grouped by distinct
    blob path, preserving requested column order and Arrow dictionary factor level order."""
    if not col_specs:
        return pl.DataFrame().lazy()

    by_path: dict[str, list[tuple[int, str, str]]] = {}
    for out_idx, (path, blob_col, out_name) in enumerate(col_specs):
        by_path.setdefault(path, []).append((out_idx, blob_col, out_name))

    scans: list[pl.LazyFrame] = []
    emitted_order: list[int] = []
    for path, items in by_path.items():
        levels_map = _arrow_dict_levels(
            path,
            [blob_col for _, blob_col, _ in items],
            cache=dict_levels_cache,
        )
        exprs = []
        for _, blob_col, out_name in items:
            lvls = levels_map.get(blob_col)
            expr = pl.col(blob_col).cast(pl.Enum(lvls)) if lvls else pl.col(blob_col)
            exprs.append(expr.alias(out_name))
        scans.append(pl.scan_ipc(path).select(exprs))
        emitted_order.extend(out_idx for out_idx, _, _ in items)

    lf = scans[0] if len(scans) == 1 else pl.concat(scans, how="horizontal")
    if emitted_order != list(range(len(col_specs))):
        lf = lf.select([out_name for _, _, out_name in col_specs])
    return lf


class DatasetFingerprints(BaseModel):
    """Per-column BLAKE3 fingerprints normally computed once by Rust data_runner."""

    dataset_id: str
    row_structure_hash: str
    filter_hash: str = ""
    col_hashes: dict[str, str] = Field(default_factory=dict)
    column_aliases: dict[str, str] = Field(default_factory=dict)
    cast_aliases: dict[str, dict[str, str]] = Field(default_factory=dict)
    token_to_display: dict[str, str] = Field(default_factory=dict)
    base_row_column: str | None = None
    # Populated for `av2` / `ds2` manifest views: physical field name -> `.arrow` blob path & internal col name.
    column_paths: dict[str, str] = Field(default_factory=dict)
    column_blob_cols: dict[str, str] = Field(default_factory=dict)
    ordered_fields: tuple[str, ...] = Field(default_factory=tuple)
    base_row_path: str | None = None
    num_rows: int | None = None
    base_rows: int | None = None
    base_row_rev: int | None = None
    column_metas: dict[str, ColumnMeta] = Field(default_factory=dict)

    _token_regex: re.Pattern[str] | None = PrivateAttr(default=None)
    _token_regex_ready: bool = PrivateAttr(default=False)
    _dict_levels_cache: dict[tuple[str, str], list[str] | None] = PrivateAttr(default_factory=dict)
    _av2_col_entries: dict[str, dict[str, Any]] = PrivateAttr(default_factory=dict)

    @classmethod
    def _from_ds2_manifest(
        cls,
        p: Path,
        manifest: dict[str, Any],
        *,
        dataset_id: str,
        filter_hash: str,
    ) -> "DatasetFingerprints":
        """Parse a `ds2` split-column base dataset manifest in O(1) without opening any `.arrow` files."""
        raw_cols = manifest.get("columns")
        if not isinstance(raw_cols, list):
            raise ValueError(f"Dataset manifest '{p}' missing 'columns' array")

        ds_dir = p.parent
        ds_uid = str(manifest.get("dataset_uid") or "")
        row_rev = str(manifest.get("row_rev", 0))

        alias: dict[str, str] = {}
        display_aliases: dict[str, str] = {}
        token_to_display: dict[str, str] = {}
        column_paths: dict[str, str] = {}
        column_blob_cols: dict[str, str] = {}
        ordered_fields: list[str] = []
        phys_hashes: dict[str, str] = {}
        column_metas: dict[str, ColumnMeta] = {}

        for entry in raw_cols:
            phys = str(entry["name"])
            rel_blob = str(entry["blob"])
            blob_col = entry.get("blob_col")
            if not isinstance(blob_col, str) or not blob_col:
                raise ValueError(f"Dataset manifest '{p}' column '{phys}' missing 'blob_col'")
            blob_path = str((ds_dir / rel_blob).resolve())
            column_paths[phys] = blob_path
            column_blob_cols[phys] = blob_col
            ordered_fields.append(phys)
            alias[phys] = phys
            column_metas[phys] = _column_meta_from_ds2_entry(entry)

            disp_raw = entry.get("display_name")
            if isinstance(disp_raw, str) and disp_raw:
                display_aliases.setdefault(disp_raw, phys)
                if phys != disp_raw:
                    token_to_display[phys] = disp_raw

            crev = str(entry.get("col_rev", 0))
            atype = str(entry.get("arrow_type") or "")
            ctype = str(entry.get("level") or entry.get("type") or "")
            h = blake3.blake3()
            h.update(b"jasp-basecol-v1\x00")
            h.update(ds_uid.encode("utf-8"))
            h.update(b"\x00")
            h.update(row_rev.encode("utf-8"))
            h.update(b"\x00")
            h.update(phys.encode("utf-8"))
            h.update(b"\x00")
            h.update(atype.encode("utf-8"))
            h.update(b"\x00")
            h.update(ctype.encode("utf-8"))
            h.update(b"\x00")
            h.update(crev.encode("utf-8"))
            phys_hashes[phys] = h.hexdigest()

        for disp, phys in display_aliases.items():
            alias.setdefault(disp, phys)

        rh = blake3.blake3()
        rh.update(b"jasp-baserow-v1\x00")
        rh.update(ds_uid.encode("utf-8"))
        rh.update(b"\x00")
        rh.update(row_rev.encode("utf-8"))
        row_h = rh.hexdigest()

        col_hashes: dict[str, str] = dict(phys_hashes)
        for logical, phys in alias.items():
            if phys in phys_hashes:
                col_hashes[logical] = phys_hashes[phys]

        raw_rows = manifest.get("rows")
        num_rows = int(raw_rows) if isinstance(raw_rows, (int, float)) else None
        raw_row_rev = manifest.get("row_rev")
        base_row_rev = int(raw_row_rev) if isinstance(raw_row_rev, (int, float)) else None

        return cls(
            dataset_id=dataset_id,
            row_structure_hash=row_h,
            filter_hash=filter_hash,
            col_hashes=col_hashes,
            column_aliases=alias,
            token_to_display=token_to_display,
            base_row_column=None,
            column_paths=column_paths,
            column_blob_cols=column_blob_cols,
            ordered_fields=tuple(ordered_fields),
            base_row_path=None,
            num_rows=num_rows,
            base_rows=num_rows,
            base_row_rev=base_row_rev,
            column_metas=column_metas,
        )

    @classmethod
    def _from_view_manifest(
        cls,
        p: Path,
        manifest: dict[str, Any],
        *,
        dataset_id: str,
        filter_hash: str,
    ) -> "DatasetFingerprints":
        """Parse an `av2` JSON view manifest in O(1) without opening any `.arrow` files."""

        raw_cols = manifest.get("columns")
        if not isinstance(raw_cols, list):
            raise ValueError(f"View manifest '{p}' missing 'columns' array")

        raw_tmap = manifest.get("token_map")
        token_map: dict[str, str] = (
            {str(k): str(v) for k, v in raw_tmap.items()} if isinstance(raw_tmap, dict) else {}
        )
        brc_raw = manifest.get("base_row_column")
        base_row_col = str(brc_raw) if isinstance(brc_raw, str) and brc_raw else None
        brp_raw = manifest.get("base_row_path")
        base_row_path = str(brp_raw) if isinstance(brp_raw, str) and brp_raw else None

        alias: dict[str, str] = {}
        token_aliases: dict[str, str] = {}
        display_aliases: dict[str, str] = {}
        cast_aliases: dict[str, dict[str, str]] = {}
        token_to_display: dict[str, str] = {tok: disp for tok, disp in token_map.items() if disp}
        column_paths: dict[str, str] = {}
        column_blob_cols: dict[str, str] = {}
        ordered_fields: list[str] = []
        av2_entries: dict[str, dict[str, Any]] = {}

        for entry in raw_cols:
            phys = str(entry["field"])
            blob_path = str(entry["path"])
            blob_col = entry.get("blob_col")
            if not isinstance(blob_col, str) or not blob_col:
                raise ValueError(f"View manifest '{p}' column '{phys}' missing 'blob_col'")
            column_paths[phys] = blob_path
            column_blob_cols[phys] = blob_col
            ordered_fields.append(phys)
            alias[phys] = phys
            av2_entries[phys] = entry

            raw_cast = entry.get("as")
            cast_as = (
                str(raw_cast)
                if isinstance(raw_cast, str) and raw_cast in _VALID_VIEW_CASTS
                else None
            )
            if cast_as is None:
                for suffix in _VIEW_CAST_SUFFIXES:
                    if phys.endswith(suffix):
                        cast_as = suffix[1:]
                        break

            tok = entry.get("token")
            base_tok: str | None = tok if isinstance(tok, str) and tok else None
            if base_tok is None:
                for suffix in _VIEW_CAST_SUFFIXES:
                    if phys.endswith(suffix):
                        cand = phys[: -len(suffix)]
                        if not token_map or cand in token_map:
                            base_tok = cand
                        break

            if base_tok is not None:
                disp = token_map.get(base_tok)
                if disp:
                    display_aliases.setdefault(disp, phys)
                    token_to_display[phys] = disp
                    if cast_as is not None:
                        cast_aliases.setdefault(disp, {}).setdefault(cast_as, phys)
                token_aliases.setdefault(base_tok, phys)
                if cast_as is not None:
                    cast_aliases.setdefault(base_tok, {})[cast_as] = phys

        for tok, phys in token_aliases.items():
            alias.setdefault(tok, phys)
        for disp, phys in display_aliases.items():
            alias.setdefault(disp, phys)

        rmh = manifest.get("row_mask_hash")
        raw_ch = manifest.get("col_hashes")
        phys_hashes: dict[str, str] = {}
        if (
            isinstance(rmh, str)
            and rmh
            and isinstance(raw_ch, dict)
            and all(isinstance(raw_ch.get(f), str) and raw_ch[f] for f in ordered_fields)
        ):
            row_h = rmh
            for f in ordered_fields:
                phys_hashes[f] = str(raw_ch[f])
            if base_row_col and isinstance(raw_ch.get(base_row_col), str) and raw_ch[base_row_col]:
                phys_hashes[base_row_col] = str(raw_ch[base_row_col])
        else:
            # Fallback for synthetic test manifests that omit precomputed hashes.
            tbl = _read_blobs_pyarrow(
                [(column_paths[f], column_blob_cols[f], f) for f in ordered_fields]
            )
            for i, f in enumerate(ordered_fields):
                phys_hashes[f] = _hash_arrow_array(tbl.column(i), tbl.schema.field(i))
            nrows = int(manifest.get("rows", 0))
            rh = blake3.blake3(f"rows:{nrows}".encode("ascii"))
            if base_row_col and base_row_path:
                br_tbl = _read_blobs_pyarrow([(base_row_path, base_row_col, base_row_col)])
                br_hash = _hash_arrow_array(br_tbl.column(0), br_tbl.schema.field(0))
                phys_hashes[base_row_col] = br_hash
                rh.update(b"\x00baserow:")
                rh.update(br_hash.encode("ascii"))
            row_h = rh.hexdigest()

        col_hashes: dict[str, str] = dict(phys_hashes)
        for logical, phys in alias.items():
            if phys in phys_hashes:
                col_hashes[logical] = phys_hashes[phys]

        raw_rows = manifest.get("rows")
        num_rows = int(raw_rows) if isinstance(raw_rows, (int, float)) else None
        raw_base_rows = manifest.get("base_rows")
        base_rows = int(raw_base_rows) if isinstance(raw_base_rows, (int, float)) else num_rows
        raw_base_row_rev = manifest.get("base_row_rev")
        base_row_rev = int(raw_base_row_rev) if isinstance(raw_base_row_rev, (int, float)) else None

        fp = cls(
            dataset_id=dataset_id,
            row_structure_hash=row_h,
            filter_hash=filter_hash,
            col_hashes=col_hashes,
            column_aliases=alias,
            cast_aliases=cast_aliases,
            token_to_display=token_to_display,
            base_row_column=base_row_col,
            column_paths=column_paths,
            column_blob_cols=column_blob_cols,
            ordered_fields=tuple(ordered_fields),
            base_row_path=base_row_path,
            num_rows=num_rows,
            base_rows=base_rows,
            base_row_rev=base_row_rev,
        )
        fp._av2_col_entries = av2_entries
        return fp

    @classmethod
    def from_arrow_file(
        cls,
        path: str | Path,
        *,
        dataset_id: str = "ds-1",
        filter_hash: str = "",
    ) -> "DatasetFingerprints":
        """Resolve per-column fingerprints from an `av2` JSON view manifest or Arrow IPC file in O(1),
        falling back to BLAKE3 buffer hashing for plain Arrow/Feather files (e.g. unit tests)."""
        p = Path(path)
        if p.suffix.lower() == ".json":
            manifest = json.loads(p.read_text(encoding="utf-8"))
            fmt = manifest.get("format_version")
            if fmt == _VIEW_FORMAT_VERSION:
                return cls._from_view_manifest(
                    p, manifest, dataset_id=dataset_id, filter_hash=filter_hash
                )
            if fmt == _DATASET_FORMAT_VERSION:
                return cls._from_ds2_manifest(
                    p, manifest, dataset_id=dataset_id, filter_hash=filter_hash
                )
            raise ValueError(
                f"Unsupported manifest format_version {fmt!r} in '{p}' "
                f"(expected {_VIEW_FORMAT_VERSION!r} or {_DATASET_FORMAT_VERSION!r})"
            )

        with pa.memory_map(str(p), "r") as source:
            reader = pa_ipc.open_file(source)
            schema = reader.schema
            alias, token_to_display, base_row_col = _extract_arrow_column_mapping(schema)
            column_metas: dict[str, ColumnMeta] = {}
            for field in schema:
                if field.name == base_row_col:
                    continue
                column_metas[field.name] = _column_meta_from_arrow_field(field)

            row_h: str | None = None
            phys_hashes: dict[str, str] | None = None
            num_rows: int | None = None
            base_row_rev: int | None = None

            # Fast path (O(1), 0 rows read): pass-through base cache carrying `jasp:dataset_uid`,
            # `jasp:row_rev`, and per-field `jasp:col_rev` / `jasp:filter_mask_hash`.
            if schema.metadata:
                ds_uid_b = schema.metadata.get(b"jasp:dataset_uid")
                row_rev_b = schema.metadata.get(b"jasp:row_rev")
                if row_rev_b:
                    try:
                        base_row_rev = int(row_rev_b.decode("utf-8", errors="replace"))
                    except ValueError:
                        pass
                if ds_uid_b and row_rev_b:
                    ds_uid = ds_uid_b.decode("utf-8", errors="replace")
                    row_rev = row_rev_b.decode("utf-8", errors="replace")
                    candidate: dict[str, str] = {}
                    ok = True
                    for f in schema:
                        fmeta = f.metadata or {}
                        if b"jasp:col_rev" in fmeta:
                            crev = fmeta[b"jasp:col_rev"].decode("utf-8", errors="replace")
                            h = blake3.blake3()
                            h.update(b"jasp-basecol-v1\x00")
                            h.update(ds_uid.encode("utf-8"))
                            h.update(b"\x00")
                            h.update(row_rev.encode("utf-8"))
                            h.update(b"\x00")
                            h.update(f.name.encode("utf-8"))
                            h.update(b"\x00")
                            h.update(str(f.type).encode("utf-8"))
                            h.update(b"\x00")
                            h.update(crev.encode("utf-8"))
                            candidate[f.name] = h.hexdigest()
                        elif b"jasp:filter_mask_hash" in fmeta:
                            candidate[f.name] = fmeta[b"jasp:filter_mask_hash"].decode(
                                "utf-8", errors="replace"
                            )
                        else:
                            ok = False
                            break
                    if ok:
                        rh = blake3.blake3()
                        rh.update(b"jasp-baserow-v1\x00")
                        rh.update(ds_uid.encode("utf-8"))
                        rh.update(b"\x00")
                        rh.update(row_rev.encode("utf-8"))
                        row_h = rh.hexdigest()
                        phys_hashes = candidate

            # Fallback (plain Arrow/Feather files in unit tests): hash buffers.
            if phys_hashes is None or row_h is None:
                table = reader.read_all()
                num_rows = int(table.num_rows)
                phys_hashes = {
                    field.name: _hash_arrow_array(table.column(i), field)
                    for i, field in enumerate(table.schema)
                }
                rh = blake3.blake3(f"rows:{table.num_rows}".encode("ascii"))
                if base_row_col and base_row_col in phys_hashes:
                    rh.update(b"\x00baserow:")
                    rh.update(phys_hashes[base_row_col].encode("ascii"))
                row_h = rh.hexdigest()

        col_hashes: dict[str, str] = dict(phys_hashes)
        for logical, phys in alias.items():
            if phys in phys_hashes:
                col_hashes[logical] = phys_hashes[phys]

        return cls(
            dataset_id=dataset_id,
            row_structure_hash=row_h,
            filter_hash=filter_hash,
            col_hashes=col_hashes,
            column_aliases=alias,
            token_to_display=token_to_display,
            base_row_column=base_row_col,
            num_rows=num_rows,
            base_rows=num_rows,
            base_row_rev=base_row_rev,
            column_metas=column_metas,
        )

    def resolve_physical(self, column: str) -> str:
        return self.column_aliases.get(column, column)

    def column_meta(self, column: str) -> ColumnMeta:
        """Return three-axis `ColumnMeta` for `column` (accepting storage token or display name)."""
        phys = self.resolve_physical(column)
        cached = self.column_metas.get(phys)
        if cached is not None:
            return cached
        blob_path = self.column_paths.get(phys)
        blob_col = self.column_blob_cols.get(phys)
        if blob_path and blob_col:
            entry = self._av2_col_entries.get(phys, {})
            with pa.memory_map(blob_path, "r") as source:
                schema = pa_ipc.open_file(source).schema
            idx = _resolve_blob_col_index(schema, blob_col, blob_path)
            field = schema.field(idx)
            disp = self.display_name(phys)
            raw_as = entry.get("as")
            meta = _column_meta_from_arrow_field(
                field,
                name_override=phys,
                display_name_override=disp if disp != phys else None,
                measure_override=raw_as if isinstance(raw_as, str) else None,
                entry_overrides=entry,
            )
            self.column_metas[phys] = meta
            return meta
        raise KeyError(f"Column '{column}' not found in dataset '{self.dataset_id}'")

    def resolve_cast(self, column: str, cast: str) -> str:
        """Return the pre-cast `av2` field for `(column, cast)` when bare `column` would resolve elsewhere.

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
        When `in_place=True`, mutates plain `dict`/`list` containers in place to avoid
        redundant allocations on freshly dumped result trees.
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
            # Preserve sorted unique column set so column selection order doesn't cause false misses.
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
    """Enforced column-projected lazy handle over an `av2` manifest view or Arrow IPC dataset.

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
        # Preserve caller order while deduplicating.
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
        if self._fingerprints.num_rows is None:
            if self._fingerprints.column_paths:
                first_blob = next(iter(self._fingerprints.column_paths.values()), None)
                self._fingerprints.num_rows = (
                    int(pl.scan_ipc(first_blob).select(pl.len()).collect().item())
                    if first_blob
                    else 0
                )
            else:
                self._fingerprints.num_rows = int(
                    pl.scan_ipc(self._path).select(pl.len()).collect().item()
                )
        return self._fingerprints.num_rows

    @property
    def num_cols(self) -> int:
        return len(self._columns)

    @property
    def base_rows(self) -> int:
        if self._fingerprints.base_rows is not None:
            return self._fingerprints.base_rows
        return self.num_rows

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
        """Resolve `(column, cast)` to its materialized `av2` cast field when disambiguation is needed."""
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
        if self._fingerprints.column_paths:
            specs = [
                (
                    self._fingerprints.column_paths[phys],
                    self._fingerprints.column_blob_cols[phys],
                    rename_map.get(phys, phys),
                )
                for phys in phys_cols
            ]
            if include_row_id and self._fingerprints.base_row_column and self._fingerprints.base_row_path:
                specs = [
                    (self._fingerprints.base_row_path, self._fingerprints.base_row_column, "__row_id"),
                    *specs,
                ]
                return _scan_blobs_polars(
                    specs, dict_levels_cache=self._fingerprints._dict_levels_cache
                ).with_columns(pl.col("__row_id").cast(pl.Int32))
            lf = _scan_blobs_polars(specs, dict_levels_cache=self._fingerprints._dict_levels_cache)
            if include_row_id:
                lf = lf.with_row_index("__row_id").with_columns(pl.col("__row_id").cast(pl.Int32))
            return lf

        select_cols = list(phys_cols)
        has_embedded_base_row = (
            include_row_id
            and self._fingerprints.base_row_column is not None
            and self._fingerprints.base_row_column not in select_cols
        )
        if has_embedded_base_row and self._fingerprints.base_row_column is not None:
            select_cols = [self._fingerprints.base_row_column, *select_cols]
        lf = pl.scan_ipc(self._path).select(select_cols)
        levels_map = _arrow_dict_levels(
            self._path, phys_cols, cache=self._fingerprints._dict_levels_cache
        )
        if levels_map:
            lf = lf.with_columns([pl.col(c).cast(pl.Enum(lvls)) for c, lvls in levels_map.items()])
        if has_embedded_base_row and self._fingerprints.base_row_column is not None:
            rename_map = {**rename_map, self._fingerprints.base_row_column: "__row_id"}
        if rename_map:
            lf = lf.rename(rename_map)
        if include_row_id:
            if has_embedded_base_row:
                lf = lf.with_columns(pl.col("__row_id").cast(pl.Int32))
            else:
                lf = lf.with_row_index("__row_id").with_columns(pl.col("__row_id").cast(pl.Int32))
        return lf

    def to_polars(self, *, include_row_id: bool = False) -> pl.DataFrame:
        """Read only the projected columns from Arrow IPC, renamed to requested logical names.

        When `include_row_id=True`, attaches a `__row_id` (`Int32`) column with 0-based base
        dataset row indices so listwise `.drop_nulls()` outputs can scatter back accurately.
        """
        if self._fingerprints.column_paths or include_row_id:
            return self.scan_polars(include_row_id=include_row_id).collect()
        phys_cols, rename_map = self._physical_and_rename()
        df = pl.read_ipc(self._path, columns=phys_cols)
        levels_map = _arrow_dict_levels(
            self._path, phys_cols, cache=self._fingerprints._dict_levels_cache
        )
        if levels_map:
            df = df.with_columns([pl.col(c).cast(pl.Enum(lvls)) for c, lvls in levels_map.items()])
        if rename_map:
            df = df.rename(rename_map)
        return df

    def base_row_ids(self) -> list[int] | None:
        """Return original 0-based dataset row indices if the view carries `__base_row`."""
        brc = self._fingerprints.base_row_column
        if not brc:
            return None
        if self._fingerprints.base_row_path:
            return pl.read_ipc(self._fingerprints.base_row_path).get_column(brc).to_list()
        return pl.read_ipc(self._path, columns=[brc]).get_column(brc).to_list()

    def to_pyarrow(self) -> pa.Table:
        """Read only the projected columns as a PyArrow Table."""
        phys_cols, rename_map = self._physical_and_rename()
        if self._fingerprints.column_paths:
            specs = [
                (
                    self._fingerprints.column_paths[phys],
                    self._fingerprints.column_blob_cols[phys],
                    rename_map.get(phys, phys),
                )
                for phys in phys_cols
            ]
            return _read_blobs_pyarrow(specs)
        with pa.memory_map(str(self._path), "r") as source:
            reader = pa_ipc.open_file(source)
            tbl = reader.read_all().select(phys_cols)
        if rename_map:
            tbl = tbl.rename_columns([rename_map.get(c, c) for c in tbl.column_names])
        return tbl


class Dataset:
    """Full dataset handle backed by an `av2` manifest view or NEO Arrow/Feather base cache."""

    def __init__(
        self,
        path: str | Path,
        fingerprints: DatasetFingerprints | None = None,
        *,
        dataset_id: str = "ds-1",
        filter_hash: str = "",
    ) -> None:
        self._path = Path(path)
        self._fingerprints = (
            fingerprints
            if fingerprints is not None
            else DatasetFingerprints.from_arrow_file(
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
    ) -> "Dataset":
        """Convenience helper (mainly for tests) that writes a Polars DataFrame to Arrow IPC."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.write_ipc(p, compression="lz4")
        return cls(p, dataset_id=dataset_id, filter_hash=filter_hash)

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
        if self._fingerprints.num_rows is None:
            if self._fingerprints.column_paths:
                first_blob = next(iter(self._fingerprints.column_paths.values()), None)
                self._fingerprints.num_rows = (
                    int(pl.scan_ipc(first_blob).select(pl.len()).collect().item())
                    if first_blob
                    else 0
                )
            else:
                self._fingerprints.num_rows = int(
                    pl.scan_ipc(self._path).select(pl.len()).collect().item()
                )
        return self._fingerprints.num_rows

    @property
    def num_cols(self) -> int:
        if self._fingerprints.ordered_fields:
            return len(self._fingerprints.ordered_fields)
        return len(set(self._fingerprints.column_aliases.values())) or len(self._fingerprints.col_hashes)

    @property
    def base_rows(self) -> int:
        if self._fingerprints.base_rows is not None:
            return self._fingerprints.base_rows
        return self.num_rows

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
        """Resolve `(column, cast)` to its materialized `av2` cast field when disambiguation is needed."""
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
        if self._fingerprints.column_paths:
            specs = [
                (
                    self._fingerprints.column_paths[phys],
                    self._fingerprints.column_blob_cols[phys],
                    phys,
                )
                for phys in self._fingerprints.ordered_fields
            ]
            if include_row_id and self._fingerprints.base_row_column and self._fingerprints.base_row_path:
                specs = [
                    (self._fingerprints.base_row_path, self._fingerprints.base_row_column, "__row_id"),
                    *specs,
                ]
                return _scan_blobs_polars(
                    specs, dict_levels_cache=self._fingerprints._dict_levels_cache
                ).with_columns(pl.col("__row_id").cast(pl.Int32))
            lf = _scan_blobs_polars(specs, dict_levels_cache=self._fingerprints._dict_levels_cache)
            if include_row_id:
                lf = lf.with_row_index("__row_id").with_columns(pl.col("__row_id").cast(pl.Int32))
            return lf
        lf = pl.scan_ipc(self._path)
        levels_map = _arrow_dict_levels(
            self._path,
            list(self._fingerprints.ordered_fields or self._fingerprints.col_hashes.keys()),
            cache=self._fingerprints._dict_levels_cache,
        )
        if levels_map:
            lf = lf.with_columns([pl.col(c).cast(pl.Enum(lvls)) for c, lvls in levels_map.items()])
        if include_row_id:
            if self._fingerprints.base_row_column:
                lf = lf.with_columns(pl.col(self._fingerprints.base_row_column).cast(pl.Int32).alias("__row_id"))
            else:
                lf = lf.with_row_index("__row_id").with_columns(pl.col("__row_id").cast(pl.Int32))
        return lf

    def to_polars(self, *, include_row_id: bool = False, display_names: bool = False) -> pl.DataFrame:
        if self._fingerprints.column_paths or include_row_id:
            df = self.scan_polars(include_row_id=include_row_id).collect()
        else:
            df = pl.read_ipc(self._path)
            levels_map = _arrow_dict_levels(
                self._path, list(df.columns), cache=self._fingerprints._dict_levels_cache
            )
            if levels_map:
                df = df.with_columns([pl.col(c).cast(pl.Enum(lvls)) for c, lvls in levels_map.items()])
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

    def to_pyarrow(self) -> pa.Table:
        if self._fingerprints.column_paths:
            specs = [
                (
                    self._fingerprints.column_paths[phys],
                    self._fingerprints.column_blob_cols[phys],
                    phys,
                )
                for phys in self._fingerprints.ordered_fields
            ]
            return _read_blobs_pyarrow(specs)
        with pa.memory_map(str(self._path), "r") as source:
            return pa_ipc.open_file(source).read_all()
