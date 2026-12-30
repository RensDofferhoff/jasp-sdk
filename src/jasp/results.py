"""neo-v2 declarative results schema (ResultDocument, TableNode, PlotNode, ThemeSpec, UserEdits) and Report builder."""

from __future__ import annotations

from contextlib import contextmanager
import datetime
import decimal
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import TYPE_CHECKING, Annotated, Any, Callable, Iterator, Literal, Mapping, Sequence, Union

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    SerializerFunctionWrapHandler,
    Tag,
    field_validator,
    model_serializer,
)

if TYPE_CHECKING:
    import polars as pl

from .custom_plots import (
    CustomPlotRecipeSpec,
    PlotRecipeDefinition,
    get_registered_plot_recipe,
    persist_and_render_initial_recipe,
)
from .data import (
    ColumnMeta,
    _default_measure_for_v3_data_type,
    _infer_v3_data_type_from_polars,
    _levels_compact_json,
    _normalize_column_format,
    _normalize_v3_data_type,
    slug_node_id,
    store_column_levels,
)

NodeStatus = Literal["pending", "running", "complete", "error"]
ColumnType = Literal["string", "int", "number", "pvalue", "percent", "boolean"]
ColumnFormatKind = Literal[
    "general",
    "currency",
    "percent",
    "fixed",
    "scientific",
    "unit",
    "date",
    "datetime",
    "time",
    "duration",
    "boolean",
]
DurationUnit = Literal["auto", "ms", "s", "min", "h", "d"]
MeasureType = Literal["scale", "ordinal", "nominal", "unstructured"]
CollisionPolicy = Literal["disambiguate", "error"]
OutputCommitMode = Literal["auto", "manual"]

_VALID_DURATION_UNITS: frozenset[str] = frozenset({"auto", "ms", "s", "min", "h", "d"})

# Canonical ISO 4217 currency symbols (mirrored from jasp_arrow_meta/src/types.rs).
_ISO_4217_SYMBOLS: dict[str, str] = {
    "AED": "د.إ",
    "AFN": "؋",
    "ALL": "L",
    "AMD": "֏",
    "ARS": "$",
    "AUD": "A$",
    "AZN": "₼",
    "BAM": "KM",
    "BDT": "৳",
    "BGN": "лв",
    "BHD": ".د.ب",
    "BOB": "Bs.",
    "BRL": "R$",
    "CAD": "CA$",
    "CHF": "CHF",
    "CLP": "$",
    "CNY": "¥",
    "COP": "$",
    "CRC": "₡",
    "CZK": "Kč",
    "DKK": "kr",
    "DOP": "RD$",
    "DZD": "د.ج",
    "EGP": "E£",
    "ETB": "Br",
    "EUR": "€",
    "GBP": "£",
    "GEL": "₾",
    "GHS": "₵",
    "GTQ": "Q",
    "HKD": "HK$",
    "HUF": "Ft",
    "IDR": "Rp",
    "ILS": "₪",
    "INR": "₹",
    "IQD": "ع.د",
    "IRR": "﷼",
    "ISK": "kr",
    "JMD": "J$",
    "JOD": "JD",
    "JPY": "¥",
    "KES": "KSh",
    "KRW": "₩",
    "KWD": "د.ك",
    "KZT": "₸",
    "LBP": "L£",
    "LKR": "Rs",
    "MAD": "د.م.",
    "MDL": "L",
    "MKD": "ден",
    "MMK": "K",
    "MNT": "₮",
    "MXN": "MX$",
    "MYR": "RM",
    "NGN": "₦",
    "NOK": "kr",
    "NPR": "रू",
    "NZD": "NZ$",
    "OMR": "ر.ع.",
    "PAB": "B/.",
    "PEN": "S/",
    "PHP": "₱",
    "PKR": "₨",
    "PLN": "zł",
    "PYG": "₲",
    "QAR": "ر.ق",
    "RON": "lei",
    "RSD": "дин.",
    "RUB": "₽",
    "SAR": "﷼",
    "SEK": "kr",
    "SGD": "S$",
    "THB": "฿",
    "TND": "د.ت",
    "TRY": "₺",
    "TWD": "NT$",
    "TZS": "TSh",
    "UAH": "₴",
    "UGX": "USh",
    "USD": "$",
    "UYU": "$U",
    "UZS": "so'm",
    "VND": "₫",
    "XAF": "FCFA",
    "XOF": "CFA",
    "ZAR": "R",
}


def _normalize_cell(val: Any) -> Any:
    """Normalize IEEE special floats, decimals, and temporal values into JSON-safe table cells."""
    if isinstance(val, float):
        if math.isnan(val):
            return "NaN"
        if math.isinf(val):
            return "Inf" if val > 0 else "-Inf"
        return val
    if isinstance(val, decimal.Decimal):
        if val.is_nan():
            return "NaN"
        if val.is_infinite():
            return "Inf" if val > 0 else "-Inf"
        return float(val)
    if isinstance(val, datetime.datetime):
        return val.isoformat()
    if isinstance(val, datetime.date):
        return val.isoformat()
    if isinstance(val, datetime.time):
        return val.isoformat()
    if isinstance(val, datetime.timedelta):
        return int(round(val.total_seconds() * 1_000_000))
    # Handle numpy scalar types transparently.
    if hasattr(val, "item") and callable(val.item):
        return _normalize_cell(val.item())
    return val


def _sanitize_json_tree(val: Any) -> Any:
    """Recursively sanitize a JSON payload (`BaseNode.export`, `DataNode.data`, etc.).

    Normalizes IEEE 754 special floats (`NaN` -> `"NaN"`, `±Inf` -> `"Inf"`/`"-Inf"`),
    `None`, `Decimal`, temporal objects, NumPy scalars/arrays, Polars Series, and nested
    containers into strict RFC 8259 JSON-safe Python values.
    """
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, Mapping):
        return {str(k): _sanitize_json_tree(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_tree(v) for v in val]
    if isinstance(val, BaseModel):
        return _sanitize_json_tree(val.model_dump(mode="python"))
    if type(val).__module__ == "numpy":
        if hasattr(val, "ndim") and getattr(val, "ndim", 0) > 0 and hasattr(val, "tolist"):
            return _sanitize_json_tree(val.tolist())
        if hasattr(val, "item") and callable(val.item):
            return _sanitize_json_tree(val.item())
    pl_mod = sys.modules.get("polars")
    if pl_mod is not None and isinstance(val, pl_mod.Series):
        return _sanitize_json_tree(val.to_list())
    return _normalize_cell(val)


def _sanitize_export(export: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if export is None:
        return None
    if not isinstance(export, Mapping):
        raise TypeError(f"export must be a mapping or None, got {type(export).__name__}")
    return {str(k): _sanitize_json_tree(v) for k, v in export.items()}



def _altair_validate_enabled() -> bool:
    """Return True when `JASP_ALTAIR_VALIDATE` opts into Altair's Python JSON-Schema check."""
    return os.environ.get("JASP_ALTAIR_VALIDATE", "").strip().lower() in ("1", "true", "yes")


def _chart_to_vegalite_spec(chart: Any) -> dict[str, Any]:
    """Serialize an Altair/Vega-Lite chart without Altair's hardcoded 5,000-row wall.

    JASP enforces plot/step size limits explicitly via `@jasp.step(max_rows=...)` and
    `jasp.check_limit(...)` (with user-driven "Run anyway" overrides), so Altair's default
    5,000-row `MaxRowsError` must not block charts that passed or overrode JASP's limits.

    Defaults to `validate=False` in production to skip Altair's ~5-10ms per-chart Python
    JSON-Schema check (strict Vega-Lite v6 + Vega compilation runs in tests/CI). Set
    `JASP_ALTAIR_VALIDATE=1` to re-enable Altair's local schema check during development.
    """
    validate = _altair_validate_enabled()

    def _serialize() -> dict[str, Any]:
        try:
            return chart.to_dict(validate=validate)
        except TypeError:
            return chart.to_dict()

    alt_mod = sys.modules.get("altair")
    if alt_mod is not None and hasattr(alt_mod, "data_transformers"):
        with alt_mod.data_transformers.disable_max_rows():
            return _serialize()
    return _serialize()


ARROW_SIDECAR_MIN_ROWS = 3_000
_SAFE_PLOT_ID_RE = re.compile(r"[^A-Za-z0-9_\-]+")


def _arrow_sidecar_threshold() -> int:
    raw = os.environ.get("JASP_PLOT_ARROW_MIN_ROWS")
    if raw is not None:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return ARROW_SIDECAR_MIN_ROWS


def _to_polars_frame(obj: Any) -> Any | None:
    """Convert a Polars DataFrame/LazyFrame or Pandas DataFrame to a Polars DataFrame."""
    if obj is None:
        return None
    pl_mod = sys.modules.get("polars")
    if pl_mod is not None:
        if isinstance(obj, pl_mod.DataFrame):
            return obj
        if isinstance(obj, pl_mod.LazyFrame):
            return obj.collect()
    pd_mod = sys.modules.get("pandas")
    if pd_mod is not None and isinstance(obj, pd_mod.DataFrame):
        import polars as pl
        return pl.from_pandas(obj)
    return None


def _write_arrow_sidecar(df: Any, *, output_dir: Path, prefix: str) -> str:
    """Write a Polars DataFrame as uncompressed Arrow IPC in `output_dir` and return its relative filename.

    Casts `pl.Enum` and `pl.Categorical` columns to `pl.String` before writing because
    `@uwdata/flechette 2.8` fails on Polars `uint8` dictionary indices, while preserving
    native `Utf8View` strings.
    """
    import blake3
    import polars as pl

    cat_casts = [
        pl.col(col_name).cast(pl.String)
        for col_name, dtype in df.schema.items()
        if isinstance(dtype, (pl.Enum, pl.Categorical))
    ]
    if cat_casts:
        df = df.with_columns(cat_casts)

    buf = io.BytesIO()
    df.write_ipc(buf, compression="uncompressed")
    raw_bytes = buf.getvalue()
    digest = blake3.blake3(raw_bytes).hexdigest()[:12]
    safe_prefix = _SAFE_PLOT_ID_RE.sub("_", prefix).strip("_")[:40] or "plot"
    filename = f"plotdata_{safe_prefix}_{digest}.arrow"
    output_dir.mkdir(parents=True, exist_ok=True)
    dst = output_dir / filename
    if not dst.exists():
        tmp = output_dir / f".{filename}.{os.getpid()}.tmp"
        tmp.write_bytes(raw_bytes)
        os.replace(tmp, dst)
    return filename


def _write_data_arrow_sidecar(df: Any, *, output_dir: Path, node_id: str) -> str:
    """Write a Polars/Pandas DataFrame or LazyFrame as an LZ4 Arrow IPC Feather sidecar in `output_dir`.

    Uses `CompatLevel.oldest()` when supported so both Python (`polars`) and R (`arrow::read_feather`)
    can read string/factor columns without `Utf8View` compatibility issues.
    """
    import blake3
    import polars as pl

    frame = _to_polars_frame(df)
    if frame is None:
        raise TypeError(
            f"Report.data(df=...) expects a Polars DataFrame/LazyFrame or Pandas DataFrame, got {type(df).__name__}"
        )

    buf = io.BytesIO()
    compat_cls = getattr(pl, "CompatLevel", None)
    if compat_cls is not None and hasattr(compat_cls, "oldest"):
        frame.write_ipc(buf, compression="lz4", compat_level=compat_cls.oldest())
    else:
        frame.write_ipc(buf, compression="lz4")
    raw_bytes = buf.getvalue()
    digest = blake3.blake3(raw_bytes).hexdigest()[:12]
    safe_prefix = _SAFE_PLOT_ID_RE.sub("_", slug_node_id(node_id)).strip("_")[:40] or "data"
    filename = f"data_{safe_prefix}_{digest}.arrow"
    output_dir.mkdir(parents=True, exist_ok=True)
    dst = output_dir / filename
    if not dst.exists():
        tmp = output_dir / f".{filename}.{os.getpid()}.tmp"
        tmp.write_bytes(raw_bytes)
        os.replace(tmp, dst)
    return filename


def _externalize_altair_chart(
    chart: Any,
    *,
    plot_id: str,
    output_dir: Path | None,
    min_rows: int,
) -> tuple[Any, int, bool, set[str]]:
    """Walk an Altair chart tree without mutating it, externalizing large DataFrames to `.arrow` files.

    Returns `(chart_for_serialization, total_rows, has_row_id, externalized_urls)`.
    """
    alt_mod = sys.modules.get("altair")
    externalized_urls: set[str] = set()
    total_rows = 0
    has_row_id = False
    layer_counter = 0

    def _visit(node: Any) -> Any:
        nonlocal total_rows, has_row_id, layer_counter
        if node is None:
            return node

        changed = False
        new_data = getattr(node, "data", None)
        df = _to_polars_frame(new_data)
        if df is not None:
            n_rows = int(df.height)
            total_rows += n_rows
            if "_row_id" in df.columns:
                has_row_id = True
            if output_dir is not None and n_rows > min_rows and alt_mod is not None:
                fname = _write_arrow_sidecar(
                    df,
                    output_dir=output_dir,
                    prefix=f"{plot_id}_{layer_counter}",
                )
                layer_counter += 1
                externalized_urls.add(fname)
                new_data = alt_mod.UrlData(url=fname)
                changed = True

        list_updates: dict[str, list[Any]] = {}
        for attr in ("layer", "hconcat", "vconcat", "concat"):
            children = getattr(node, attr, None)
            if isinstance(children, (list, tuple)):
                updated_children = []
                any_child_changed = False
                for child in children:
                    c2 = _visit(child)
                    if c2 is not child:
                        any_child_changed = True
                    updated_children.append(c2)
                if any_child_changed:
                    list_updates[attr] = updated_children
                    changed = True

        spec_child = getattr(node, "spec", None)
        new_spec_child = spec_child
        if spec_child is not None and hasattr(spec_child, "to_dict"):
            new_spec_child = _visit(spec_child)
            if new_spec_child is not spec_child:
                changed = True

        if not changed:
            return node

        cloned = node.copy(deep=False) if hasattr(node, "copy") else node
        if new_data is not getattr(node, "data", None):
            cloned.data = new_data
        for attr, updated_children in list_updates.items():
            setattr(cloned, attr, updated_children)
        if new_spec_child is not spec_child:
            cloned.spec = new_spec_child
        return cloned

    rewritten = _visit(chart)
    return rewritten, total_rows, has_row_id, externalized_urls


def _stamp_arrow_format(obj: Any, externalized_urls: set[str]) -> None:
    """Attach `format: {"type": "arrow"}` to externalized `{"url": ...}` data nodes in a Vega-Lite dict."""
    if not externalized_urls:
        return
    if isinstance(obj, dict):
        url = obj.get("url")
        if isinstance(url, str) and url in externalized_urls:
            obj["format"] = {"type": "arrow"}
        for v in obj.values():
            _stamp_arrow_format(v, externalized_urls)
    elif isinstance(obj, list):
        for item in obj:
            _stamp_arrow_format(item, externalized_urls)


class NodeError(BaseModel):
    code: str
    message: str


class Diagnostic(BaseModel):
    level: Literal["info", "warning", "error"]
    code: str
    message: str


class ColumnFormatSpec(BaseModel):
    """Declarative column/cell display format hint mirroring `neo-v2.ts`'s `ColumnFormatSpec`."""

    model_config = ConfigDict(populate_by_name=True)

    kind: ColumnFormatKind = "general"
    currencyCode: str | None = Field(
        default=None,
        validation_alias=AliasChoices("currencyCode", "currency_code"),
    )
    currencySymbol: str | None = Field(
        default=None,
        validation_alias=AliasChoices("currencySymbol", "currency_symbol"),
    )
    timezone: str | None = None
    decimals: int | None = None
    durationUnit: DurationUnit | None = Field(
        default=None,
        validation_alias=AliasChoices("durationUnit", "duration_unit"),
    )
    unitLabel: str | None = Field(
        default=None,
        validation_alias=AliasChoices("unitLabel", "unit_label"),
    )
    dateFormat: str | None = Field(
        default=None,
        validation_alias=AliasChoices("dateFormat", "date_format"),
    )

    @classmethod
    def from_column_meta(cls, meta: ColumnMeta) -> "ColumnFormatSpec | None":
        """Derive a `ColumnFormatSpec` from a dataset's `ColumnMeta`, or `None` for plain unformatted columns."""
        sem = meta.semantic
        if sem == "currency":
            code = meta.currency_code.strip().upper() if meta.currency_code else None
            sym = _ISO_4217_SYMBOLS.get(code) if code else None
            return cls(
                kind="currency",
                currencyCode=code,
                currencySymbol=sym,
                decimals=meta.decimals,
            )
        if sem == "percent":
            return cls(kind="percent", decimals=meta.decimals)
        if sem == "fixed":
            return cls(kind="fixed", decimals=meta.decimals)
        if sem == "scientific":
            return cls(kind="scientific", decimals=meta.decimals)
        if sem == "unit":
            return cls(kind="unit", unitLabel=meta.unit_label, decimals=meta.decimals)

        dt = meta.data_type
        if dt == "date":
            return cls(kind="date", dateFormat=meta.date_format)
        if dt == "datetime":
            return cls(kind="datetime", timezone=meta.timezone, dateFormat=meta.date_format)
        if dt == "time":
            return cls(kind="time", dateFormat=meta.date_format)
        if dt == "duration":
            du: DurationUnit | None = (
                meta.duration_unit  # type: ignore[assignment]
                if meta.duration_unit in _VALID_DURATION_UNITS
                else None
            )
            return cls(kind="duration", durationUnit=du, decimals=meta.decimals)
        if dt == "boolean":
            return cls(kind="boolean")

        if meta.decimals is not None:
            return cls(kind="fixed", decimals=meta.decimals)
        return None


class TableColumn(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    key: str
    label: str
    type: ColumnType = "number"
    overtitle: str | None = None
    combineAbove: bool = False
    symbol: str | None = None
    formatSpec: ColumnFormatSpec | None = Field(
        default=None,
        validation_alias=AliasChoices("formatSpec", "format_spec"),
    )


Column = TableColumn


class FootnoteTarget(BaseModel):
    row: int | None = None
    col: str | None = None


class Footnote(BaseModel):
    id: str
    text: str
    target: Literal["table"] | FootnoteTarget = "table"


def make_footnotes(
    items: Sequence[Footnote | Mapping[str, Any] | str | None] | None,
    *,
    prefix: str = "fn",
) -> list[Footnote]:
    """Normalize plain strings, dicts, or `Footnote` instances into D11-safe `list[Footnote]`."""
    if not items:
        return []
    out: list[Footnote] = []
    idx = 0
    for item in items:
        if item is None:
            continue
        if isinstance(item, Footnote):
            out.append(item)
            continue
        if isinstance(item, Mapping):
            out.append(Footnote.model_validate(item))
            continue
        text = str(item).strip()
        if text:
            idx += 1
            out.append(Footnote(id=slug_node_id(f"{prefix}_{idx}"), text=text))
    return out


class BaseNode(BaseModel):
    id: str
    title: str | None = None
    status: NodeStatus = "complete"
    error: NodeError | None = None
    export: dict[str, Any] | None = Field(default=None)

    @field_validator("export", mode="before")
    @classmethod
    def _validate_export(cls, v: Any) -> dict[str, Any] | None:
        if v is None:
            return None
        return _sanitize_export(v)

    @model_serializer(mode="wrap")
    def _serialize_base_node(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if isinstance(data, dict) and data.get("export") is None:
            data.pop("export", None)
        return data


class TableNode(BaseNode):
    type: Literal["table"] = "table"
    columns: list[TableColumn] = Field(default_factory=list)
    rows: list[dict[str, Any]] | None = None
    rowsRef: str | None = None
    footnotes: list[Footnote] = Field(default_factory=list)


class VegaLitePlotNode(BaseNode):
    type: Literal["plot"] = "plot"
    kind: Literal["vega_lite"] = "vega_lite"
    caption: str | None = None
    defaultWidth: int = 480
    defaultHeight: int = 320
    spec: dict[str, Any] = Field(default_factory=dict)
    dataRef: str | None = None
    rowCount: int | None = None
    selectable: bool | None = None


class CustomPlotNode(BaseNode):
    type: Literal["plot"] = "plot"
    kind: Literal["custom"] = "custom"
    caption: str | None = None
    format: str = "svg"
    defaultWidth: int = 480
    defaultHeight: int = 320
    defaultDpi: int | None = None
    asset: str
    recipe: CustomPlotRecipeSpec | None = None
    recipeKey: str | None = None
    editable: bool = False


PlotNode = Annotated[Union[VegaLitePlotNode, CustomPlotNode], Field(discriminator="kind")]


class TextNode(BaseNode):
    type: Literal["text"] = "text"
    format: Literal["markdown", "plain"] = "markdown"
    content: str = ""


class LimitExceededInfo(BaseModel):
    """Structured metadata attached to a warning callout emitted when a step limit trips."""

    stepId: str
    metric: str
    actual: int
    limit: int
    overridable: bool = True


class CalloutNode(BaseNode):
    type: Literal["callout"] = "callout"
    level: Literal["info", "warning", "error"] = "info"
    content: str = ""
    limitInfo: LimitExceededInfo | None = None


class CodeNode(BaseNode):
    type: Literal["code"] = "code"
    language: Literal["python", "r"] = "python"
    content: str = ""


class ArtifactNode(BaseNode):
    type: Literal["artifact"] = "artifact"
    label: str
    asset: str
    mimeType: str
    bytes: int


class OutputPreviewTable(BaseModel):
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)


class DatasetOutputNode(BaseNode):
    type: Literal["dataset_output"] = "dataset_output"
    outputKey: str
    description: str | None = None
    rows: int = 0
    cols: int = 0
    columnNames: list[str] = Field(default_factory=list)
    preview: OutputPreviewTable | None = None


class ColumnOutputNode(BaseNode):
    type: Literal["column_output"] = "column_output"
    outputKey: str
    columnName: str
    targetDatasetId: str | None = None
    measureType: MeasureType = "scale"
    description: str | None = None
    nonNullCount: int | None = None
    totalRows: int | None = None


class DataNode(BaseNode):
    """Invisible machine-readable data node for Syntax SDKs, Autostat Reports, and AI/MCP."""

    type: Literal["data"] = "data"
    data: dict[str, Any] = Field(default_factory=dict)
    dataRef: str | None = Field(default=None)

    @field_validator("data", mode="before")
    @classmethod
    def _validate_data(cls, v: Any) -> dict[str, Any]:
        if v is None:
            return {}
        if not isinstance(v, Mapping):
            raise TypeError(f"DataNode.data must be a mapping, got {type(v).__name__}")
        return {str(k): _sanitize_json_tree(val) for k, val in v.items()}


class CommittedColumnOutput(BaseModel):
    output_key: str
    dataset_id: str
    token: str
    display_name: str
    revision: int = 0
    pending: bool = False
    detached: bool = False
    warning: str | None = None


class CommittedDatasetOutput(BaseModel):
    output_key: str
    dataset_id: str
    title: str
    revision: int = 0
    rows: int = 0
    cols: int = 0
    pending: bool = False
    detached: bool = False
    warning: str | None = None


class CommittedDataOutputs(BaseModel):
    columns: list[CommittedColumnOutput] = Field(default_factory=list)
    datasets: list[CommittedDatasetOutput] = Field(default_factory=list)


class SectionNode(BaseNode):
    type: Literal["section"] = "section"
    collapsedByDefault: bool = False
    children: list["ResultNode"] = Field(default_factory=list)


def _discriminate_result_node(v: Any) -> str | None:
    if isinstance(v, dict):
        node_type = v.get("type")
        if node_type == "plot":
            return f"plot:{v.get('kind', 'vega_lite')}"
        return str(node_type) if node_type is not None else None
    node_type = getattr(v, "type", None)
    if node_type == "plot":
        return f"plot:{getattr(v, 'kind', 'vega_lite')}"
    return str(node_type) if node_type is not None else None


ResultNode = Annotated[
    Union[
        Annotated[SectionNode, Tag("section")],
        Annotated[TableNode, Tag("table")],
        Annotated[VegaLitePlotNode, Tag("plot:vega_lite")],
        Annotated[CustomPlotNode, Tag("plot:custom")],
        Annotated[TextNode, Tag("text")],
        Annotated[CalloutNode, Tag("callout")],
        Annotated[CodeNode, Tag("code")],
        Annotated[ArtifactNode, Tag("artifact")],
        Annotated[DatasetOutputNode, Tag("dataset_output")],
        Annotated[ColumnOutputNode, Tag("column_output")],
        Annotated[DataNode, Tag("data")],
    ],
    Discriminator(_discriminate_result_node),
]

SectionNode.model_rebuild()


class ResultDocument(BaseModel):
    schemaVersion: Literal["neo-v2"] = "neo-v2"
    status: NodeStatus = "complete"
    nodes: list[ResultNode] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    committedOutputs: CommittedDataOutputs | None = None


# ── Theme & UserEdits schemas (consumed by results-ui & custom plot actions) ──


class TypographyTheme(BaseModel):
    fontFamily: str = "Inter, FreeSans, sans-serif"
    baseFontSizePx: int = 13


class PaletteTheme(BaseModel):
    categorical: list[str] = Field(
        default_factory=lambda: [
            "#4E79A7",
            "#F28E2B",
            "#E15759",
            "#76B7B2",
            "#59A14F",
            "#EDC948",
        ]
    )
    sequential: str = "viridis"


class TableTheme(BaseModel):
    style: Literal["apa7", "compact"] = "apa7"
    numDecimals: int = 3
    exactPValues: bool = False
    pThreshold: float = 0.001
    leadingZeroOnP: bool = False


class ThemeSpec(BaseModel):
    id: str = "jasp-apa-light"
    mode: Literal["light", "dark"] = "light"
    typography: TypographyTheme = Field(default_factory=TypographyTheme)
    palette: PaletteTheme = Field(default_factory=PaletteTheme)
    tables: TableTheme = Field(default_factory=TableTheme)
    vegaConfig: dict[str, Any] = Field(default_factory=dict)


class AxisEditPatch(BaseModel):
    title: str | None = None
    domain: list[float] | None = None
    domainMin: float | None = None
    domainMax: float | None = None
    scale: Literal["linear", "log", "sqrt"] | None = None
    decimals: int | None = None
    significantDigits: int | None = None
    tickValues: list[float] | None = None
    labelAngle: float | None = None
    labelOverflow: Literal["elide", "truncate"] | None = None
    labelMaxLength: int | None = None


class LegendEditPatch(BaseModel):
    position: Literal["right", "left", "top", "bottom", "none"] | None = None
    title: str | None = None


class ReferenceLine(BaseModel):
    axis: Literal["x", "y"]
    value: float
    label: str | None = None
    style: Literal["solid", "dashed", "dotted"] = "dashed"
    color: str = "#E15759"


class PlotEditPatch(BaseModel):
    model_config = ConfigDict(extra="allow")

    width: int | None = None
    height: int | None = None
    title: str | None = None
    subtitle: str | None = None
    caption: str | None = None
    xAxis: AxisEditPatch | None = None
    yAxis: AxisEditPatch | None = None
    legend: LegendEditPatch | None = None
    palette: list[str] | None = None
    referenceLines: list[ReferenceLine] | None = None


class CellHighlight(BaseModel):
    row: int
    col: str
    style: Literal["bold", "italic", "accent"] = "bold"


class TableEditPatch(BaseModel):
    model_config = ConfigDict(extra="allow")

    title: str | None = None
    collapsed: bool | None = None
    columnLabels: dict[str, str] | None = None
    columnOrder: list[str] | None = None
    hiddenColumns: list[str] | None = None
    decimalsOverride: dict[str, int] | None = None
    significantDigitsOverride: dict[str, int] | None = None
    exactPValuesOverride: bool | None = None
    highlights: list[CellHighlight] | None = None
    notes: str | None = None


class SectionEditPatch(BaseModel):
    title: str | None = None
    collapsed: bool | None = None
    notes: str | None = None


# ── Pure-Polars staging Arrow IPC & `jasp-table-v3` ColumnDescriptor helpers ─


def _decimal_scale_from_values(vals: Sequence[Any]) -> int:
    max_frac = 0
    for v in vals:
        if isinstance(v, decimal.Decimal) and v.is_finite():
            exp = v.as_tuple().exponent
            if isinstance(exp, int) and exp < 0:
                max_frac = max(max_frac, -exp)
    return max(6, max_frac)


def _normalize_polars_series(
    series: Any,
    *,
    name: str,
    decimal_scale: int | None = None,
) -> tuple[Any, list[str] | None, str]:
    """Normalize a Polars `Series` into a pure Arrow IPC column accepted by `data_runner`.

    Returns `(normalized_series, inferred_levels, inferred_v3_data_type)`:
    - `pl.Enum` / `pl.Categorical` extract ordered levels and cast to pure `pl.String`
      (so staging `.arrow` files carry zero Polars private `_PL_ENUM_*` / `_PL_CATEGORICAL*`
      metadata while `ColumnDescriptor` carries authoritative `levels` / `levels_blob`).
    - `pl.Decimal` normalizes precision to 38 (and optional explicit scale).
    - `pl.Datetime` / `pl.Duration` normalize to microsecond (`"us"`) precision.
    - `pl.Null` normalizes to `pl.Float64`, `pl.UInt64` to `pl.Int64`.
    """
    import polars as pl

    dtype = series.dtype
    inferred_levels: list[str] | None = None

    if isinstance(dtype, pl.Enum):
        inferred_levels = [str(c) for c in dtype.categories.to_list()]
        series = series.cast(pl.String)
        v3_dt = "dictionary"
    elif dtype == pl.Categorical:
        inferred_levels = list(
            dict.fromkeys(str(v) for v in series.drop_nulls().cast(pl.String).to_list())
        )
        series = series.cast(pl.String)
        v3_dt = "dictionary"
    elif dtype == pl.Null:
        series = series.cast(pl.Float64)
        v3_dt = "float64"
    elif dtype == pl.UInt64:
        series = series.cast(pl.Int64)
        v3_dt = "int64"
    elif hasattr(pl, "Float16") and dtype == getattr(pl, "Float16"):
        series = series.cast(pl.Float64)
        v3_dt = "float64"
    elif isinstance(dtype, pl.Decimal):
        target_scale = int(decimal_scale) if decimal_scale is not None else int(dtype.scale or 6)
        if dtype.precision != 38 or dtype.scale != target_scale:
            series = series.cast(pl.Decimal(38, target_scale))
        v3_dt = "decimal128"
    elif isinstance(dtype, pl.Datetime):
        if dtype.time_unit != "us":
            series = series.cast(pl.Datetime("us", dtype.time_zone))
        v3_dt = "timestamp"
    elif isinstance(dtype, pl.Duration):
        if dtype.time_unit != "us":
            series = series.cast(pl.Duration("us"))
        v3_dt = "duration"
    else:
        v3_dt = _infer_v3_data_type_from_polars(dtype, has_levels=False)

    return series.alias(name), inferred_levels, v3_dt


def _coerce_to_polars_series(
    values: Any,
    *,
    name: str = "value",
    decimal_scale: int | None = None,
) -> tuple[Any, list[str] | None, str]:
    """Coerce a Polars Series, NumPy array, or Python sequence into a normalized Polars Series."""
    import polars as pl

    if isinstance(values, pl.Series):
        return _normalize_polars_series(values, name=name, decimal_scale=decimal_scale)

    # NumPy ndarray or array-like
    type_mod = type(values).__module__
    if type_mod == "numpy" or hasattr(values, "__array__"):
        s = pl.Series(name, values)
        return _normalize_polars_series(s, name=name, decimal_scale=decimal_scale)

    vals = list(values)
    non_null = [v for v in vals if v is not None]
    if non_null and all(isinstance(v, decimal.Decimal) for v in non_null):
        eff_scale = int(decimal_scale) if decimal_scale is not None else _decimal_scale_from_values(non_null)
        s = pl.Series(name, vals, dtype=pl.Decimal(38, eff_scale))
    else:
        s = pl.Series(name, vals, strict=False)
    return _normalize_polars_series(s, name=name, decimal_scale=decimal_scale)


def _coerce_to_polars_dataframe(data: Any) -> Any:
    """Coerce a Polars DataFrame/LazyFrame, Pandas DataFrame, or column mapping into a Polars DataFrame."""
    import polars as pl

    df = _to_polars_frame(data)
    if df is not None:
        return df
    if isinstance(data, Mapping):
        if not data:
            return pl.DataFrame()
        cols: list[pl.Series] = []
        for k, v in data.items():
            cname = str(k)
            if isinstance(v, pl.Series):
                cols.append(v.alias(cname))
            else:
                vals = list(v) if not (type(v).__module__ == "numpy" or hasattr(v, "__array__")) else v
                if isinstance(vals, list):
                    non_null = [x for x in vals if x is not None]
                    if non_null and all(isinstance(x, decimal.Decimal) for x in non_null):
                        eff_scale = _decimal_scale_from_values(non_null)
                        cols.append(pl.Series(cname, vals, dtype=pl.Decimal(38, eff_scale)))
                    else:
                        cols.append(pl.Series(cname, vals, strict=False))
                else:
                    cols.append(pl.Series(cname, vals))
        return pl.DataFrame(cols)
    raise TypeError(
        f"Report.output_dataset expects a Polars DataFrame/LazyFrame, Pandas DataFrame, or dict; "
        f"got {type(data).__name__}"
    )


def _build_column_descriptor(
    *,
    staging_dir: Path,
    col_name: str | None,
    display_name: str,
    measure_type: MeasureType,
    series: Any,
    inferred_v3_dt: str,
    explicit_data_type: str | None = None,
    fmt: Mapping[str, Any] | None = None,
    legacy_metadata: Mapping[str, str] | None = None,
    levels: Sequence[str] | None = None,
    labels: Mapping[Any, str] | None = None,
    description: str | None = None,
    empty_values: Sequence[str] | None = None,
) -> tuple[dict[str, Any], bytes]:
    """Build a canonical `jasp-table-v3` `ColumnDescriptor` dict matching `wire::table_manifest::ColumnDescriptor`.

    Applies `INLINE_LEVELS_THRESHOLD = 256` (spilling `> 256` levels to `<staging_dir>/meta/levels_<24hex>.json`)
    and returns `(descriptor_dict, levels_blob_bytes_for_hash)`.
    """
    import polars as pl

    if measure_type not in ("scale", "ordinal", "nominal", "unstructured"):
        raise ValueError(
            f"Invalid column_type {measure_type!r}; expected 'scale', 'ordinal', 'nominal', or 'unstructured'"
        )

    raw_dt = explicit_data_type
    if raw_dt is None and legacy_metadata:
        raw_dt = legacy_metadata.get("jasp:data_type")
    if raw_dt is not None:
        eff_v3_dt = _normalize_v3_data_type(raw_dt)
        if eff_v3_dt is None:
            raise ValueError(f"Unknown data_type {raw_dt!r} on column {display_name!r}")
    elif levels is not None and inferred_v3_dt == "utf8":
        eff_v3_dt = "dictionary"
    else:
        eff_v3_dt = inferred_v3_dt

    dtype = series.dtype
    inferred_scale: int | None = None
    if isinstance(dtype, pl.Decimal) and dtype.scale is not None:
        inferred_scale = int(dtype.scale)
    inferred_tz: str | None = None
    if isinstance(dtype, pl.Datetime) and dtype.time_zone:
        inferred_tz = str(dtype.time_zone)

    fmt_dict = _normalize_column_format(
        fmt,
        legacy_metadata,
        decimal_scale=inferred_scale,
        timezone=inferred_tz,
    )

    inline_lvls: list[str] | None = None
    levels_blob_rel: str | None = None
    levels_blob_bytes = b""
    if levels is not None:
        lvls_list = [str(lv) for lv in levels]
        inline_lvls, levels_blob_rel = store_column_levels(staging_dir, lvls_list)
        if levels_blob_rel is not None:
            levels_blob_bytes = _levels_compact_json(lvls_list)

    desc: dict[str, Any] = {}
    if col_name is not None:
        desc["name"] = col_name
    desc["display_name"] = display_name
    desc["measure"] = measure_type
    desc["data_type"] = eff_v3_dt
    if fmt_dict:
        desc["format"] = fmt_dict
    if inline_lvls is not None:
        desc["levels"] = inline_lvls
    elif levels_blob_rel is not None:
        desc["levels_blob"] = levels_blob_rel
    if labels:
        desc["labels"] = {str(k): str(v) for k, v in labels.items()}
    if description:
        desc["description"] = str(description)
    if empty_values:
        desc["empty_values"] = [str(v) for v in empty_values]

    return desc, levels_blob_bytes


def _write_staging_polars_ipc(df: Any, *, output_dir: Path, rel_path: str) -> bytes:
    """Atomically write a pure Polars DataFrame as LZ4 Arrow IPC to `output_dir / rel_path`."""
    buf = io.BytesIO()
    df.write_ipc(buf, compression="lz4")
    raw = buf.getvalue()

    dst = output_dir / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
    tmp.write_bytes(raw)
    os.replace(tmp, dst)
    return raw


# ── Ergonomic Report builder with progressive streaming support ───────────────


class Report:
    """Imperative-feel builder that produces a pure neo-v2 ResultDocument and streams partial updates."""

    def __init__(self) -> None:
        self._nodes: list[ResultNode] = []
        self._index_by_id: dict[str, int] = {}
        self._diagnostics: list[Diagnostic] = []
        self._output_columns: dict[str, dict[str, Any]] = {}
        self._output_datasets: dict[str, dict[str, Any]] = {}
        self._fallback_staging_dir: Path | None = None

    def _resolve_staging_dir(self, output_dir: str | Path | None = None) -> Path:
        if output_dir is not None:
            return Path(output_dir)
        from .runtime import current_context

        ctx = current_context()
        if ctx is not None:
            if ctx.output_dir is None:
                ctx.output_dir = Path(tempfile.mkdtemp(prefix="jasp-staging-"))
            return ctx.output_dir
        if self._fallback_staging_dir is None:
            self._fallback_staging_dir = Path(tempfile.mkdtemp(prefix="jasp-staging-"))
        return self._fallback_staging_dir

    @staticmethod
    def _sanitize_node(node: ResultNode) -> ResultNode:
        """Ensure structural `node.id`, `TableNode.footnotes[i].id`, and nested SectionNode children
        never retain raw D11 hex tokens."""
        updates: dict[str, Any] = {}
        clean_id = slug_node_id(node.id)
        if clean_id != node.id:
            updates["id"] = clean_id
        if isinstance(node, TableNode) and node.footnotes:
            clean_fns = [
                fn.model_copy(update={"id": slug_node_id(fn.id)}) if slug_node_id(fn.id) != fn.id else fn
                for fn in node.footnotes
            ]
            if any(f2 is not f1 for f1, f2 in zip(node.footnotes, clean_fns)):
                updates["footnotes"] = clean_fns
        if isinstance(node, SectionNode) and node.children:
            clean_children = [Report._sanitize_node(c) for c in node.children]
            if any(c2 is not c1 for c1, c2 in zip(node.children, clean_children)):
                updates["children"] = clean_children
        return node.model_copy(update=updates) if updates else node

    def _upsert(self, node: ResultNode, *, emit: bool = True) -> ResultNode:
        node = self._sanitize_node(node)
        idx = self._index_by_id.get(node.id)
        if idx is not None:
            self._nodes[idx] = node
        else:
            self._index_by_id[node.id] = len(self._nodes)
            self._nodes.append(node)
        if emit:
            self._emit_partial()
        return node

    def _emit_partial(self) -> None:
        from .runtime import emit_partial_document

        emit_partial_document(self.to_document(status="running"))

    def pending(
        self,
        id: str,
        title: str | None = None,
        *,
        node_type: Literal["table", "plot", "section", "text"] = "plot",
    ) -> ResultNode:
        """Declare a skeleton placeholder before slow computation finishes."""
        node: ResultNode
        if node_type == "table":
            node = TableNode(id=id, title=title, status="pending")
        elif node_type == "section":
            node = SectionNode(id=id, title=title, status="pending")
        elif node_type == "text":
            node = TextNode(id=id, title=title, status="pending")
        else:
            node = VegaLitePlotNode(id=id, title=title, status="pending")
        return self._upsert(node)

    def table(
        self,
        id: str,
        title: str,
        *,
        columns: list[TableColumn | dict[str, Any]],
        rows: list[dict[str, Any]] | None = None,
        rows_ref: str | None = None,
        footnotes: Sequence[Footnote | Mapping[str, Any] | str | None] | None = None,
        export: Mapping[str, Any] | None = None,
    ) -> TableNode:
        cols = [c if isinstance(c, TableColumn) else TableColumn.model_validate(c) for c in columns]
        norm_rows = (
            [{k: _normalize_cell(v) for k, v in r.items()} for r in rows]
            if rows is not None
            else None
        )
        fns = make_footnotes(footnotes, prefix=f"{id}_fn")
        node = TableNode(
            id=id,
            title=title,
            status="complete",
            columns=cols,
            rows=norm_rows,
            rowsRef=rows_ref,
            footnotes=fns,
            export=_sanitize_export(export),
        )
        return self._upsert(node)  # type: ignore[return-value]

    def plot(
        self,
        id: str,
        title: str,
        spec_or_chart: dict[str, Any] | Any,
        *,
        caption: str | None = None,
        width: int = 480,
        height: int = 320,
        data_ref: str | None = None,
        output_dir: str | Path | None = None,
        export: Mapping[str, Any] | None = None,
    ) -> VegaLitePlotNode:
        """Add a Vega-Lite plot (accepts either a raw Vega-Lite dict or an Altair Chart).

        When running inside an analysis with an `output_dir`, large Altair DataFrames
        (`> ARROW_SIDECAR_MIN_ROWS`) are automatically written to uncompressed `.arrow`
        sidecar files in `output_dir` and referenced via `format: {type: "arrow"}` so the
        wire JSON stays tiny and Desktop's GUI thread never serializes raw plot points.
        """
        clean_id = slug_node_id(id)
        sanitized_export = _sanitize_export(export)
        if isinstance(spec_or_chart, VegaLitePlotNode):
            node = (
                spec_or_chart.model_copy(update={"export": sanitized_export})
                if sanitized_export is not None
                else spec_or_chart
            )
        else:
            row_count: int | None = None
            selectable: bool | None = None
            if hasattr(spec_or_chart, "to_dict") and callable(spec_or_chart.to_dict):
                resolved_out: Path | None = Path(output_dir) if output_dir else None
                if resolved_out is None:
                    from .runtime import current_context

                    ctx = current_context()
                    if ctx is not None and ctx.output_dir is not None:
                        resolved_out = ctx.output_dir
                chart_to_emit, total_rows, has_row_id, ext_urls = _externalize_altair_chart(
                    spec_or_chart,
                    plot_id=clean_id,
                    output_dir=resolved_out,
                    min_rows=_arrow_sidecar_threshold(),
                )
                spec = _chart_to_vegalite_spec(chart_to_emit)
                _stamp_arrow_format(spec, ext_urls)
                if total_rows > 0:
                    row_count = total_rows
                    selectable = has_row_id
            elif isinstance(spec_or_chart, dict):
                spec = spec_or_chart
            else:
                raise TypeError(
                    "Report.plot expects a Vega-Lite dict or an Altair Chart with .to_dict()"
                )
            node = VegaLitePlotNode(
                id=clean_id,
                title=title,
                caption=caption,
                status="complete",
                defaultWidth=width,
                defaultHeight=height,
                spec=spec,
                dataRef=data_ref,
                rowCount=row_count,
                selectable=selectable,
                export=sanitized_export,
            )
        return self._upsert(node)  # type: ignore[return-value]

    def custom_plot(
        self,
        id: str,
        title: str,
        *,
        asset: str | None = None,
        recipe: str | Callable[..., Any] | PlotRecipeDefinition | None = None,
        args: Mapping[str, Any] | None = None,
        data: Mapping[str, Any] | None = None,
        format: str | None = None,
        resizable: bool | None = None,
        lock_aspect_ratio: bool | None = None,
        recipe_key: str | None = None,
        editable: bool | None = None,
        caption: str | None = None,
        width: int = 480,
        height: int = 320,
        dpi: int | None = None,
        output_dir: str | Path | None = None,
        export: Mapping[str, Any] | None = None,
    ) -> CustomPlotNode:
        """Add a generalized custom plot node (`format`: `'svg'`, `'png'`, or future viewer kind).

        Preferred usage (declarative recipe, zero closures):
            `report.custom_plot("sem", "Path Diagram", recipe="sem_path", args={...}, data={"df": df})`
        Or static pre-rendered asset fallback:
            `report.custom_plot("logo", "Diagram", asset="plots/foo.svg", format="svg")`
        """
        recipe_spec: CustomPlotRecipeSpec | None = None
        resolved_fmt: str
        resolved_asset: str
        resolved_dpi: int | None = int(dpi) if dpi is not None else None
        resolved_key = recipe_key

        if recipe is not None:
            if isinstance(recipe, PlotRecipeDefinition):
                defn = recipe
            elif callable(recipe):
                defn = getattr(recipe, "__jasp_plot_recipe__", None)
                if not isinstance(defn, PlotRecipeDefinition):
                    raise TypeError(
                        "Callable passed to `recipe=` must be decorated with `@jasp.plot_recipe(...)`."
                    )
            else:
                defn = get_registered_plot_recipe(str(recipe))
                if defn is None:
                    raise KeyError(
                        f"Plot recipe '{recipe}' is not registered (decorate it with @jasp.plot_recipe('{recipe}'))."
                    )
            out_dir = self._resolve_staging_dir(output_dir)
            resolved_fmt, resolved_asset, resolved_dpi, recipe_spec = persist_and_render_initial_recipe(
                defn,
                output_dir=out_dir,
                args=args,
                data=data,
                format_override=format,
                width=width,
                height=height,
                dpi=dpi,
                resizable=resizable,
                lock_aspect_ratio=lock_aspect_ratio,
            )
            resolved_key = recipe_spec.key
            eff_editable = True if editable is None else bool(editable)
        else:
            if not asset:
                raise ValueError("report.custom_plot() requires either `recipe=` or `asset=`.")
            resolved_asset = str(asset)
            if format:
                resolved_fmt = str(format).strip().lower()
            else:
                resolved_fmt = "png" if resolved_asset.lower().endswith(".png") else "svg"
            eff_editable = bool(editable)

        node = CustomPlotNode(
            id=id,
            title=title,
            caption=caption,
            status="complete",
            format=resolved_fmt,
            defaultWidth=int(width),
            defaultHeight=int(height),
            defaultDpi=resolved_dpi,
            asset=resolved_asset,
            recipe=recipe_spec,
            recipeKey=resolved_key,
            editable=eff_editable,
            export=_sanitize_export(export),
        )
        return self._upsert(node)  # type: ignore[return-value]

    def text(
        self,
        id: str,
        content: str,
        *,
        title: str | None = None,
        fmt: Literal["markdown", "plain"] = "markdown",
        export: Mapping[str, Any] | None = None,
    ) -> TextNode:
        node = TextNode(
            id=id,
            title=title,
            format=fmt,
            content=content,
            export=_sanitize_export(export),
        )
        return self._upsert(node)  # type: ignore[return-value]

    def callout(
        self,
        id: str,
        content: str,
        *,
        level: Literal["info", "warning", "error"] = "info",
        title: str | None = None,
        limit_info: LimitExceededInfo | None = None,
        export: Mapping[str, Any] | None = None,
    ) -> CalloutNode:
        node = CalloutNode(
            id=id,
            title=title,
            level=level,
            content=content,
            limitInfo=limit_info,
            export=_sanitize_export(export),
        )
        return self._upsert(node)  # type: ignore[return-value]

    @contextmanager
    def optional(
        self,
        id: str,
        *,
        title: str | None = None,
    ) -> Iterator[None]:
        """Run an optional report section, turning any `StepLimitExceeded` into an inline warning card.

        Lets expensive or visually crowded sections (e.g. raincloud/scatter/QQ plots, normality tests,
        large post-hoc tables) skip cleanly with an inline "Run anyway" card while the rest of the
        analysis still completes normally.
        """
        from .runtime import StepLimitExceeded

        try:
            yield
        except StepLimitExceeded as exc:
            self.callout(
                id,
                exc.message,
                level="warning",
                title=title or exc.title,
                limit_info=exc.to_limit_info(),
            )

    def code(
        self,
        id: str,
        content: str,
        *,
        language: Literal["python", "r"] = "python",
        title: str | None = None,
        export: Mapping[str, Any] | None = None,
    ) -> CodeNode:
        node = CodeNode(
            id=id,
            title=title,
            language=language,
            content=content,
            export=_sanitize_export(export),
        )
        return self._upsert(node)  # type: ignore[return-value]

    def section(
        self,
        id: str,
        title: str,
        children: list[ResultNode],
        *,
        collapsed_by_default: bool = False,
        export: Mapping[str, Any] | None = None,
    ) -> SectionNode:
        node = SectionNode(
            id=id,
            title=title,
            collapsedByDefault=collapsed_by_default,
            children=children,
            export=_sanitize_export(export),
        )
        return self._upsert(node)  # type: ignore[return-value]

    def data(
        self,
        id: str,
        data: Mapping[str, Any] | None = None,
        *,
        title: str | None = None,
        data_ref: str | None = None,
        df: pl.DataFrame | pl.LazyFrame | None = None,
        output_dir: str | Path | None = None,
        export: Mapping[str, Any] | None = None,
    ) -> DataNode:
        """Emit a standalone invisible `DataNode` (`type: "data"`) for machine-readable results.

        Keep `data` compact (scalars, structured dicts, short vectors). For large tables,
        matrices, or posterior draws, pass `df=` to write an LZ4 Arrow IPC Feather sidecar
        in the report's output/staging directory and set `dataRef` automatically.
        """
        clean_id = slug_node_id(id)
        sanitized_data = (
            {str(k): _sanitize_json_tree(v) for k, v in data.items()}
            if data is not None
            else {}
        )
        resolved_ref = data_ref
        if resolved_ref is None and df is not None:
            staging_dir = self._resolve_staging_dir(output_dir)
            resolved_ref = _write_data_arrow_sidecar(
                df,
                output_dir=staging_dir,
                node_id=clean_id,
            )
        node = DataNode(
            id=clean_id,
            title=title,
            status="complete",
            data=sanitized_data,
            dataRef=resolved_ref,
            export=_sanitize_export(export),
        )
        return self._upsert(node)  # type: ignore[return-value]

    def diagnose(
        self,
        level: Literal["info", "warning", "error"],
        code: str,
        message: str,
    ) -> None:
        self._diagnostics.append(Diagnostic(level=level, code=code, message=message))

    def output_column(
        self,
        key: str,
        *,
        name: str,
        values: Any,
        target: Any = None,
        column_type: MeasureType = "scale",
        data_type: str | None = None,
        format: Mapping[str, Any] | None = None,
        row_ids: Any = None,
        levels: Sequence[str] | None = None,
        labels: Mapping[Any, str] | None = None,
        description: str | None = None,
        empty_values: Sequence[str] | None = None,
        metadata: Mapping[str, str] | None = None,
        on_collision: CollisionPolicy = "disambiguate",
        commit: OutputCommitMode = "auto",
        show_card: bool = True,
        card_id: str | None = None,
        title: str | None = None,
        output_dir: str | Path | None = None,
    ) -> ColumnOutputNode | None:
        """Declare an analysis-linked column to attach to an existing dataset atomically on completion.

        Writes a pure Polars Arrow IPC file (`_outputs/col_<key>.arrow`) and attaches a structured
        `jasp-table-v3` `ColumnDescriptor` (with `INLINE_LEVELS_THRESHOLD = 256` spill to
        `meta/levels_<24hex>.json`) to the output spec.
        """
        import blake3
        import polars as pl

        if not key or not key.strip():
            raise ValueError("output_column: 'key' must be a non-empty string")
        if not name or not name.strip():
            raise ValueError("output_column: 'name' must be a non-empty string")
        if on_collision not in ("disambiguate", "error"):
            raise ValueError(
                f"output_column: invalid on_collision {on_collision!r}; expected 'disambiguate' or 'error'"
            )
        if commit not in ("auto", "manual"):
            raise ValueError(
                f"output_column: invalid commit {commit!r}; expected 'auto' or 'manual'"
            )

        from .data import Dataset, DatasetView
        from .runtime import current_context, decode

        name = decode(name)
        if description is not None:
            description = decode(description)
        if title is not None:
            title = decode(title)

        ctx = current_context()
        target_obj = target
        if target_obj is None and ctx is not None:
            target_obj = ctx.dataset
        if target_obj is None:
            raise ValueError(
                "output_column: no target dataset available (pass target=Dataset or run on a dataset-bound analysis)"
            )

        target_dataset_id: str
        target_base_rows: int | None = None
        target_view_rows: int | None = None
        target_base_row_path: str | None = None
        target_expected_row_rev: int | None = None

        if isinstance(target_obj, str) and ctx is not None and target_obj in ctx.datasets:
            target_obj = ctx.datasets[target_obj]

        if isinstance(target_obj, (Dataset, DatasetView)):
            target_dataset_id = target_obj.dataset_id
            target_base_rows = target_obj.base_rows
            target_view_rows = target_obj.num_rows
            target_base_row_path = target_obj.base_row_path
            target_expected_row_rev = target_obj.base_row_rev
        elif isinstance(target_obj, str) and target_obj.strip():
            target_dataset_id = target_obj.strip()
        else:
            raise TypeError(
                f"output_column: target must be Dataset, DatasetView, or dataset_id str (got {type(target_obj).__name__})"
            )

        explicit_dec_scale: int | None = None
        if format and "decimal_scale" in format and format["decimal_scale"] is not None:
            explicit_dec_scale = int(format["decimal_scale"])
        elif metadata and "jasp:decimal_scale" in metadata:
            try:
                explicit_dec_scale = int(metadata["jasp:decimal_scale"])
            except ValueError:
                pass

        staging_col = "value"
        val_series, inferred_levels, inferred_v3_dt = _coerce_to_polars_series(
            values,
            name=staging_col,
            decimal_scale=explicit_dec_scale,
        )
        eff_levels = levels if levels is not None else inferred_levels

        row_id_col: str | None = None
        base_row_path_spec: str | None = None

        if row_ids is not None:
            rid_series, _, _ = _coerce_to_polars_series(row_ids, name="__row_id")
            if rid_series.len() != val_series.len():
                raise ValueError(
                    f"output_column('{key}'): len(row_ids) ({rid_series.len()}) != len(values) ({val_series.len()})"
                )
            rid_series = rid_series.cast(pl.Int32).alias("__row_id")
            row_id_col = "__row_id"
            staging_df = pl.DataFrame([rid_series, val_series])
        else:
            if (
                target_base_row_path is not None
                and target_view_rows is not None
                and target_base_rows is not None
                and target_view_rows != target_base_rows
                and val_series.len() == target_view_rows
            ):
                base_row_path_spec = target_base_row_path
            elif target_base_rows is not None and val_series.len() != target_base_rows:
                if target_base_row_path is not None and val_series.len() == target_view_rows:
                    base_row_path_spec = target_base_row_path
                else:
                    raise ValueError(
                        f"output_column('{key}'): length {val_series.len()} does not match base dataset row count "
                        f"{target_base_rows} (pass row_ids=df['__row_id'] for sparse/filtered outputs)"
                    )
            staging_df = pl.DataFrame([val_series])

        staging_dir = self._resolve_staging_dir(output_dir)
        col_descriptor, levels_blob_bytes = _build_column_descriptor(
            staging_dir=staging_dir,
            col_name=None,
            display_name=name,
            measure_type=column_type,
            series=val_series,
            inferred_v3_dt=inferred_v3_dt,
            explicit_data_type=data_type,
            fmt=format,
            legacy_metadata=metadata,
            levels=eff_levels,
            labels=labels,
            description=description,
            empty_values=empty_values,
        )

        safe_key = _SAFE_PLOT_ID_RE.sub("_", slug_node_id(key)).strip("_")[:48] or "col"
        rel_path = f"_outputs/col_{safe_key}.arrow"
        raw_bytes = _write_staging_polars_ipc(staging_df, output_dir=staging_dir, rel_path=rel_path)

        desc_canon = json.dumps(
            col_descriptor, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")

        h = blake3.blake3(b"jasp-col-out-v3\x00")
        h.update(target_dataset_id.encode("utf-8"))
        h.update(b"\x00")
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update((row_id_col or "").encode("utf-8"))
        h.update(b"\x00")
        h.update((base_row_path_spec or "").encode("utf-8"))
        h.update(b"\x00")
        h.update(on_collision.encode("utf-8"))
        h.update(b"\x00")
        h.update(desc_canon)
        h.update(b"\x00")
        h.update(levels_blob_bytes)
        h.update(b"\x00")
        h.update(raw_bytes)
        content_hash = h.hexdigest()

        spec: dict[str, Any] = {
            "output_key": key,
            "target_dataset_id": target_dataset_id,
            "display_name": name,
            "staging_path": rel_path,
            "staging_column": staging_col,
            "on_collision": on_collision,
            "commit": commit,
            "content_hash": content_hash,
            "column": col_descriptor,
        }
        if row_id_col is not None:
            spec["row_id_column"] = row_id_col
        if base_row_path_spec is not None:
            spec["base_row_path"] = base_row_path_spec
        if target_expected_row_rev is not None:
            spec["expected_row_rev"] = target_expected_row_rev
        self._output_columns[key] = spec

        if not show_card:
            return None

        non_null = val_series.len() - int(val_series.null_count())
        total_rows = target_base_rows if target_base_rows is not None else val_series.len()
        node = ColumnOutputNode(
            id=card_id or f"output_column/{key}",
            title=title or name,
            status="complete",
            outputKey=key,
            columnName=name,
            targetDatasetId=target_dataset_id,
            measureType=column_type,
            description=description,
            nonNullCount=non_null,
            totalRows=total_rows,
        )
        return self._upsert(node)  # type: ignore[return-value]

    def output_columns(
        self,
        columns: Any,
        *,
        key_prefix: str = "",
        target: Any = None,
        row_ids: Any = None,
        column_types: Mapping[str, MeasureType] | None = None,
        column_data_types: Mapping[str, str] | None = None,
        column_formats: Mapping[str, Mapping[str, Any]] | None = None,
        column_metadata: Mapping[str, Mapping[str, str]] | None = None,
        levels: Mapping[str, Sequence[str]] | None = None,
        labels: Mapping[str, Mapping[Any, str]] | None = None,
        descriptions: Mapping[str, str] | None = None,
        empty_values: Mapping[str, Sequence[str]] | None = None,
        on_collision: CollisionPolicy = "disambiguate",
        commit: OutputCommitMode = "auto",
        show_card: bool = True,
        output_dir: str | Path | None = None,
    ) -> list[ColumnOutputNode]:
        """Convenience wrapper around `output_column()` for attaching multiple columns at once.

        Accepts a `polars.DataFrame`, `polars.LazyFrame`, `pandas.DataFrame`, or `dict[name, values]`.
        """
        items: list[tuple[str, Any]] = []
        df = _to_polars_frame(columns)
        if df is not None:
            items = [(name, df.get_column(name)) for name in df.columns]
        elif isinstance(columns, Mapping):
            items = [(str(k), v) for k, v in columns.items()]
        else:
            raise TypeError(
                f"output_columns expects a Polars DataFrame/LazyFrame or Mapping; got {type(columns).__name__}"
            )

        emitted: list[ColumnOutputNode] = []
        for col_name, vals in items:
            out_key = f"{key_prefix}{col_name}" if key_prefix else col_name
            series_tmp, inf_lvls, inf_v3_dt = _coerce_to_polars_series(vals, name=col_name)
            eff_lvls = levels.get(col_name) if (levels is not None and col_name in levels) else inf_lvls
            ctype: MeasureType = (
                column_types[col_name]
                if (column_types is not None and col_name in column_types)
                else _default_measure_for_v3_data_type(inf_v3_dt)  # type: ignore[assignment]
            )
            node = self.output_column(
                out_key,
                name=col_name,
                values=series_tmp,
                target=target,
                column_type=ctype,
                data_type=column_data_types.get(col_name) if column_data_types else None,
                format=column_formats.get(col_name) if column_formats else None,
                metadata=column_metadata.get(col_name) if column_metadata else None,
                row_ids=row_ids,
                levels=eff_lvls,
                labels=labels.get(col_name) if labels else None,
                description=descriptions.get(col_name) if descriptions else None,
                empty_values=empty_values.get(col_name) if empty_values else None,
                on_collision=on_collision,
                commit=commit,
                show_card=show_card,
                output_dir=output_dir,
            )
            if node is not None:
                emitted.append(node)
        return emitted

    def output_dataset(
        self,
        key: str,
        *,
        title: str,
        data: Any,
        description: str | None = None,
        column_types: Mapping[str, MeasureType] | None = None,
        column_data_types: Mapping[str, str] | None = None,
        column_formats: Mapping[str, Mapping[str, Any]] | None = None,
        levels: Mapping[str, Sequence[str]] | None = None,
        labels: Mapping[str, Mapping[Any, str]] | None = None,
        column_descriptions: Mapping[str, str] | None = None,
        empty_values: Mapping[str, Sequence[str]] | None = None,
        column_metadata: Mapping[str, Mapping[str, str]] | None = None,
        commit: OutputCommitMode = "auto",
        show_card: bool = True,
        preview_rows: int = 5,
        preview_cols: int = 6,
        card_id: str | None = None,
        output_dir: str | Path | None = None,
    ) -> DatasetOutputNode | None:
        """Declare a full generated dataset to create or replace in-place as a live workspace tab.

        Writes a pure Polars Arrow IPC file (`_outputs/ds_<key>.arrow`) and attaches structured
        `jasp-table-v3` `ColumnDescriptor` entries (`columns: [...]`) to the output spec.
        """
        import blake3
        import polars as pl

        if not key or not key.strip():
            raise ValueError("output_dataset: 'key' must be a non-empty string")
        if not title or not title.strip():
            raise ValueError("output_dataset: 'title' must be a non-empty string")
        if commit not in ("auto", "manual"):
            raise ValueError(
                f"output_dataset: invalid commit {commit!r}; expected 'auto' or 'manual'"
            )

        from .runtime import decode

        title = decode(title)
        if description is not None:
            description = decode(description)

        raw_df = _coerce_to_polars_dataframe(data)
        staging_dir = self._resolve_staging_dir(output_dir)

        norm_series: list[pl.Series] = []
        col_names: list[str] = []
        col_descriptors: list[dict[str, Any]] = []
        levels_blob_chunks: list[bytes] = []

        for col_name in raw_df.columns:
            col_fmt = column_formats.get(col_name) if column_formats else None
            col_leg = column_metadata.get(col_name) if column_metadata else None
            explicit_scale: int | None = None
            if col_fmt and "decimal_scale" in col_fmt and col_fmt["decimal_scale"] is not None:
                explicit_scale = int(col_fmt["decimal_scale"])
            elif col_leg and "jasp:decimal_scale" in col_leg:
                try:
                    explicit_scale = int(col_leg["jasp:decimal_scale"])
                except ValueError:
                    pass

            series, inferred_levels, inferred_v3_dt = _normalize_polars_series(
                raw_df.get_column(col_name),
                name=col_name,
                decimal_scale=explicit_scale,
            )
            eff_levels = (
                levels[col_name]
                if (levels is not None and col_name in levels)
                else inferred_levels
            )
            ctype: MeasureType = (
                column_types[col_name]
                if (column_types is not None and col_name in column_types)
                else _default_measure_for_v3_data_type(inferred_v3_dt)  # type: ignore[assignment]
            )
            disp_name = (
                decode(col_leg["jasp:display_name"])
                if (col_leg and col_leg.get("jasp:display_name"))
                else decode(col_name)
            )
            col_desc_text = (
                decode(column_descriptions[col_name])
                if (column_descriptions and col_name in column_descriptions)
                else None
            )
            descriptor, lb_bytes = _build_column_descriptor(
                staging_dir=staging_dir,
                col_name=col_name,
                display_name=disp_name,
                measure_type=ctype,
                series=series,
                inferred_v3_dt=inferred_v3_dt,
                explicit_data_type=column_data_types.get(col_name) if column_data_types else None,
                fmt=col_fmt,
                legacy_metadata=col_leg,
                levels=eff_levels,
                labels=labels.get(col_name) if labels else None,
                description=col_desc_text,
                empty_values=empty_values.get(col_name) if empty_values else None,
            )
            norm_series.append(series)
            col_names.append(col_name)
            col_descriptors.append(descriptor)
            levels_blob_chunks.append(lb_bytes)

        norm_df = pl.DataFrame(norm_series) if norm_series else pl.DataFrame()
        safe_key = _SAFE_PLOT_ID_RE.sub("_", slug_node_id(key)).strip("_")[:48] or "dataset"
        rel_path = f"_outputs/ds_{safe_key}.arrow"
        raw_bytes = _write_staging_polars_ipc(norm_df, output_dir=staging_dir, rel_path=rel_path)

        descs_canon = json.dumps(
            col_descriptors, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")

        h = blake3.blake3(b"jasp-ds-out-v3\x00")
        h.update(title.encode("utf-8"))
        h.update(b"\x00")
        h.update((description or "").encode("utf-8"))
        h.update(b"\x00")
        h.update(descs_canon)
        for lb in levels_blob_chunks:
            h.update(b"\x00")
            h.update(lb)
        h.update(b"\x00")
        h.update(raw_bytes)
        content_hash = h.hexdigest()

        spec: dict[str, Any] = {
            "output_key": key,
            "title": title,
            "staging_path": rel_path,
            "commit": commit,
            "content_hash": content_hash,
            "columns": col_descriptors,
        }
        if description is not None:
            spec["description"] = description
        self._output_datasets[key] = spec

        if not show_card:
            return None

        preview: OutputPreviewTable | None = None
        if preview_rows > 0 and preview_cols > 0 and norm_df.width > 0 and norm_df.height > 0:
            p_cols = col_names[:preview_cols]
            p_slice = norm_df.select(p_cols).head(min(preview_rows, norm_df.height))
            p_col_lists = [p_slice.get_column(c).to_list() for c in p_cols]
            p_rows = [
                [_normalize_cell(p_col_lists[c][r]) for c in range(len(p_cols))]
                for r in range(p_slice.height)
            ]
            preview = OutputPreviewTable(columns=p_cols, rows=p_rows)

        node = DatasetOutputNode(
            id=card_id or f"output_dataset/{key}",
            title=title,
            status="complete",
            outputKey=key,
            description=description,
            rows=int(norm_df.height),
            cols=int(norm_df.width),
            columnNames=col_names,
            preview=preview,
        )
        return self._upsert(node)  # type: ignore[return-value]

    def has_data_outputs(self) -> bool:
        return bool(self._output_columns or self._output_datasets)

    def data_outputs(self) -> dict[str, Any] | None:
        """Return the wire-shaped `AnalysisDataOutputs` dict, or `None` if no outputs were declared."""
        if not self._output_columns and not self._output_datasets:
            return None
        return {
            "columns": list(self._output_columns.values()),
            "datasets": list(self._output_datasets.values()),
        }

    def to_document(self, *, status: NodeStatus = "complete") -> ResultDocument:
        return ResultDocument(
            schemaVersion="neo-v2",
            status=status,
            nodes=list(self._nodes),
            diagnostics=list(self._diagnostics),
        )

    def to_json(self, *, status: NodeStatus = "complete") -> str:
        return self.to_document(status=status).model_dump_json()
