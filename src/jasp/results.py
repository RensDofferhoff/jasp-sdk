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
from typing import Annotated, Any, Callable, Iterator, Literal, Mapping, Sequence, Union

from pydantic import AliasChoices, BaseModel, ConfigDict, Discriminator, Field, Tag

from .custom_plots import (
    CustomPlotRecipeSpec,
    PlotRecipeDefinition,
    get_registered_plot_recipe,
    persist_and_render_initial_recipe,
)
from .data import ColumnMeta, slug_node_id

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
MeasureType = Literal["scale", "ordinal", "nominal"]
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
    """Convert a Polars DataFrame, PyArrow Table, or Pandas DataFrame to Polars (zero-copy when possible)."""
    if obj is None:
        return None
    pl_mod = sys.modules.get("polars")
    if pl_mod is not None and isinstance(obj, pl_mod.DataFrame):
        return obj
    pa_mod = sys.modules.get("pyarrow")
    if pa_mod is not None and isinstance(obj, pa_mod.Table):
        import polars as pl
        return pl.from_arrow(obj)
    pd_mod = sys.modules.get("pandas")
    if pd_mod is not None and isinstance(obj, pd_mod.DataFrame):
        import polars as pl
        return pl.from_pandas(obj)
    return None


def _write_arrow_sidecar(df: Any, *, output_dir: Path, prefix: str) -> str:
    """Write a Polars DataFrame as uncompressed Arrow IPC in `output_dir` and return its relative filename."""
    import blake3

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


class TableNode(BaseModel):
    type: Literal["table"] = "table"
    id: str
    title: str | None = None
    status: NodeStatus = "complete"
    error: NodeError | None = None
    columns: list[TableColumn] = Field(default_factory=list)
    rows: list[dict[str, Any]] | None = None
    rowsRef: str | None = None
    footnotes: list[Footnote] = Field(default_factory=list)


class VegaLitePlotNode(BaseModel):
    type: Literal["plot"] = "plot"
    kind: Literal["vega_lite"] = "vega_lite"
    id: str
    title: str | None = None
    caption: str | None = None
    status: NodeStatus = "complete"
    error: NodeError | None = None
    defaultWidth: int = 480
    defaultHeight: int = 320
    spec: dict[str, Any] = Field(default_factory=dict)
    dataRef: str | None = None
    rowCount: int | None = None
    selectable: bool | None = None


class CustomPlotNode(BaseModel):
    type: Literal["plot"] = "plot"
    kind: Literal["custom"] = "custom"
    id: str
    title: str | None = None
    caption: str | None = None
    status: NodeStatus = "complete"
    error: NodeError | None = None
    format: str = "svg"
    defaultWidth: int = 480
    defaultHeight: int = 320
    defaultDpi: int | None = None
    asset: str
    recipe: CustomPlotRecipeSpec | None = None
    recipeKey: str | None = None
    editable: bool = False


PlotNode = Annotated[Union[VegaLitePlotNode, CustomPlotNode], Field(discriminator="kind")]


class TextNode(BaseModel):
    type: Literal["text"] = "text"
    id: str
    title: str | None = None
    status: NodeStatus = "complete"
    error: NodeError | None = None
    format: Literal["markdown", "plain"] = "markdown"
    content: str = ""


class LimitExceededInfo(BaseModel):
    """Structured metadata attached to a warning callout emitted when a step limit trips."""

    stepId: str
    metric: str
    actual: int
    limit: int
    overridable: bool = True


class CalloutNode(BaseModel):
    type: Literal["callout"] = "callout"
    id: str
    title: str | None = None
    status: NodeStatus = "complete"
    error: NodeError | None = None
    level: Literal["info", "warning", "error"] = "info"
    content: str = ""
    limitInfo: LimitExceededInfo | None = None


class CodeNode(BaseModel):
    type: Literal["code"] = "code"
    id: str
    title: str | None = None
    status: NodeStatus = "complete"
    error: NodeError | None = None
    language: Literal["python", "r"] = "python"
    content: str = ""


class ArtifactNode(BaseModel):
    type: Literal["artifact"] = "artifact"
    id: str
    title: str | None = None
    status: NodeStatus = "complete"
    error: NodeError | None = None
    label: str
    asset: str
    mimeType: str
    bytes: int


class OutputPreviewTable(BaseModel):
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)


class DatasetOutputNode(BaseModel):
    type: Literal["dataset_output"] = "dataset_output"
    id: str
    title: str | None = None
    status: NodeStatus = "complete"
    error: NodeError | None = None
    outputKey: str
    description: str | None = None
    rows: int = 0
    cols: int = 0
    columnNames: list[str] = Field(default_factory=list)
    preview: OutputPreviewTable | None = None


class ColumnOutputNode(BaseModel):
    type: Literal["column_output"] = "column_output"
    id: str
    title: str | None = None
    status: NodeStatus = "complete"
    error: NodeError | None = None
    outputKey: str
    columnName: str
    targetDatasetId: str | None = None
    measureType: MeasureType = "scale"
    description: str | None = None
    nonNullCount: int | None = None
    totalRows: int | None = None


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


class SectionNode(BaseModel):
    type: Literal["section"] = "section"
    id: str
    title: str | None = None
    status: NodeStatus = "complete"
    error: NodeError | None = None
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


# ── Staging Arrow IPC helpers for declarative analysis data outputs ──────────


def _normalize_arrow_array(arr: Any) -> tuple[Any, list[str] | None]:
    """Normalize a PyArrow Array/ChunkedArray to standard Arrow IPC types accepted by `data_runner`.

    Polars 1.x `.to_arrow()` produces `pa.string_view()` / `pa.large_string()` / dictionary
    arrays; normalize string views and large strings to `pa.utf8()` so Rust `arrow-rs` and
    `jasp_arrow_meta` ingest them uniformly. Returns `(pa.Array, inferred_levels)`.
    """
    import pyarrow as pa

    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()

    inferred_levels: list[str] | None = None
    t = arr.type
    if pa.types.is_dictionary(t):
        dict_vals = arr.dictionary
        if pa.types.is_string_view(dict_vals.type) or pa.types.is_large_string(dict_vals.type):
            dict_vals = dict_vals.cast(pa.utf8())
        if pa.types.is_string(dict_vals.type):
            inferred_levels = [str(v) for v in dict_vals.to_pylist() if v is not None]
        arr = arr.cast(pa.utf8())
    elif pa.types.is_string_view(t) or pa.types.is_large_string(t):
        arr = arr.cast(pa.utf8())
    elif pa.types.is_float16(t):
        arr = arr.cast(pa.float64())
    elif pa.types.is_uint64(t):
        arr = arr.cast(pa.int64())
    elif pa.types.is_null(t):
        arr = pa.nulls(len(arr), type=pa.float64())
    return arr, inferred_levels


def _coerce_to_arrow_array(values: Any) -> tuple[Any, list[str] | None]:
    """Coerce a Polars Series, PyArrow Array, NumPy array, or Python sequence into a normalized PyArrow Array."""
    import pyarrow as pa

    pl_mod = sys.modules.get("polars")
    if pl_mod is not None and isinstance(values, pl_mod.Series):
        arr = values.to_arrow()
    elif isinstance(values, (pa.Array, pa.ChunkedArray)):
        arr = values
    elif hasattr(values, "__arrow_array__"):
        arr = pa.array(values)
    else:
        arr = pa.array(list(values))
    return _normalize_arrow_array(arr)


def _infer_measure_type(pa_type: Any) -> MeasureType:
    import pyarrow as pa

    if (
        pa.types.is_floating(pa_type)
        or pa.types.is_integer(pa_type)
        or pa.types.is_decimal(pa_type)
        or pa.types.is_date(pa_type)
        or pa.types.is_timestamp(pa_type)
        or pa.types.is_time(pa_type)
        or pa.types.is_duration(pa_type)
    ):
        return "scale"
    return "nominal"


def _build_jasp_field_metadata(
    *,
    measure_type: MeasureType,
    levels: Sequence[str] | None = None,
    labels: Mapping[Any, str] | None = None,
    description: str | None = None,
    empty_values: Sequence[str] | None = None,
    extra_metadata: Mapping[str, str] | None = None,
) -> dict[bytes, bytes]:
    if measure_type not in ("scale", "ordinal", "nominal"):
        raise ValueError(
            f"Invalid column_type {measure_type!r}; expected 'scale', 'ordinal', or 'nominal'"
        )
    meta: dict[bytes, bytes] = {}
    if extra_metadata:
        for k, v in extra_metadata.items():
            if isinstance(k, str) and isinstance(v, str) and k:
                meta[k.encode("utf-8")] = v.encode("utf-8")
    meta[b"jasp:type"] = measure_type.encode("utf-8")
    if levels is not None:
        meta[b"jasp:levels"] = json.dumps([str(lv) for lv in levels]).encode("utf-8")
    if labels is not None:
        meta[b"jasp:labels"] = json.dumps({str(k): str(v) for k, v in labels.items()}).encode("utf-8")
    if description:
        meta[b"jasp:description"] = str(description).encode("utf-8")
    if empty_values is not None:
        meta[b"jasp:empty_values"] = json.dumps([str(v) for v in empty_values]).encode("utf-8")
    return meta


def _write_staging_arrow_ipc(table: Any, *, output_dir: Path, rel_path: str) -> bytes:
    """Atomically write a PyArrow Table to `output_dir / rel_path` and return its raw IPC bytes."""
    import pyarrow as pa
    import pyarrow.ipc as pa_ipc

    sink = pa.BufferOutputStream()
    with pa_ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    raw = sink.getvalue().to_pybytes()

    dst = output_dir / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
    tmp.write_bytes(raw)
    os.replace(tmp, dst)
    return raw


def _coerce_table_input(data: Any) -> Any:
    """Coerce a Polars/Pandas DataFrame, PyArrow Table, or column mapping into a PyArrow Table."""
    import pyarrow as pa

    if isinstance(data, pa.Table):
        return data
    df = _to_polars_frame(data)
    if df is not None:
        return df.to_arrow()
    if isinstance(data, Mapping):
        import polars as pl

        return pl.DataFrame(dict(data)).to_arrow()
    raise TypeError(
        f"Report.output_dataset expects a Polars DataFrame, PyArrow Table, Pandas DataFrame, or dict; got {type(data).__name__}"
    )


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
        footnotes: list[Footnote | dict[str, Any]] | None = None,
    ) -> TableNode:
        cols = [c if isinstance(c, TableColumn) else TableColumn.model_validate(c) for c in columns]
        norm_rows = (
            [{k: _normalize_cell(v) for k, v in r.items()} for r in rows]
            if rows is not None
            else None
        )
        fns = [
            f if isinstance(f, Footnote) else Footnote.model_validate(f)
            for f in (footnotes or [])
        ]
        node = TableNode(
            id=id,
            title=title,
            status="complete",
            columns=cols,
            rows=norm_rows,
            rowsRef=rows_ref,
            footnotes=fns,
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
    ) -> VegaLitePlotNode:
        """Add a Vega-Lite plot (accepts either a raw Vega-Lite dict or an Altair Chart).

        When running inside an analysis with an `output_dir`, large Altair DataFrames
        (`> ARROW_SIDECAR_MIN_ROWS`) are automatically written to uncompressed `.arrow`
        sidecar files in `output_dir` and referenced via `format: {type: "arrow"}` so the
        wire JSON stays tiny and Desktop's GUI thread never serializes raw plot points.
        """
        clean_id = slug_node_id(id)
        if isinstance(spec_or_chart, VegaLitePlotNode):
            node = spec_or_chart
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
        )
        return self._upsert(node)  # type: ignore[return-value]

    def text(
        self,
        id: str,
        content: str,
        *,
        title: str | None = None,
        fmt: Literal["markdown", "plain"] = "markdown",
    ) -> TextNode:
        node = TextNode(id=id, title=title, format=fmt, content=content)
        return self._upsert(node)  # type: ignore[return-value]

    def callout(
        self,
        id: str,
        content: str,
        *,
        level: Literal["info", "warning", "error"] = "info",
        title: str | None = None,
        limit_info: LimitExceededInfo | None = None,
    ) -> CalloutNode:
        node = CalloutNode(
            id=id,
            title=title,
            level=level,
            content=content,
            limitInfo=limit_info,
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
    ) -> CodeNode:
        node = CodeNode(id=id, title=title, language=language, content=content)
        return self._upsert(node)  # type: ignore[return-value]

    def section(
        self,
        id: str,
        title: str,
        children: list[ResultNode],
        *,
        collapsed_by_default: bool = False,
    ) -> SectionNode:
        node = SectionNode(
            id=id,
            title=title,
            collapsedByDefault=collapsed_by_default,
            children=children,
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

        Parameters
        ----------
        key:
            Stable logical output key within this analysis (e.g. `"residuals"`, `"pc_1"`).
            Re-runs with the same key update the column in-place preserving its D11 storage token.
        name:
            User-visible column display name (`jasp:display_name`).
        values:
            Column values (`polars.Series`, `pyarrow.Array`, `numpy.ndarray`, or sequence).
        target:
            Target `jasp.Dataset`, `jasp.DatasetView`, or dataset ID string. Defaults to the
            active analysis's primary input `Dataset`.
        column_type:
            JASP measurement scale: `"scale"`, `"ordinal"`, or `"nominal"`.
        row_ids:
            Optional 0-based base-dataset row indices (e.g. `df["__row_id"]` after `.drop_nulls()`)
            for sparse O(N) scatter onto the base dataset. Unreferenced rows become null.
        levels / labels / description / empty_values:
            Optional JASP column overlays written into Arrow field metadata (`jasp:*`).
        on_collision:
            `"disambiguate"` (default, auto-suffixes `"Name (2)"`) or `"error"`.
        commit:
            `"auto"` (default — insert into the workspace automatically on completion) or
            `"manual"` (hold as a preview card in Results until the user clicks "Add (Linked)"
            or "Add as Copy"). Subject to the user's global Results preference override.
        show_card:
            When `True` (default), emits a `ColumnOutputNode` card into the `Report`.
        """
        import blake3
        import pyarrow as pa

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

        val_arr, inferred_levels = _coerce_to_arrow_array(values)
        eff_levels = levels if levels is not None else inferred_levels
        field_meta = _build_jasp_field_metadata(
            measure_type=column_type,
            levels=eff_levels,
            labels=labels,
            description=description,
            empty_values=empty_values,
            extra_metadata=metadata,
        )

        staging_col = "value"
        row_id_col: str | None = None
        base_row_path_spec: str | None = None

        if row_ids is not None:
            rid_arr, _ = _coerce_to_arrow_array(row_ids)
            if len(rid_arr) != len(val_arr):
                raise ValueError(
                    f"output_column('{key}'): len(row_ids) ({len(rid_arr)}) != len(values) ({len(val_arr)})"
                )
            rid_arr = rid_arr.cast(pa.int32())
            row_id_col = "__row_id"
            schema = pa.schema(
                [
                    pa.field(row_id_col, pa.int32()),
                    pa.field(staging_col, val_arr.type, metadata=field_meta),
                ]
            )
            table = pa.Table.from_arrays([rid_arr, val_arr], schema=schema)
        else:
            if (
                target_base_row_path is not None
                and target_view_rows is not None
                and target_base_rows is not None
                and target_view_rows != target_base_rows
                and len(val_arr) == target_view_rows
            ):
                # View-aligned on a filtered dataset: pass the view's `__base_row` file to data_runner.
                base_row_path_spec = target_base_row_path
            elif target_base_rows is not None and len(val_arr) != target_base_rows:
                if target_base_row_path is not None and len(val_arr) == target_view_rows:
                    base_row_path_spec = target_base_row_path
                else:
                    raise ValueError(
                        f"output_column('{key}'): length {len(val_arr)} does not match base dataset row count "
                        f"{target_base_rows} (pass row_ids=df['__row_id'] for sparse/filtered outputs)"
                    )
            schema = pa.schema([pa.field(staging_col, val_arr.type, metadata=field_meta)])
            table = pa.Table.from_arrays([val_arr], schema=schema)

        staging_dir = self._resolve_staging_dir(output_dir)
        safe_key = _SAFE_PLOT_ID_RE.sub("_", slug_node_id(key)).strip("_")[:48] or "col"
        rel_path = f"_outputs/col_{safe_key}.arrow"
        raw_bytes = _write_staging_arrow_ipc(table, output_dir=staging_dir, rel_path=rel_path)

        h = blake3.blake3(b"jasp-col-out-v1\x00")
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

        non_null = len(val_arr) - int(val_arr.null_count)
        total_rows = target_base_rows if target_base_rows is not None else len(val_arr)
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

        Accepts a `polars.DataFrame`, `pyarrow.Table`, or `dict[name, values]`.
        """
        import pyarrow as pa

        items: list[tuple[str, Any]] = []
        if isinstance(columns, pa.Table):
            items = [(name, columns.column(name)) for name in columns.column_names]
        else:
            df = _to_polars_frame(columns)
            if df is not None:
                items = [(name, df.get_column(name)) for name in df.columns]
            elif isinstance(columns, Mapping):
                items = [(str(k), v) for k, v in columns.items()]
            else:
                raise TypeError(
                    f"output_columns expects a Polars DataFrame, PyArrow Table, or Mapping; got {type(columns).__name__}"
                )

        emitted: list[ColumnOutputNode] = []
        for col_name, vals in items:
            out_key = f"{key_prefix}{col_name}" if key_prefix else col_name
            arr_tmp, _ = _coerce_to_arrow_array(vals)
            ctype = (
                column_types[col_name]
                if (column_types is not None and col_name in column_types)
                else _infer_measure_type(arr_tmp.type)
            )
            node = self.output_column(
                out_key,
                name=col_name,
                values=arr_tmp,
                target=target,
                column_type=ctype,
                row_ids=row_ids,
                levels=levels.get(col_name) if levels else None,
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

        Parameters
        ----------
        key:
            Stable logical output key within this analysis (e.g. `"simulated"`, `"train"`).
        title:
            Dataset tab title shown in JASP's workspace bar.
        data:
            `polars.DataFrame`, `pyarrow.Table`, `pandas.DataFrame`, or `dict[col_name, values]`.
        description:
            Optional human-readable dataset description.
        column_types / levels / labels / column_descriptions / empty_values:
            Optional per-column JASP metadata overlays stamped into the staging Arrow IPC schema.
        commit:
            `"auto"` (default — insert into the workspace automatically on completion) or
            `"manual"` (hold as a preview card in Results until the user clicks "Add (Linked)"
            or "Add as Copy"). Subject to the user's global Results preference override.
        show_card:
            When `True` (default), emits a `DatasetOutputNode` card (with mini preview) into the `Report`.
        """
        import blake3
        import pyarrow as pa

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

        raw_tbl = _coerce_table_input(data)
        norm_fields: list[pa.Field] = []
        norm_arrays: list[pa.Array] = []
        col_names: list[str] = []

        for idx, col_name in enumerate(raw_tbl.column_names):
            src_field = raw_tbl.schema.field(idx)
            arr, inferred_levels = _normalize_arrow_array(raw_tbl.column(idx))
            ctype: MeasureType = (
                column_types[col_name]
                if (column_types is not None and col_name in column_types)
                else _infer_measure_type(arr.type)
            )
            eff_levels = (
                levels[col_name]
                if (levels is not None and col_name in levels)
                else inferred_levels
            )
            extra_meta: dict[str, str] = {}
            if src_field.metadata:
                for mk, mv in src_field.metadata.items():
                    k_str = mk.decode("utf-8", errors="replace")
                    if k_str.startswith("jasp:"):
                        extra_meta[k_str] = mv.decode("utf-8", errors="replace")
            if column_metadata and col_name in column_metadata:
                extra_meta.update(column_metadata[col_name])
            fmeta = _build_jasp_field_metadata(
                measure_type=ctype,
                levels=eff_levels,
                labels=labels.get(col_name) if labels else None,
                description=column_descriptions.get(col_name) if column_descriptions else None,
                empty_values=empty_values.get(col_name) if empty_values else None,
                extra_metadata=extra_meta or None,
            )
            norm_fields.append(pa.field(col_name, arr.type, metadata=fmeta))
            norm_arrays.append(arr)
            col_names.append(col_name)

        norm_tbl = pa.Table.from_arrays(norm_arrays, schema=pa.schema(norm_fields))
        staging_dir = self._resolve_staging_dir(output_dir)
        safe_key = _SAFE_PLOT_ID_RE.sub("_", slug_node_id(key)).strip("_")[:48] or "dataset"
        rel_path = f"_outputs/ds_{safe_key}.arrow"
        raw_bytes = _write_staging_arrow_ipc(norm_tbl, output_dir=staging_dir, rel_path=rel_path)

        h = blake3.blake3(b"jasp-ds-out-v1\x00")
        h.update(title.encode("utf-8"))
        h.update(b"\x00")
        h.update((description or "").encode("utf-8"))
        h.update(b"\x00")
        h.update(raw_bytes)
        content_hash = h.hexdigest()

        spec: dict[str, Any] = {
            "output_key": key,
            "title": title,
            "staging_path": rel_path,
            "commit": commit,
            "content_hash": content_hash,
        }
        if description is not None:
            spec["description"] = description
        self._output_datasets[key] = spec

        if not show_card:
            return None

        preview: OutputPreviewTable | None = None
        if preview_rows > 0 and preview_cols > 0 and norm_tbl.num_columns > 0 and norm_tbl.num_rows > 0:
            p_cols = col_names[:preview_cols]
            p_slice = norm_tbl.select(p_cols).slice(0, min(preview_rows, norm_tbl.num_rows))
            p_col_lists = [p_slice.column(i).to_pylist() for i in range(len(p_cols))]
            p_rows = [
                [_normalize_cell(p_col_lists[c][r]) for c in range(len(p_cols))]
                for r in range(p_slice.num_rows)
            ]
            preview = OutputPreviewTable(columns=p_cols, rows=p_rows)

        node = DatasetOutputNode(
            id=card_id or f"output_dataset/{key}",
            title=title,
            status="complete",
            outputKey=key,
            description=description,
            rows=int(norm_tbl.num_rows),
            cols=int(norm_tbl.num_columns),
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
