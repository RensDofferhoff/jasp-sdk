"""Public API for the NEO JASP Python SDK (`jasp-sdk`)."""

from typing import Any

from . import testing
from .cache import LocalDiskCas, StepCache, decode_value, encode_value
from .data import (
    Dataset,
    DatasetFingerprints,
    DatasetView,
    decode_jasp_token,
    factor_codes,
    factor_levels,
    slug_node_id,
)
from .formula import eval_formula, parse_formula_num, raw_formula_str
from .module import JaspModule, discover_modules
from .results import (
    ArtifactNode,
    AxisEditPatch,
    CalloutNode,
    CodeNode,
    ColumnOutputNode,
    CommittedColumnOutput,
    CommittedDataOutputs,
    CommittedDatasetOutput,
    CustomPlotNode,
    DatasetOutputNode,
    Diagnostic,
    Footnote,
    FootnoteTarget,
    LegendEditPatch,
    LimitExceededInfo,
    OutputPreviewTable,
    PlotEditPatch,
    PlotNode,
    ReferenceLine,
    Report,
    ResultDocument,
    ResultNode,
    SectionEditPatch,
    SectionNode,
    TableColumn,
    TableEditPatch,
    TableNode,
    TextNode,
    ThemeSpec,
    VegaLitePlotNode,
)
from .runtime import (
    AnalysisSpec,
    CachePolicy,
    CancelledError,
    OptionsModel,
    ProgressBar,
    ProgressEvent,
    RunContext,
    RunOutput,
    StepLimitExceeded,
    StepStats,
    analysis,
    check_cancelled,
    check_limit,
    current_context,
    decode,
    progress,
    run_analysis,
    step,
)


def __getattr__(name: str) -> Any:
    """Lazy re-exports so `python -m jasp.dev` / `python -m jasp.worker` emit zero runpy warnings."""
    if name == "attach_dev_session":
        from .dev import attach_dev_session

        return attach_dev_session
    if name == "discover_worker_url":
        from .worker import discover_worker_url

        return discover_worker_url
    raise AttributeError(f"module 'jasp' has no attribute {name!r}")

__all__ = [
    "AnalysisSpec",
    "ArtifactNode",
    "AxisEditPatch",
    "CachePolicy",
    "CalloutNode",
    "CancelledError",
    "CodeNode",
    "ColumnOutputNode",
    "CommittedColumnOutput",
    "CommittedDataOutputs",
    "CommittedDatasetOutput",
    "CustomPlotNode",
    "Dataset",
    "DatasetFingerprints",
    "DatasetOutputNode",
    "DatasetView",
    "Diagnostic",
    "Footnote",
    "FootnoteTarget",
    "JaspModule",
    "LegendEditPatch",
    "LimitExceededInfo",
    "LocalDiskCas",
    "OptionsModel",
    "OutputPreviewTable",
    "PlotEditPatch",
    "PlotNode",
    "ProgressBar",
    "ProgressEvent",
    "ReferenceLine",
    "Report",
    "ResultDocument",
    "ResultNode",
    "RunContext",
    "RunOutput",
    "SectionEditPatch",
    "SectionNode",
    "StepCache",
    "StepLimitExceeded",
    "StepStats",
    "TableColumn",
    "TableEditPatch",
    "TableNode",
    "TextNode",
    "ThemeSpec",
    "VegaLitePlotNode",
    "analysis",
    "attach_dev_session",
    "check_cancelled",
    "check_limit",
    "current_context",
    "decode",
    "decode_jasp_token",
    "decode_value",
    "discover_modules",
    "discover_worker_url",
    "encode_value",
    "eval_formula",
    "factor_codes",
    "factor_levels",
    "parse_formula_num",
    "progress",
    "raw_formula_str",
    "run_analysis",
    "slug_node_id",
    "step",
    "testing",
]
