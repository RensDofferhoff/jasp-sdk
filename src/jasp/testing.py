"""Ergonomic testing utilities for JASP Python analysis modules (`jasp.testing`).

Designed to work with plain `pytest` (no runtime dependency on pytest itself):
- `jasp.testing.run(...)`: run an analysis from a dict / Polars DataFrame / CSV / Dataset with automatic
  ephemeral Arrow IPC creation, streaming capture, and `neo-v2` contract validation.
- `jasp.testing.assert_valid_document(doc)`: strict `neo-v2` structural & JSON compliance checks.
- `jasp.testing.assert_table_close(table, expected, rel=..., abs_tol=...)`: float-tolerant APA table comparison.
- `jasp.testing.assert_snapshot_close(actual, path, ...)`: float-tolerant JSON golden snapshot assertion.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import polars as pl
from pydantic import BaseModel

from .cache import StepCache
from .data import Dataset, resolve_column_levels, write_table_manifest_v3
from .module import JaspModule
from .results import (
    ColumnOutputNode,
    CustomPlotNode,
    DataNode,
    DatasetOutputNode,
    Report,
    ResultDocument,
    ResultNode,
    SectionNode,
    TableNode,
    VegaLitePlotNode,
)
from .runtime import ProgressEvent, StepStats, run_analysis

_VEGA_LITE_SPEC_KEYS = frozenset({"mark", "layer", "vconcat", "hconcat", "concat", "facet", "repeat"})


def _iter_nodes(nodes: Sequence[ResultNode]) -> list[ResultNode]:
    out: list[ResultNode] = []
    for n in nodes:
        out.append(n)
        if isinstance(n, SectionNode):
            out.extend(_iter_nodes(n.children))
    return out


@dataclass
class TestRunResult:
    """Convenient wrapper returned by `jasp.testing.run`."""

    document: ResultDocument
    used_keys: list[str]
    stats: StepStats
    partials: list[ResultDocument] = field(default_factory=list)
    progress_events: list[ProgressEvent] = field(default_factory=list)
    data_outputs: dict[str, Any] | None = None
    output_column_tables: dict[str, pl.DataFrame] = field(default_factory=dict)
    output_dataset_tables: dict[str, pl.DataFrame] = field(default_factory=dict)
    output_column_descriptors: dict[str, dict[str, Any]] = field(default_factory=dict)
    output_dataset_descriptors: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def _by_id(self) -> dict[str, ResultNode]:
        return {n.id: n for n in _iter_nodes(self.document.nodes)}

    @property
    def node_ids(self) -> list[str]:
        return [n.id for n in _iter_nodes(self.document.nodes)]

    def node(self, node_id: str) -> ResultNode:
        by_id = self._by_id()
        if node_id not in by_id:
            raise KeyError(f"Node '{node_id}' not found in ResultDocument (available: {list(by_id.keys())})")
        return by_id[node_id]

    def table(self, node_id: str) -> TableNode:
        n = self.node(node_id)
        if not isinstance(n, TableNode):
            raise TypeError(f"Node '{node_id}' is {type(n).__name__}, expected TableNode")
        return n

    def plot(self, node_id: str) -> VegaLitePlotNode:
        n = self.node(node_id)
        if not isinstance(n, VegaLitePlotNode):
            raise TypeError(f"Node '{node_id}' is {type(n).__name__}, expected VegaLitePlotNode")
        return n

    def custom_plot(self, node_id: str) -> CustomPlotNode:
        n = self.node(node_id)
        if not isinstance(n, CustomPlotNode):
            raise TypeError(f"Node '{node_id}' is {type(n).__name__}, expected CustomPlotNode")
        return n

    def data(self, node_id: str) -> DataNode:
        n = self.node(node_id)
        if not isinstance(n, DataNode):
            raise TypeError(f"Node '{node_id}' is {type(n).__name__}, expected DataNode")
        return n

    def output_column(self, key: str) -> pl.Series:
        """Return the staged values `pl.Series` for declared column output `key`."""
        if key not in self.output_column_tables:
            raise KeyError(
                f"Output column '{key}' not declared (available: {list(self.output_column_tables.keys())})"
            )
        df = self.output_column_tables[key]
        col_name = "value" if "value" in df.columns else df.columns[-1]
        return df.get_column(col_name)

    def output_column_frame(self, key: str) -> pl.DataFrame:
        """Return the full staged Polars DataFrame (including `__row_id` if sparse) for declared column output `key`."""
        if key not in self.output_column_tables:
            raise KeyError(
                f"Output column '{key}' not declared (available: {list(self.output_column_tables.keys())})"
            )
        return self.output_column_tables[key]

    def output_dataset(self, key: str) -> pl.DataFrame:
        """Return the staged `pl.DataFrame` for declared dataset output `key`."""
        if key not in self.output_dataset_tables:
            raise KeyError(
                f"Output dataset '{key}' not declared (available: {list(self.output_dataset_tables.keys())})"
            )
        return self.output_dataset_tables[key]

    def output_column_descriptor(self, key: str) -> dict[str, Any]:
        """Return the structured `jasp-table-v3` `ColumnDescriptor` emitted for column output `key`."""
        if key not in self.output_column_descriptors:
            raise KeyError(
                f"Output column descriptor '{key}' not found (available: {list(self.output_column_descriptors.keys())})"
            )
        return self.output_column_descriptors[key]

    def output_dataset_descriptor_map(self, key: str) -> dict[str, dict[str, Any]]:
        """Return `{col_name: ColumnDescriptor}` for dataset output `key`."""
        if key not in self.output_dataset_descriptors:
            raise KeyError(
                f"Output dataset descriptors '{key}' not found (available: {list(self.output_dataset_descriptors.keys())})"
            )
        return {
            str(d.get("name") or d.get("display_name")): d
            for d in self.output_dataset_descriptors[key]
        }


_write_table_manifest_v3 = write_table_manifest_v3


def make_dataset(
    data: Dataset | pl.DataFrame | Mapping[str, Sequence[Any]] | str | Path,
    dest_path: str | Path,
    *,
    dataset_id: str = "test-ds",
    filter_hash: str = "",
    column_types: Mapping[str, str] | None = None,
    column_data_types: Mapping[str, str] | None = None,
    column_formats: Mapping[str, Mapping[str, Any]] | None = None,
    column_metadata: Mapping[str, Mapping[str, str]] | None = None,
    levels: Mapping[str, Sequence[str]] | None = None,
    labels: Mapping[str, Mapping[Any, str]] | None = None,
    descriptions: Mapping[str, str] | None = None,
    empty_values: Mapping[str, Sequence[str]] | None = None,
    kind: Literal["dataset", "view"] = "dataset",
    row_ids: Sequence[int] | None = None,
    base_rows: int | None = None,
    base_row_rev: int | None = None,
) -> Dataset:
    """Coerce a Dataset, Polars DataFrame, column dict, or CSV/manifest path into a `jasp-table-v3` `jasp.Dataset`."""
    if isinstance(data, Dataset):
        return data
    if isinstance(data, (str, Path)):
        p = Path(data)
        if p.suffix.lower() == ".json":
            return Dataset(p, dataset_id=dataset_id, filter_hash=filter_hash)
        if p.suffix.lower() in {".arrow", ".ipc", ".feather"}:
            df = pl.read_ipc(p)
        elif p.suffix.lower() == ".tsv":
            df = pl.read_csv(p, separator="\t")
        else:
            df = pl.read_csv(p)
    elif isinstance(data, pl.DataFrame):
        df = data
    elif isinstance(data, Mapping):
        df = pl.DataFrame(dict(data))
    else:
        raise TypeError(f"Unsupported dataset input type: {type(data).__name__}")

    manifest_path, _ = write_table_manifest_v3(
        df,
        dest_path,
        dataset_id=dataset_id,
        kind=kind,
        column_types=column_types,
        column_data_types=column_data_types,
        column_formats=column_formats,
        column_metadata=column_metadata,
        levels=levels,
        labels=labels,
        descriptions=descriptions,
        empty_values=empty_values,
        row_ids=row_ids,
        base_rows=base_rows,
        base_row_rev=base_row_rev,
    )
    return Dataset(manifest_path, dataset_id=dataset_id, filter_hash=filter_hash)


def assert_valid_document(doc: ResultDocument) -> ResultDocument:
    """Assert strict `neo-v2` schema, JSON cleanliness, unique node IDs, and plot/table contracts."""
    assert doc.schemaVersion == "neo-v2", f"Unexpected schemaVersion: {doc.schemaVersion!r}"

    # 1. Strict JSON round-trip with no raw IEEE NaN/Inf tokens (RFC 8259 compliant).
    raw_json = doc.model_dump_json()
    parsed = json.loads(raw_json)
    # Re-dump with allow_nan=False to guarantee no raw float NaN/Infinity leaked anywhere.
    json.dumps(parsed, allow_nan=False)
    reloaded = ResultDocument.model_validate_json(raw_json)

    # 2. Unique semantic node IDs & completion invariant.
    seen_ids: set[str] = set()
    for node in _iter_nodes(reloaded.nodes):
        assert node.id, "Every ResultNode must have a non-empty semantic `id`"
        assert node.id not in seen_ids, f"Duplicate ResultNode id: {node.id!r}"
        seen_ids.add(node.id)
        if reloaded.status == "complete":
            assert node.status in ("complete", "error"), (
                f"Complete ResultDocument contains unfinished node '{node.id}' with status={node.status!r}"
            )

        # 3. Table structural invariants.
        if isinstance(node, TableNode) and node.status == "complete":
            col_keys = [c.key for c in node.columns]
            assert len(col_keys) == len(set(col_keys)), (
                f"Table '{node.id}' has duplicate column keys: {col_keys}"
            )
            if node.rows is not None:
                valid_keys = set(col_keys)
                for row_idx, row in enumerate(node.rows):
                    extra = set(row.keys()) - valid_keys
                    assert not extra, (
                        f"Table '{node.id}' row {row_idx} contains keys {sorted(extra)} not declared in columns {col_keys}"
                    )

        # 4. Vega-Lite plot structural invariants.
        if isinstance(node, VegaLitePlotNode) and node.status == "complete":
            assert isinstance(node.spec, dict) and node.spec, (
                f"VegaLitePlotNode '{node.id}' has an empty spec"
            )
            assert any(k in node.spec for k in _VEGA_LITE_SPEC_KEYS), (
                f"VegaLitePlotNode '{node.id}' spec missing top-level Vega-Lite view key "
                f"(expected one of {sorted(_VEGA_LITE_SPEC_KEYS)}, got {sorted(node.spec.keys())})"
            )

        # 5. Declarative data-output card & invisible DataNode invariants.
        if isinstance(node, DatasetOutputNode) and node.status == "complete":
            assert node.outputKey, f"DatasetOutputNode '{node.id}' missing outputKey"
            assert node.rows >= 0 and node.cols >= 0, (
                f"DatasetOutputNode '{node.id}' has negative dimensions ({node.rows}x{node.cols})"
            )
        if isinstance(node, ColumnOutputNode) and node.status == "complete":
            assert node.outputKey, f"ColumnOutputNode '{node.id}' missing outputKey"
            assert node.columnName, f"ColumnOutputNode '{node.id}' missing columnName"
        if isinstance(node, DataNode) and node.status == "complete":
            assert isinstance(node.data, dict), (
                f"DataNode '{node.id}' has non-dict data ({type(node.data).__name__})"
            )

    return reloaded


def _values_close(actual: Any, expected: Any, *, rel: float, abs_tol: float) -> bool:
    # Handle sentinel NaN/Inf strings and Python floats uniformly.
    if expected == "NaN" or (isinstance(expected, float) and math.isnan(expected)):
        return actual == "NaN" or (isinstance(actual, float) and math.isnan(actual))
    if expected == "Inf" or (isinstance(expected, float) and math.isinf(expected) and expected > 0):
        return actual == "Inf" or (isinstance(actual, float) and math.isinf(actual) and actual > 0)
    if expected == "-Inf" or (isinstance(expected, float) and math.isinf(expected) and expected < 0):
        return actual == "-Inf" or (isinstance(actual, float) and math.isinf(actual) and actual < 0)

    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected

    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(actual), float(expected), rel_tol=rel, abs_tol=abs_tol)

    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(_values_close(actual[k], expected[k], rel=rel, abs_tol=abs_tol) for k in expected)

    if isinstance(expected, list) and isinstance(actual, list):
        if len(actual) != len(expected):
            return False
        return all(_values_close(a, e, rel=rel, abs_tol=abs_tol) for a, e in zip(actual, expected))

    return actual == expected


def assert_table_close(
    table: TableNode,
    expected_rows: Sequence[Mapping[str, Any]],
    *,
    rel: float = 1e-6,
    abs_tol: float = 1e-9,
) -> None:
    """Compare a `TableNode`'s rows against expected dicts with float tolerance (replaces expect_equal_tables)."""
    assert table.rows is not None, f"Table '{table.id}' has rows=None (uses rowsRef={table.rowsRef!r})"
    assert len(table.rows) == len(expected_rows), (
        f"Table '{table.id}' row count mismatch: got {len(table.rows)}, expected {len(expected_rows)}"
    )

    mismatches: list[str] = []
    for row_idx, (act_row, exp_row) in enumerate(zip(table.rows, expected_rows)):
        for key, exp_val in exp_row.items():
            if key not in act_row:
                mismatches.append(f"  row[{row_idx}][{key!r}]: missing (expected {exp_val!r})")
                continue
            act_val = act_row[key]
            if not _values_close(act_val, exp_val, rel=rel, abs_tol=abs_tol):
                mismatches.append(
                    f"  row[{row_idx}][{key!r}]: got {act_val!r}, expected {exp_val!r} (rel={rel}, abs={abs_tol})"
                )

    if mismatches:
        detail = "\n".join(mismatches)
        raise AssertionError(f"Table '{table.id}' mismatch:\n{detail}")


def assert_snapshot_close(
    actual: ResultDocument | TableNode | Mapping[str, Any],
    snapshot_path: str | Path,
    *,
    rel: float = 1e-6,
    abs_tol: float = 1e-9,
    update: bool = False,
) -> None:
    """Compare a ResultDocument / TableNode / dict against a JSON golden file with float tolerance."""
    p = Path(snapshot_path)
    if isinstance(actual, BaseModel):
        actual_obj = json.loads(actual.model_dump_json())
    else:
        actual_obj = json.loads(json.dumps(actual, allow_nan=False))

    if update or not p.exists():
        if not update and not p.exists():
            raise FileNotFoundError(
                f"Snapshot file '{p}' does not exist. Re-run with `--jasp-update-snapshots` (or update=True) to create it."
            )
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(actual_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return

    expected_obj = json.loads(p.read_text(encoding="utf-8"))
    if not _values_close(actual_obj, expected_obj, rel=rel, abs_tol=abs_tol):
        raise AssertionError(
            f"Snapshot mismatch against '{p}' (rel={rel}, abs={abs_tol}).\n"
            f"Actual:\n{json.dumps(actual_obj, indent=2, sort_keys=True)}\n"
            f"Expected:\n{json.dumps(expected_obj, indent=2, sort_keys=True)}"
        )


def _d11_encode_name(display_name: str) -> str:
    return "jasp_enc_hex_" + display_name.encode("utf-8").hex() + "_end"


def make_encoded_dataset(
    data: pl.DataFrame | Mapping[str, Sequence[Any]] | str | Path,
    dest_dir: str | Path,
    *,
    dataset_id: str = "test-ds",
    column_types: Mapping[str, str] | None = None,
    column_data_types: Mapping[str, str] | None = None,
    column_formats: Mapping[str, Mapping[str, Any]] | None = None,
    column_metadata: Mapping[str, Mapping[str, str]] | None = None,
    levels: Mapping[str, Sequence[str]] | None = None,
    descriptions: Mapping[str, str] | None = None,
    row_ids: Sequence[int] | None = None,
    base_rows: int | None = None,
    base_row_rev: int | None = None,
) -> tuple[Dataset, dict[str, str]]:
    """Build a realistic `jasp-table-v3` `kind="view"` manifest with D11 `jasp_enc_hex_*_end` tokens.

    Returns `(dataset, display_to_token)` so tests can exercise the exact production D11
    encode/decode boundary without needing a running orchestrator.
    """
    out_dir = Path(dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(data, (str, Path)):
        p = Path(data)
        df = pl.read_csv(p, separator="\t") if p.suffix.lower() == ".tsv" else pl.read_csv(p)
    elif isinstance(data, pl.DataFrame):
        df = data
    elif isinstance(data, Mapping):
        df = pl.DataFrame(dict(data))
    else:
        raise TypeError(f"make_encoded_dataset expects DataFrame/Mapping/CSV path, got {type(data).__name__}")

    manifest_path, display_to_token = write_table_manifest_v3(
        df,
        out_dir / f"{dataset_id}_v3.json",
        dataset_id=dataset_id,
        kind="view",
        column_types=column_types,
        column_data_types=column_data_types,
        column_formats=column_formats,
        column_metadata=column_metadata,
        levels=levels,
        descriptions=descriptions,
        encode_d11=True,
        strings_as_dictionary=True,
        row_ids=row_ids,
        base_rows=base_rows,
        base_row_rev=base_row_rev,
    )
    return Dataset(manifest_path, dataset_id=dataset_id), display_to_token


_STRUCTURAL_KEYS = frozenset(
    {
        "id",
        "key",
        "col",
        "field",
        "dataRef",
        "rowsRef",
        "asset",
        "recipeKey",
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


def assert_no_leaked_tokens(
    doc: ResultDocument | Mapping[str, Any],
    *,
    check_ids: bool = True,
) -> None:
    """Assert that no raw `jasp_enc_hex_*` D11 token leaked into user-visible fields, `node.export`,
    `DataNode.data`, or `node.id` (when `check_ids=True`, since `ApaTable` uses `node.id` as the
    default CSV export filename)."""
    raw = json.loads(doc.model_dump_json()) if isinstance(doc, BaseModel) else doc
    skip = _STRUCTURAL_KEYS - {"id"} if check_ids else _STRUCTURAL_KEYS

    def _walk_strict(obj: Any, path: str) -> None:
        if isinstance(obj, str):
            assert "jasp_enc_hex_" not in obj, f"Leaked D11 token at {path}: {obj!r}"
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                _walk_strict(item, f"{path}[{i}]")
        elif isinstance(obj, Mapping):
            for k, v in obj.items():
                if isinstance(k, str):
                    assert "jasp_enc_hex_" not in k, f"Leaked D11 token in key at {path}.{k!r}"
                _walk_strict(v, f"{path}.{k}")

    def _walk(obj: Any, path: str = "$") -> None:
        if isinstance(obj, str):
            assert "jasp_enc_hex_" not in obj, f"Leaked D11 token at {path}: {obj!r}"
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                _walk(item, f"{path}[{i}]")
        elif isinstance(obj, Mapping):
            is_data_node = obj.get("type") == "data"
            for k, v in obj.items():
                if k == "export" or (is_data_node and k == "data"):
                    _walk_strict(v, f"{path}.{k}")
                    continue
                if k in skip:
                    continue
                _walk(v, f"{path}.{k}")

    _walk(raw)


def _encode_option_col_refs(obj: Any, display_to_token: Mapping[str, str]) -> Any:
    if isinstance(obj, str):
        return display_to_token.get(obj, obj)
    if isinstance(obj, list):
        return [_encode_option_col_refs(x, display_to_token) for x in obj]
    if isinstance(obj, dict):
        return {k: _encode_option_col_refs(v, display_to_token) for k, v in obj.items()}
    return obj


def _extract_desc_analysis_funcs(desc_text: str) -> set[str]:
    """Extract `func: "..."` values from `Analysis { ... }` blocks, tolerating nested braces (e.g. `datasetInputs`)."""
    funcs: set[str] = set()
    for m in re.finditer(r"\bAnalysis\s*\{", desc_text):
        start = m.end()
        depth = 1
        pos = start
        n = len(desc_text)
        while pos < n and depth > 0:
            ch = desc_text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        block = desc_text[start : pos - 1]
        fm = re.search(r'\bfunc\s*:\s*"([^"]+)"', block)
        if fm:
            funcs.add(fm.group(1))
    return funcs


_QML_CONTROL_NAME_RE = re.compile(r'\bname\s*:\s*"([^"]+)"')
_QML_UI_ONLY_NAMES = frozenset({"allVariablesList"})


def assert_valid_module(mod: JaspModule, *, check_qml_options: bool = False) -> list[str]:
    """Validate a `JaspModule`'s manifest, `Description.qml`, QML files, and optional QML->Pydantic mapping.

    Returns a list of non-fatal warnings (or raises `AssertionError` on contract failures).
    """
    warnings: list[str] = []
    assert isinstance(mod, JaspModule), f"Expected JaspModule, got {type(mod).__name__}"
    assert mod.name and mod.name.strip() == mod.name, f"Invalid module name: {mod.name!r}"
    assert mod.version, f"Module '{mod.name}' is missing version"
    assert mod.analyses, f"Module '{mod.name}' declares no analyses"

    if mod.ui_dir is None:
        warnings.append(f"Module '{mod.name}' has ui_dir=None (headless compute-only module)")
        return warnings

    ui_dir = Path(mod.ui_dir)
    assert ui_dir.is_dir(), f"Module '{mod.name}' ui_dir does not exist: {ui_dir}"
    assert ui_dir.name == mod.name, (
        f"Module '{mod.name}' ui_dir leaf folder '{ui_dir.name}' must match module name '{mod.name}'"
    )

    desc_qml = ui_dir / "Description.qml"
    manifest_path = ui_dir / "jasp-module.json"
    qml_dir = ui_dir / "qml"
    icons_dir = ui_dir / "icons"
    assert desc_qml.is_file(), f"Missing Description.qml in {ui_dir}"
    assert manifest_path.is_file(), f"Missing jasp-module.json in {ui_dir}"
    assert qml_dir.is_dir(), f"Missing qml/ directory in {ui_dir}"
    assert icons_dir.is_dir(), f"Missing icons/ directory in {ui_dir}"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest.get("runtime") == "python", f"{manifest_path}: expected runtime='python', got {manifest.get('runtime')!r}"
    assert manifest.get("name") == mod.name, f"{manifest_path}: name {manifest.get('name')!r} != {mod.name!r}"
    assert manifest.get("version") == mod.version, f"{manifest_path}: version {manifest.get('version')!r} != {mod.version!r}"

    code_analyses = set(mod.analyses.keys())
    manifest_analyses = set(manifest.get("analyses") or [])
    assert manifest_analyses == code_analyses, (
        f"jasp-module.json analyses {sorted(manifest_analyses)} != JaspModule.analyses {sorted(code_analyses)}"
    )

    desc_text = desc_qml.read_text(encoding="utf-8")
    desc_funcs = _extract_desc_analysis_funcs(desc_text)
    assert desc_funcs == code_analyses, (
        f"Description.qml Analysis funcs {sorted(desc_funcs)} != JaspModule.analyses {sorted(code_analyses)}"
    )

    for analysis_name, fn in mod.analyses.items():
        qml_file = qml_dir / f"{analysis_name}.qml"
        assert qml_file.is_file(), f"Missing QML form for analysis '{analysis_name}': {qml_file}"

        if check_qml_options:
            spec = getattr(fn, "__jasp_analysis__", None)
            opt_model = getattr(spec, "options_model", None) if spec is not None else None
            if opt_model is not None and issubclass(opt_model, BaseModel):
                from pydantic import AliasChoices

                accepted: set[str] = set()
                for fname, finfo in opt_model.model_fields.items():
                    accepted.add(fname)
                    if isinstance(finfo.alias, str) and finfo.alias:
                        accepted.add(finfo.alias)
                    va = finfo.validation_alias
                    if isinstance(va, str) and va:
                        accepted.add(va)
                    elif isinstance(va, AliasChoices):
                        for ch in va.choices:
                            if isinstance(ch, str) and ch:
                                accepted.add(ch)
                qml_text = qml_file.read_text(encoding="utf-8")
                avail_names = set(
                    re.findall(r'AvailableVariablesList\s*\{[^{}]*?\bname\s*:\s*"([^"]+)"', qml_text, re.S)
                )
                qml_names = set(_QML_CONTROL_NAME_RE.findall(qml_text)) - _QML_UI_ONLY_NAMES - avail_names
                unknown = sorted(n for n in qml_names if n not in accepted)
                if unknown:
                    warnings.append(f"{analysis_name}.qml has controls not in {opt_model.__name__} fields/aliases: {unknown}")

    return warnings


def check_cli_main(argv: list[str] | None = None) -> int:
    """CLI entrypoint (`jasp-check`) validating discovered or path-specified Python modules."""
    import argparse
    import sys
    from .dev import resolve_dev_modules

    parser = argparse.ArgumentParser(prog="jasp-check", description="Validate NEO JASP Python module contracts.")
    parser.add_argument("-m", "--module", action="append", dest="modules", default=None)
    parser.add_argument("-p", "--path", action="append", dest="paths", default=None)
    parser.add_argument("--check-qml-options", action="store_true", help="Report QML control names missing from Pydantic fields/aliases")
    args = parser.parse_args(argv)

    try:
        mods = resolve_dev_modules(modules=args.modules, module_paths=args.paths)
    except Exception as exc:
        print(f"[jasp-check] FAIL: {exc}", file=sys.stderr)
        return 1

    ok = True
    for name, mod in mods.items():
        try:
            warns = assert_valid_module(mod, check_qml_options=args.check_qml_options)
            print(f"[jasp-check] OK: {name}@{mod.version} ({len(mod.analyses)} analyses)")
            for w in warns:
                print(f"  WARN: {w}")
        except AssertionError as exc:
            ok = False
            print(f"[jasp-check] FAIL: {name}: {exc}", file=sys.stderr)
    return 0 if ok else 1


def _load_staged_outputs(
    data_outputs: dict[str, Any] | None,
    output_dir: Path | None,
) -> tuple[
    dict[str, pl.DataFrame],
    dict[str, pl.DataFrame],
    dict[str, dict[str, Any]],
    dict[str, list[dict[str, Any]]],
]:
    col_tables: dict[str, pl.DataFrame] = {}
    ds_tables: dict[str, pl.DataFrame] = {}
    col_descs: dict[str, dict[str, Any]] = {}
    ds_descs: dict[str, list[dict[str, Any]]] = {}
    if not data_outputs or output_dir is None:
        return col_tables, ds_tables, col_descs, ds_descs

    for spec in data_outputs.get("columns") or []:
        key = str(spec["output_key"])
        desc = spec.get("column")
        if isinstance(desc, dict):
            col_descs[key] = desc
        p = output_dir / spec["staging_path"]
        if p.is_file():
            df = pl.read_ipc(p)
            staging_col = str(spec.get("staging_column") or "value")
            if isinstance(desc, dict) and staging_col in df.columns:
                lvls = resolve_column_levels(desc, output_dir, allow_absolute=False)
                if lvls:
                    df = df.with_columns(pl.col(staging_col).cast(pl.Enum(lvls)))
            col_tables[key] = df

    for spec in data_outputs.get("datasets") or []:
        key = str(spec["output_key"])
        descs = [d for d in (spec.get("columns") or []) if isinstance(d, dict)]
        ds_descs[key] = descs
        p = output_dir / spec["staging_path"]
        if p.is_file():
            df = pl.read_ipc(p)
            enum_casts: list[pl.Expr] = []
            for d in descs:
                cname = d.get("name")
                if isinstance(cname, str) and cname in df.columns:
                    lvls = resolve_column_levels(d, output_dir, allow_absolute=False)
                    if lvls:
                        enum_casts.append(pl.col(cname).cast(pl.Enum(lvls)))
            if enum_casts:
                df = df.with_columns(enum_casts)
            ds_tables[key] = df

    return col_tables, ds_tables, col_descs, ds_descs


def run(
    analysis_fn: Callable[..., Report],
    data: Dataset
    | pl.DataFrame
    | Mapping[str, Any]
    | str
    | Path
    | None,
    options: BaseModel | dict[str, Any],
    *,
    tmp_path: str | Path | None = None,
    cache: StepCache | None = None,
    cas_threshold_ms: float = 15.0,
    cancel_event: threading.Event | None = None,
    validate: bool = True,
    record_stream: bool = True,
    partial_min_interval_s: float = 0.0,
    dataset_id: str = "test-ds",
    filter_hash: str = "",
    encoded: bool = False,
) -> TestRunResult:
    """Run a `@jasp.analysis` function in tests with minimal boilerplate.

    Supports all three analysis shapes:
    - 0-input: `data=None`
    - 1-input: `data=df | dict[col, values] | Dataset | path`
    - N-input: `data={"left": df1, "right": df2}` (slot name -> table/Dataset)

    Pass `encoded=True` to materialize real `jasp-table-v3` `kind="view"` manifest(s) with D11
    `jasp_enc_hex_*_end` column tokens and assert that zero encoded tokens leak into the output.
    """
    partials: list[ResultDocument] = []
    progress_events: list[ProgressEvent] = []
    spec = getattr(analysis_fn, "__jasp_analysis__", None)
    is_multi = (spec is not None and spec.input_mode == "multi") or (
        isinstance(data, Mapping)
        and bool(data)
        and all(
            isinstance(v, (Dataset, pl.DataFrame, Mapping, str, Path))
            for v in data.values()
        )
    )

    def _exec(work_dir: Path) -> TestRunResult:
        eff_options: BaseModel | dict[str, Any] = options
        run_data: Dataset | dict[str, Dataset] | None
        if data is None:
            run_data = None
        elif is_multi and isinstance(data, Mapping):
            slotted: dict[str, Dataset] = {}
            combined_display_to_token: dict[str, str] = {}
            for idx, (slot_name, slot_table) in enumerate(data.items(), start=1):
                slot_ds_id = f"{dataset_id}-{slot_name}"
                if encoded and not isinstance(slot_table, Dataset):
                    slot_ds, d2t = make_encoded_dataset(
                        slot_table,
                        work_dir / f"{slot_ds_id}_v3",
                        dataset_id=slot_ds_id,
                    )
                    combined_display_to_token.update(d2t)
                else:
                    slot_ds = make_dataset(
                        slot_table,
                        work_dir / f"{slot_ds_id}_{idx}.json",
                        dataset_id=slot_ds_id,
                        filter_hash=filter_hash,
                    )
                slotted[str(slot_name)] = slot_ds
            if encoded and combined_display_to_token:
                if isinstance(options, BaseModel):
                    eff_options = _encode_option_col_refs(
                        options.model_dump(mode="python"), combined_display_to_token
                    )
                elif isinstance(options, dict):
                    eff_options = _encode_option_col_refs(options, combined_display_to_token)
            run_data = slotted
        elif encoded and not isinstance(data, Dataset):
            ds, display_to_token = make_encoded_dataset(
                data,
                work_dir / f"{dataset_id}_v3",
                dataset_id=dataset_id,
            )
            if isinstance(options, BaseModel):
                eff_options = _encode_option_col_refs(options.model_dump(mode="python"), display_to_token)
            elif isinstance(options, dict):
                eff_options = _encode_option_col_refs(options, display_to_token)
            run_data = ds
        else:
            run_data = make_dataset(
                data,
                work_dir / f"{dataset_id}.json",
                dataset_id=dataset_id,
                filter_hash=filter_hash,
            )
        results_dir = work_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        out = run_analysis(
            analysis_fn,
            run_data,
            eff_options,
            cache=cache,
            cas_threshold_ms=cas_threshold_ms,
            cancel_event=cancel_event,
            on_partial_results=partials.append if record_stream else None,
            on_progress=progress_events.append if record_stream else None,
            partial_min_interval_s=partial_min_interval_s,
            output_dir=results_dir,
        )
        doc = assert_valid_document(out.document) if validate else out.document
        if encoded and validate:
            assert_no_leaked_tokens(doc)
        col_tables, ds_tables, col_descs, ds_descs = _load_staged_outputs(
            out.data_outputs, out.output_dir or results_dir
        )
        return TestRunResult(
            document=doc,
            used_keys=out.used_keys,
            stats=out.stats,
            partials=partials,
            progress_events=progress_events,
            data_outputs=out.data_outputs,
            output_column_tables=col_tables,
            output_dataset_tables=ds_tables,
            output_column_descriptors=col_descs,
            output_dataset_descriptors=ds_descs,
        )

    if tmp_path is not None:
        return _exec(Path(tmp_path))

    with tempfile.TemporaryDirectory(prefix="jasp-test-") as td:
        return _exec(Path(td))
