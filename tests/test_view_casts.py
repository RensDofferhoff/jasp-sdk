"""Tests for `jasp-table-v3` view-cast option resolution (`{value, types}` -> pre-cast view columns)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

import jasp
from jasp.testing import assert_no_leaked_tokens


def _make_dual_cast_v3_view(tmp_path: Path) -> tuple[jasp.Dataset, str, str]:
    """Create a `jasp-table-v3` view matching data_runner when `facFive` is projected as both ordinal and scale."""
    v1_tok = "jasp_enc_hex_5631_end"
    f5_tok = "jasp_enc_hex_66616346697665_end"

    cols_dir = tmp_path / "cols"
    rows_dir = tmp_path / "rows"
    cols_dir.mkdir(parents=True)
    rows_dir.mkdir(parents=True)

    pl.DataFrame({"c0": pl.Series([1.0, 2.0, 3.0, 4.0, 5.0], dtype=pl.Float64)}).write_ipc(
        cols_dir / "v1.arrow", compression="lz4"
    )
    pl.DataFrame({"c12": pl.Series(["1", "2", "3", "4", "5"], dtype=pl.String)}).write_ipc(
        cols_dir / "f5_ord.arrow", compression="lz4"
    )
    pl.DataFrame({"c0": pl.Series([1.0, 2.0, 3.0, 4.0, 5.0], dtype=pl.Float64)}).write_ipc(
        cols_dir / "f5_scale.arrow", compression="lz4"
    )
    pl.DataFrame({"__base_row": pl.Series([0, 1, 2, 3, 4], dtype=pl.Int32)}).write_ipc(
        rows_dir / "rows.arrow", compression="lz4"
    )

    v3 = {
        "format_version": "jasp-table-v3",
        "kind": "view",
        "dataset_id": "ds-1",
        "dataset_uid": "uid-dual",
        "revision": 0,
        "rows": 5,
        "row_rev": 0,
        "columns": [
            {
                "name": f"{v1_tok}_scale",
                "display_name": "V1",
                "measure": "scale",
                "data_type": "float64",
                "nullable": True,
                "col_hash": "ch-v1-scale",
                "blob": "cols/v1.arrow",
                "blob_col": "c0",
                "view": {"source_token": v1_tok, "cast": "scale"},
            },
            {
                "name": f"{f5_tok}_ordinal",
                "display_name": "facFive",
                "measure": "ordinal",
                "data_type": "dictionary",
                "nullable": True,
                "col_hash": "ch-f5-ord",
                "blob": "cols/f5_ord.arrow",
                "blob_col": "c12",
                "levels": ["1", "2", "3", "4", "5"],
                "view": {"source_token": f5_tok, "cast": "ordinal"},
            },
            {
                "name": f"{f5_tok}_scale",
                "display_name": "facFive",
                "measure": "scale",
                "data_type": "float64",
                "nullable": True,
                "col_hash": "ch-f5-scale",
                "blob": "cols/f5_scale.arrow",
                "blob_col": "c0",
                "view": {"source_token": f5_tok, "cast": "scale"},
            },
        ],
        "view": {
            "view_id": "v-dual",
            "row_mask_hash": "rmh-dual",
            "base_row": {
                "blob": "rows/rows.arrow",
                "blob_col": "__base_row",
                "base_rows": 5,
                "base_row_rev": 0,
            },
            "spec": {},
        },
    }
    manifest = tmp_path / "view.json"
    manifest.write_text(json.dumps(v3), encoding="utf-8")
    return jasp.Dataset(manifest, dataset_id="ds-1"), v1_tok, f5_tok


def _unwrap(val: Any) -> Any:
    if isinstance(val, dict) and "value" in val and "types" in val:
        return val["value"]
    return val


class _DualRoleOpts(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    id_col: str = Field(default="", alias="id")
    scale_col: str = Field(default="", alias="values")
    factor_col: str = Field(default="", alias="group")
    var_list: list[str] = Field(default_factory=list, alias="variables")
    interactions: list[list[str]] = Field(default_factory=list, alias="terms")
    row_items: list[dict[str, Any]] = Field(default_factory=list, alias="rows")

    @model_validator(mode="before")
    @classmethod
    def _unwrap_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return {k: _unwrap(v) for k, v in data.items()}


def test_dual_cast_v3_resolves_scale_and_ordinal_without_casts(tmp_path: Path) -> None:
    ds, v1_tok, f5_tok = _make_dual_cast_v3_view(tmp_path)

    # Single-cast column V1 stays bare (preserves cross-option bare-string equality)
    assert ds.resolve_cast(v1_tok, "scale") == v1_tok
    # Dual-cast column facFive: ordinal matches first-wins default -> stays bare; scale disambiguates!
    assert ds.resolve_cast(f5_tok, "ordinal") == f5_tok
    assert ds.resolve_cast(f5_tok, "scale") == f"{f5_tok}_scale"
    assert ds.resolve_cast("facFive", "scale") == f"{f5_tok}_scale"

    observed: dict[str, Any] = {}

    @jasp.analysis("DualRoleCheck")
    def _dual_analysis(data: jasp.Dataset, opts: _DualRoleOpts) -> jasp.Report:
        observed["id_col"] = opts.id_col
        observed["scale_col"] = opts.scale_col
        observed["factor_col"] = opts.factor_col
        observed["var_list"] = opts.var_list
        observed["interactions"] = opts.interactions
        observed["row_items"] = opts.row_items

        df = data.select([opts.id_col, opts.scale_col, opts.factor_col]).to_polars()
        observed["scale_dtype"] = df.schema[opts.scale_col]
        observed["factor_dtype"] = df.schema[opts.factor_col]
        observed["scale_sum"] = float(df[opts.scale_col].sum())
        observed["scale_disp"] = data.display_name(opts.scale_col)

        rep = jasp.Report()
        rep.table(
            "summary",
            title=f"Summary for {opts.scale_col}",
            columns=[
                jasp.TableColumn(key="var", label="Variable", type="string"),
                jasp.TableColumn(key="total", label="Total", type="number"),
            ],
            rows=[{"var": opts.scale_col, "total": observed["scale_sum"]}],
        )
        return rep

    caller_opts = {
        "id": {"value": v1_tok, "types": ["scale"]},
        "values": {"value": f5_tok, "types": ["scale"]},
        "group": {"value": f5_tok, "types": ["ordinal"]},
        "variables": {"value": [v1_tok, f5_tok], "types": ["scale", "scale"]},
        "terms": {"value": [[f5_tok, f5_tok]], "types": [["ordinal", "scale"]]},
        "rows": {
            "optionKey": "variable",
            "value": [{"variable": f5_tok, "flag": True}],
            "types": ["scale"],
        },
    }
    caller_snapshot = json.dumps(caller_opts)

    out = jasp.run_analysis(_dual_analysis, ds, caller_opts)

    # Caller options dict was never mutated in place
    assert json.dumps(caller_opts) == caller_snapshot

    # Exact resolved names
    assert observed["id_col"] == v1_tok
    assert observed["scale_col"] == f"{f5_tok}_scale"
    assert observed["factor_col"] == f5_tok
    assert observed["var_list"] == [v1_tok, f"{f5_tok}_scale"]
    assert observed["interactions"] == [[f5_tok, f"{f5_tok}_scale"]]
    assert observed["row_items"] == [{"variable": f"{f5_tok}_scale", "flag": True}]

    # Pre-converted Arrow dtypes loaded directly from data_runner (zero casts in analysis)
    assert observed["scale_dtype"] == pl.Float64
    assert isinstance(observed["factor_dtype"], pl.Enum)
    assert observed["factor_dtype"].categories.to_list() == ["1", "2", "3", "4", "5"]
    assert observed["scale_sum"] == 15.0
    assert observed["scale_disp"] == "facFive"

    # Zero leaked D11 tokens (including `<tok>_scale`!)
    assert_no_leaked_tokens(out.document, check_ids=True)
    tbl = out.document.nodes[0]
    assert tbl.title == "Summary for facFive"
    assert tbl.rows[0]["var"] == "facFive"


def test_unstructured_measure_and_view_cast_round_trip(tmp_path: Path) -> None:
    """`unstructured` measure and `_unstructured` view-cast aliases resolve and decode cleanly."""
    notes_tok = "jasp_enc_hex_4e6f746573_end"
    cols_dir = tmp_path / "cols"
    rows_dir = tmp_path / "rows"
    cols_dir.mkdir(parents=True)
    rows_dir.mkdir(parents=True)

    pl.DataFrame({"c0": pl.Series(["alpha", "beta", None], dtype=pl.String)}).write_ipc(
        cols_dir / "notes.arrow", compression="lz4"
    )
    pl.DataFrame({"c0": pl.Series(["alpha", "beta", None], dtype=pl.Enum(["alpha", "beta"]))}).write_ipc(
        cols_dir / "notes_nom.arrow", compression="lz4"
    )
    pl.DataFrame({"__base_row": pl.Series([0, 1, 2], dtype=pl.Int32)}).write_ipc(
        rows_dir / "rows.arrow", compression="lz4"
    )

    v3 = {
        "format_version": "jasp-table-v3",
        "kind": "view",
        "dataset_id": "ds-u",
        "dataset_uid": "uid-u",
        "revision": 0,
        "rows": 3,
        "row_rev": 0,
        "columns": [
            {
                "name": f"{notes_tok}_unstructured",
                "display_name": "Notes",
                "measure": "unstructured",
                "data_type": "utf8",
                "nullable": True,
                "col_hash": "ch-notes-unstr",
                "blob": "cols/notes.arrow",
                "blob_col": "c0",
                "view": {"source_token": notes_tok, "cast": "unstructured"},
            },
            {
                "name": f"{notes_tok}_nominal",
                "display_name": "Notes",
                "measure": "nominal",
                "data_type": "dictionary",
                "nullable": True,
                "col_hash": "ch-notes-nom",
                "blob": "cols/notes_nom.arrow",
                "blob_col": "c0",
                "levels": ["alpha", "beta"],
                "view": {"source_token": notes_tok, "cast": "nominal"},
            },
        ],
        "view": {
            "view_id": "v-unstr",
            "row_mask_hash": "rmh-unstr",
            "base_row": {
                "blob": "rows/rows.arrow",
                "blob_col": "__base_row",
                "base_rows": 3,
                "base_row_rev": 0,
            },
            "spec": {},
        },
    }
    manifest = tmp_path / "view.json"
    manifest.write_text(json.dumps(v3), encoding="utf-8")

    ds = jasp.Dataset(manifest, dataset_id="ds-u")
    assert ds.column_meta(notes_tok).measure == "unstructured"
    assert ds.resolve_cast(notes_tok, "unstructured") == notes_tok
    assert ds.resolve_cast(notes_tok, "nominal") == f"{notes_tok}_nominal"
    assert jasp.slug_node_id(f"{notes_tok}_unstructured") == "Notes"
    assert ds.decode_text(f"Column {notes_tok}_unstructured") == "Column Notes"
    assert ds.select([notes_tok]).to_polars().get_column(notes_tok).dtype == pl.String
