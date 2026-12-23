"""Tests for av2 view-cast option resolution (`{value, types}` -> pre-cast av2 columns)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.ipc as pa_ipc
from pydantic import BaseModel, ConfigDict, Field, model_validator

import jasp
from jasp.testing import assert_no_leaked_tokens


def _write_arrow(path: Path, tbl: pa.Table) -> None:
    with pa.OSFile(str(path), "wb") as sink:
        with pa_ipc.new_file(sink, tbl.schema) as writer:
            writer.write_table(tbl)


def _make_dual_cast_av2(tmp_path: Path) -> tuple[jasp.Dataset, str, str]:
    """Create an av2 view matching data_runner when `facFive` is projected as both ordinal and scale."""
    v1_tok = "jasp_enc_hex_5631_end"
    f5_tok = "jasp_enc_hex_66616346697665_end"

    _write_arrow(
        tmp_path / "v1.arrow",
        pa.table({"c0": pa.array([1.0, 2.0, 3.0, 4.0, 5.0], type=pa.float64())}),
    )
    dict_arr = pa.DictionaryArray.from_arrays(
        pa.array([0, 1, 2, 3, 4], type=pa.int32()),
        pa.array(["1", "2", "3", "4", "5"], type=pa.string()),
    )
    _write_arrow(tmp_path / "f5_ord.arrow", pa.table({"c12": dict_arr}))
    _write_arrow(
        tmp_path / "f5_scale.arrow",
        pa.table({"c0": pa.array([1.0, 2.0, 3.0, 4.0, 5.0], type=pa.float64())}),
    )
    _write_arrow(
        tmp_path / "rows.arrow",
        pa.table({"__base_row": pa.array([0, 1, 2, 3, 4], type=pa.int32())}),
    )

    av2 = {
        "format_version": "av2",
        "dataset_id": "ds-1",
        "rows": 5,
        "base_row_column": "__base_row",
        "base_row_path": str(tmp_path / "rows.arrow"),
        "token_map": {v1_tok: "V1", f5_tok: "facFive"},
        "columns": [
            {
                "as": "scale",
                "blob_col": "c0",
                "field": f"{v1_tok}_scale",
                "path": str(tmp_path / "v1.arrow"),
                "token": v1_tok,
            },
            {
                "as": "ordinal",
                "blob_col": "c12",
                "field": f"{f5_tok}_ordinal",
                "path": str(tmp_path / "f5_ord.arrow"),
                "token": f5_tok,
            },
            {
                "as": "scale",
                "blob_col": "c0",
                "field": f"{f5_tok}_scale",
                "path": str(tmp_path / "f5_scale.arrow"),
                "token": f5_tok,
            },
        ],
    }
    manifest = tmp_path / "view.json"
    manifest.write_text(json.dumps(av2), encoding="utf-8")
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


def test_dual_cast_av2_resolves_scale_and_ordinal_without_casts(tmp_path: Path) -> None:
    ds, v1_tok, f5_tok = _make_dual_cast_av2(tmp_path)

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
    assert observed["scale_sum"] == 15.0
    assert observed["scale_disp"] == "facFive"

    # Zero leaked D11 tokens (including `<tok>_scale`!)
    assert_no_leaked_tokens(out.document, check_ids=True)
    tbl = out.document.nodes[0]
    assert tbl.title == "Summary for facFive"
    assert tbl.rows[0]["var"] == "facFive"
