"""Tests for `BaseNode.export`, standalone invisible `DataNode`, Arrow sidecars, and D11 hygiene."""

from __future__ import annotations

import decimal
import json
import math
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import polars as pl
import pytest

import jasp
from jasp import BaseNode, DataNode, Report, ResultDocument, TableColumn
from jasp.testing import assert_no_leaked_tokens, assert_valid_document
from jasp.worker import _doc_to_wire_dict


def test_base_node_export_supported_on_all_report_builders_and_omitted_when_none(
    tmp_path: Path,
) -> None:
    report = Report()

    tbl_plain = report.table(
        "tbl_plain",
        "Plain Table",
        columns=[TableColumn(key="x", label="X", type="number")],
        rows=[{"x": 1.0}],
    )
    assert isinstance(tbl_plain, BaseNode)
    assert tbl_plain.export is None

    tbl_exp = report.table(
        "tbl_exp",
        "Tagged Table",
        columns=[TableColumn(key="x", label="X", type="number")],
        rows=[{"x": 2.0}],
        export={"n": 10, "mean": 2.0},
    )
    assert tbl_exp.export == {"n": 10, "mean": 2.0}

    chart = alt.Chart(pl.DataFrame({"x": [1, 2], "y": [3, 4]})).mark_point().encode(x="x", y="y")
    plt_alt = report.plot(
        "plt_alt",
        "Altair Plot",
        chart,
        export={"maxBF": 12.5, "bfType": "BF10"},
    )
    assert plt_alt.export == {"maxBF": 12.5, "bfType": "BF10"}

    plt_dict = report.plot(
        "plt_dict",
        "Dict Plot",
        {"mark": "line", "data": {"values": [{"x": 1, "y": 2}]}},
        export={"slope": 1.5},
    )
    assert plt_dict.export == {"slope": 1.5}

    cplot = report.custom_plot(
        "cplot",
        "Custom Plot",
        asset="plots/demo.svg",
        format="svg",
        export={"layers": 3},
    )
    assert cplot.export == {"layers": 3}

    txt = report.text("txt", "Hello **world**", title="Note", export={"words": 2})
    assert txt.export == {"words": 2}

    callout = report.callout("co", "Be careful", level="warning", export={"severity": 2})
    assert callout.export == {"severity": 2}

    code = report.code("cd", "x = 1", language="python", export={"lines": 1})
    assert code.export == {"lines": 1}

    child = jasp.TextNode(id="child_txt", content="Inside")
    sec = report.section("sec", "Section", [child], export={"childCount": 1})
    assert sec.export == {"childCount": 1}

    doc = assert_valid_document(report.to_document())
    raw_json = doc.model_dump_json()
    parsed = json.loads(raw_json)
    by_id = {n["id"]: n for n in parsed["nodes"]}

    # When export is None, key MUST be omitted from JSON (both model_dump_json & wire dict)
    assert "export" not in by_id["tbl_plain"]
    assert "export" not in by_id["sec"]["children"][0]

    wire = _doc_to_wire_dict(doc)
    wire_by_id = {n["id"]: n for n in wire["nodes"]}
    assert "export" not in wire_by_id["tbl_plain"]
    assert wire_by_id["plt_alt"]["export"] == {"maxBF": 12.5, "bfType": "BF10"}
    assert wire_by_id["cplot"]["export"] == {"layers": 3}
    assert wire_by_id["txt"]["export"] == {"words": 2}
    assert wire_by_id["co"]["export"] == {"severity": 2}
    assert wire_by_id["cd"]["export"] == {"lines": 1}
    assert wire_by_id["sec"]["export"] == {"childCount": 1}

    # Round-trip through JSON back into ResultDocument
    reloaded = ResultDocument.model_validate_json(raw_json)
    reloaded_by_id = {n.id: n for n in reloaded.nodes}
    assert reloaded_by_id["tbl_plain"].export is None
    assert reloaded_by_id["plt_alt"].export == {"maxBF": 12.5, "bfType": "BF10"}


def test_ieee_754_and_numpy_sanitization_in_export_and_data_node() -> None:
    payload: dict[str, Any] = {
        "nan_val": float("nan"),
        "pos_inf": float("inf"),
        "neg_inf": float("-inf"),
        "none_val": None,
        "dec_nan": decimal.Decimal("NaN"),
        "dec_inf": decimal.Decimal("-Infinity"),
        "np_float": np.float64(3.25),
        "np_nan": np.float64(np.nan),
        "np_inf": np.float64(np.inf),
        "np_int": np.int64(7),
        "np_bool": np.bool_(True),
        "np_arr": np.array([1.0, np.nan, -np.inf, 2.5]),
        "pl_series": pl.Series("s", [0.5, float("inf")]),
        "nested": {"inner": [float("nan"), None, np.int32(4)]},
    }

    report = Report()
    tbl = report.table(
        "t1",
        "Sanitized Table",
        columns=[TableColumn(key="a", label="A", type="number")],
        rows=[{"a": 1.0}],
        export=payload,
    )
    dn = report.data("d1", payload, title="Sanitized Data")

    expected = {
        "nan_val": "NaN",
        "pos_inf": "Inf",
        "neg_inf": "-Inf",
        "none_val": None,
        "dec_nan": "NaN",
        "dec_inf": "-Inf",
        "np_float": 3.25,
        "np_nan": "NaN",
        "np_inf": "Inf",
        "np_int": 7,
        "np_bool": True,
        "np_arr": [1.0, "NaN", "-Inf", 2.5],
        "pl_series": [0.5, "Inf"],
        "nested": {"inner": ["NaN", None, 4]},
    }
    assert tbl.export == expected
    assert dn.data == expected
    assert isinstance(dn.data["np_int"], int) and not isinstance(dn.data["np_int"], bool)
    assert isinstance(dn.data["np_bool"], bool)

    doc = assert_valid_document(report.to_document())
    raw = doc.model_dump_json()
    # Strictly RFC 8259 compliant (no bare NaN / Infinity tokens)
    json.dumps(json.loads(raw), allow_nan=False)

    reloaded = ResultDocument.model_validate_json(raw)
    assert isinstance(reloaded.nodes[1], DataNode)
    assert reloaded.nodes[1].type == "data"
    assert reloaded.nodes[1].data == expected


def test_data_node_inline_and_arrow_ipc_sidecar_eager_and_lazy(tmp_path: Path) -> None:
    report = Report()

    # 1. Compact inline DataNode
    d_inline = report.data(
        "assumptions",
        {"normalityViolated": True, "p": 0.012, "recommendedTest": "mann_whitney"},
        title="Assumptions",
    )
    assert isinstance(d_inline, DataNode)
    assert d_inline.type == "data"
    assert d_inline.dataRef is None
    assert d_inline.data == {
        "normalityViolated": True,
        "p": 0.012,
        "recommendedTest": "mann_whitney",
    }

    # 2. Polars eager DataFrame -> LZ4 Arrow IPC Feather sidecar
    draws_df = pl.DataFrame(
        {
            "draw": [1, 2, 3, 4],
            "delta": [0.42, 0.51, float("nan"), 0.39],
            "chain": pl.Series("chain", ["c1", "c1", "c2", "c2"], dtype=pl.Enum(["c1", "c2"])),
        }
    )
    d_eager = report.data(
        "posterior/draws",
        {"nDraws": 4, "nChains": 2},
        title="Posterior Draws",
        df=draws_df,
        output_dir=tmp_path,
    )
    assert d_eager.dataRef is not None
    assert d_eager.dataRef.startswith("data_posterior_draws_")
    assert d_eager.dataRef.endswith(".arrow")
    sidecar_path = tmp_path / d_eager.dataRef
    assert sidecar_path.is_file()
    loaded = pl.read_ipc(sidecar_path)
    assert loaded.height == 4
    assert loaded["draw"].to_list() == [1, 2, 3, 4]
    assert math.isnan(loaded["delta"][2])
    assert loaded["chain"].cast(pl.String).to_list() == ["c1", "c1", "c2", "c2"]

    # 3. Polars LazyFrame -> materialized & written to LZ4 Arrow IPC Feather sidecar
    lazy_df = draws_df.lazy().filter(pl.col("draw") <= 2)
    d_lazy = report.data(
        "posterior_subset",
        df=lazy_df,
        output_dir=tmp_path,
    )
    assert d_lazy.data == {}
    assert d_lazy.dataRef is not None
    loaded_lazy = pl.read_ipc(tmp_path / d_lazy.dataRef)
    assert loaded_lazy.height == 2
    assert loaded_lazy["draw"].to_list() == [1, 2]

    # 4. Explicit data_ref takes precedence over df
    d_explicit = report.data(
        "prebuilt",
        {"source": "external"},
        data_ref="custom/my_matrix.arrow",
        df=draws_df,
        output_dir=tmp_path,
    )
    assert d_explicit.dataRef == "custom/my_matrix.arrow"

    doc = assert_valid_document(report.to_document())
    reloaded = ResultDocument.model_validate_json(doc.model_dump_json())
    assert [n.id for n in reloaded.nodes] == [
        "assumptions",
        "posterior/draws",
        "posterior_subset",
        "prebuilt",
    ]
    assert all(isinstance(n, DataNode) for n in reloaded.nodes)


def test_assert_no_leaked_tokens_checks_export_and_data_node_keys_and_values() -> None:
    tok = "jasp_enc_hex_" + "My Score (%)".encode("utf-8").hex() + "_end"

    # Clean document passes
    clean_rep = Report()
    clean_rep.table(
        "t",
        "Clean",
        columns=[TableColumn(key="v", label="V", type="string")],
        rows=[{"v": "My Score (%)"}],
        export={"variable": "My Score (%)", "name": "My Score (%)"},
    )
    clean_rep.data(
        "summary",
        {"variables": ["My Score (%)"], "byVar": {"My Score (%)": 0.04}, "key": "My Score (%)"},
    )
    assert_no_leaked_tokens(clean_rep.to_document(), check_ids=True)

    # 1. Leaked token in node.export value (including structural-named key "name")
    for bad_export in (
        {"variable": tok},
        {"name": tok},
        {"key": tok},
        {"nested": {"col": [tok]}},
        {tok: 0.05},
    ):
        rep = Report()
        rep.table(
            "t",
            "Table",
            columns=[TableColumn(key="v", label="V", type="string")],
            rows=[{"v": "ok"}],
            export=bad_export,
        )
        with pytest.raises(AssertionError, match="Leaked D11 token"):
            assert_no_leaked_tokens(rep.to_document(), check_ids=True)

    # 2. Leaked token in DataNode.data value or key (including structural-named keys)
    for bad_data in (
        {"dependent": [tok]},
        {"name": tok},
        {"field": tok},
        {"byVar": {tok: 0.01}},
        {tok: True},
    ):
        rep = Report()
        rep.data("summary", bad_data)
        with pytest.raises(AssertionError, match="Leaked D11 token"):
            assert_no_leaked_tokens(rep.to_document(), check_ids=True)

    # 3. Raw DataNode.id with token is auto-slugged by Report.data(), and raw dict is caught
    rep_slug = Report()
    dn_slug = rep_slug.data(f"summary/{tok}", {"ok": True})
    assert "jasp_enc_hex_" not in dn_slug.id
    assert_no_leaked_tokens(rep_slug.to_document(), check_ids=True)

    raw_bad = {"schemaVersion": "neo-v2", "status": "complete", "nodes": [{"type": "data", "id": f"bad/{tok}", "status": "complete", "data": {}}]}
    with pytest.raises(AssertionError, match="Leaked D11 token"):
        assert_no_leaked_tokens(raw_bad, check_ids=True)


def test_analysis_run_with_export_and_data_node_encoded(tmp_path: Path) -> None:
    class _Opts(jasp.OptionsModel):
        col: str

    @jasp.analysis("ExportAndDataDemo")
    def demo(data: jasp.Dataset, opts: _Opts) -> jasp.Report:
        disp = data.display_name(opts.col)
        s = data.select([opts.col]).to_polars().get_column(opts.col)
        mean_val = float(s.mean())
        r = jasp.Report()
        r.plot(
            f"plots/dist/{opts.col}",
            f"Distribution — {disp}",
            {"mark": "bar", "data": {"values": [{"x": 1, "y": mean_val}]}},
            export={"variable": disp, "mean": mean_val, "badFloat": float("nan")},
        )
        r.data(
            "summary",
            {"variable": disp, "mean": mean_val, "n": int(s.len())},
            title="Summary Data",
            df=pl.DataFrame({"val": s.to_list()}),
        )
        return r

    res = jasp.testing.run(
        demo,
        {"Score (%)": [10.0, 20.0, 30.0]},
        {"col": "Score (%)"},
        encoded=True,
        tmp_path=tmp_path,
    )
    dn = res.data("summary")
    assert dn.data == {"variable": "Score (%)", "mean": 20.0, "n": 3}
    assert dn.dataRef is not None
    sidecar = tmp_path / "results" / dn.dataRef
    assert sidecar.is_file()
    assert pl.read_ipc(sidecar)["val"].to_list() == [10.0, 20.0, 30.0]

    plot_node = next(n for n in res.document.nodes if n.type == "plot")
    assert plot_node.export == {"variable": "Score (%)", "mean": 20.0, "badFloat": "NaN"}
    assert_no_leaked_tokens(res.document, check_ids=True)
