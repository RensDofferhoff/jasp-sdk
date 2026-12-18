"""Tests for opt-in `@jasp.step` limits, `jasp.check_limit`, `report.optional`, and worker `limitOverrides`."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from pydantic import BaseModel

import jasp
from jasp.module import JaspModule
from jasp.worker import execute_work_item


def _make_dataset(tmp_path: Path, n_rows: int = 100, n_cols: int = 3) -> jasp.Dataset:
    df = pl.DataFrame({f"x{i}": list(range(n_rows)) for i in range(n_cols)})
    return jasp.Dataset.from_polars(df, tmp_path / f"ds_{n_rows}_{n_cols}.arrow")


def test_step_limits_default_unlimited_and_opt_in_max_rows_cols_cells(tmp_path: Path) -> None:
    ds = _make_dataset(tmp_path, n_rows=200, n_cols=4)
    view = ds.select(["x0", "x1", "x2", "x3"])
    assert ds.num_rows == 200
    assert ds.num_cols == 4
    assert view.num_rows == 200
    assert view.num_cols == 4

    calls = {"unlimited": 0, "rows": 0, "cols": 0, "cells": 0}

    @jasp.step
    def unlimited_step(sub: jasp.DatasetView) -> int:
        calls["unlimited"] += 1
        return sub.num_rows

    @jasp.step(max_rows=50, title="Scatter Plot")
    def limited_rows_step(sub: jasp.DatasetView) -> int:
        calls["rows"] += 1
        return sub.num_rows

    @jasp.step(max_cols=2, title="Pair Plot")
    def limited_cols_step(sub: jasp.DatasetView) -> int:
        calls["cols"] += 1
        return sub.num_cols

    @jasp.step(max_cells=500, title="Heatmap")
    def limited_cells_step(sub: jasp.DatasetView) -> int:
        calls["cells"] += 1
        return sub.num_rows * sub.num_cols

    # Unlimited default runs normally.
    assert unlimited_step(view) == 200
    assert calls["unlimited"] == 1

    # Opt-in limits fire BEFORE executing the step body.
    with pytest.raises(jasp.StepLimitExceeded) as exc_rows:
        limited_rows_step(view)
    assert exc_rows.value.step_id == "limited_rows_step"
    assert exc_rows.value.title == "Scatter Plot"
    assert exc_rows.value.metric == "rows"
    assert exc_rows.value.actual == 200
    assert exc_rows.value.limit == 50
    assert exc_rows.value.overridable is True
    assert calls["rows"] == 0

    with pytest.raises(jasp.StepLimitExceeded) as exc_cols:
        limited_cols_step(view)
    assert exc_cols.value.metric == "columns"
    assert exc_cols.value.actual == 4
    assert exc_cols.value.limit == 2
    assert calls["cols"] == 0

    with pytest.raises(jasp.StepLimitExceeded) as exc_cells:
        limited_cells_step(view)
    assert exc_cells.value.metric == "cells"
    assert exc_cells.value.actual == 800
    assert exc_cells.value.limit == 500
    assert calls["cells"] == 0


def test_report_optional_keeps_rest_of_analysis_and_supports_override(tmp_path: Path) -> None:
    ds = _make_dataset(tmp_path, n_rows=120, n_cols=2)
    executed = {"summary": 0, "scatter": 0}

    @jasp.step
    def compute_summary(sub: jasp.DatasetView) -> float:
        executed["summary"] += 1
        return float(sub.to_polars()["x0"].mean())

    @jasp.step(max_rows=50, limit_id="scatter_plot", title="Scatter Plot")
    def compute_scatter(sub: jasp.DatasetView) -> int:
        executed["scatter"] += 1
        return sub.to_polars().height

    class DemoOptions(BaseModel):
        showScatter: bool = True

    @jasp.analysis("DemoAnalysis")
    def demo_analysis(data: jasp.Dataset, opts: DemoOptions) -> jasp.Report:
        report = jasp.Report()
        sub = data.select(["x0", "x1"])
        mean_val = compute_summary(sub)
        report.table(
            "summary",
            "Summary",
            columns=[jasp.TableColumn(key="mean", label="Mean")],
            rows=[{"mean": mean_val}],
        )
        if opts.showScatter:
            with report.optional("plots/scatter"):
                n_pts = compute_scatter(sub)
                report.text("plots/scatter", f"Rendered {n_pts} points", title="Scatter Plot")
        return report

    cas = jasp.LocalDiskCas(tmp_path / ".cas")

    # Run 1: scatter skipped with inline warning card, summary table still completes!
    out1 = jasp.run_analysis(demo_analysis, ds, {"showScatter": True}, cache=cas, cas_threshold_ms=0.0)
    assert executed == {"summary": 1, "scatter": 0}
    nodes1 = {n.id: n for n in out1.document.nodes}
    assert nodes1["summary"].type == "table"
    scatter_node = nodes1["plots/scatter"]
    assert scatter_node.type == "callout"
    assert scatter_node.level == "warning"
    assert scatter_node.title == "Scatter Plot"
    assert scatter_node.limitInfo is not None
    assert scatter_node.limitInfo.stepId == "scatter_plot"
    assert scatter_node.limitInfo.metric == "rows"
    assert scatter_node.limitInfo.actual == 120
    assert scatter_node.limitInfo.limit == 50
    assert scatter_node.limitInfo.overridable is True

    # Run 2: user clicks "Run anyway" (limit_overrides=["scatter_plot"]).
    # Summary hits CAS cache (not recomputed!), scatter now runs!
    out2 = jasp.run_analysis(
        demo_analysis,
        ds,
        {"showScatter": True},
        cache=cas,
        cas_threshold_ms=0.0,
        limit_overrides=["scatter_plot"],
    )
    assert executed == {"summary": 1, "scatter": 1}
    nodes2 = {n.id: n for n in out2.document.nodes}
    assert nodes2["summary"].type == "table"
    assert nodes2["plots/scatter"].type == "text"
    assert "120 points" in nodes2["plots/scatter"].content


def test_combinatorial_check_limit_top_level_and_hard_non_overridable(tmp_path: Path) -> None:
    ds = _make_dataset(tmp_path, n_rows=20, n_cols=2)

    @jasp.step(limit_id="model_space", title="Model Comparison")
    def fit_models(n_models: int, *, hard: bool = False) -> int:
        jasp.check_limit("models", n_models, 100, overridable=not hard)
        return n_models

    class Opts(BaseModel):
        nModels: int = 256
        hard: bool = False

    @jasp.analysis("CombinatorialDemo")
    def combinatorial_demo(data: jasp.Dataset, opts: Opts) -> jasp.Report:
        report = jasp.Report()
        n = fit_models(opts.nModels, hard=opts.hard)
        report.text("ok", f"Fitted {n} models")
        return report

    # Top-level uncaught StepLimitExceeded becomes a warning CalloutNode in ResultDocument.
    out_warn = jasp.run_analysis(combinatorial_demo, ds, {"nModels": 256})
    assert out_warn.document.status == "complete"
    assert len(out_warn.document.nodes) == 1
    node = out_warn.document.nodes[0]
    assert node.type == "callout"
    assert node.level == "warning"
    assert node.limitInfo is not None
    assert node.limitInfo.stepId == "model_space"
    assert node.limitInfo.metric == "models"
    assert node.limitInfo.actual == 256
    assert node.limitInfo.limit == 100
    assert node.limitInfo.overridable is True

    # Overriding via options["overrideLimits"] allows it through.
    out_ok = jasp.run_analysis(
        combinatorial_demo,
        ds,
        {"nModels": 256, "overrideLimits": ["model_space"]},
    )
    assert out_ok.document.nodes[0].type == "text"
    assert "256 models" in out_ok.document.nodes[0].content

    # Non-overridable hard limit cannot be bypassed even with overrideLimits=["*"].
    out_hard = jasp.run_analysis(
        combinatorial_demo,
        ds,
        {"nModels": 256, "hard": True},
        limit_overrides=["*"],
    )
    node_hard = out_hard.document.nodes[0]
    assert node_hard.type == "callout"
    assert node_hard.limitInfo is not None
    assert node_hard.limitInfo.overridable is False


def test_worker_forwards_payload_limit_overrides(tmp_path: Path) -> None:
    ds = _make_dataset(tmp_path, n_rows=100, n_cols=2)

    @jasp.step(max_rows=20, limit_id="heavy_plot", title="Heavy Plot")
    def heavy_plot(sub: jasp.DatasetView) -> int:
        return sub.num_rows

    @jasp.analysis("WorkerLimitTest")
    def worker_limit_test(data: jasp.Dataset, opts: dict[str, Any]) -> jasp.Report:
        report = jasp.Report()
        with report.optional("plot"):
            n = heavy_plot(data.select(["x0"]))
            report.text("plot", f"plotted {n}")
        return report

    mod = JaspModule(name="demoMod", version="0.1.0", analyses={"WorkerLimitTest": worker_limit_test})
    work: dict[str, Any] = {
        "dataset_paths": {"ds-1": str(ds.path)},
        "payload": {
            "module": "demoMod",
            "analysis": "WorkerLimitTest",
            "options": {},
        },
    }

    status1, res1, _ = execute_work_item(work, {"demoMod": mod}, cancel_event=threading.Event())
    assert status1 == "complete"
    assert res1["nodes"][0]["type"] == "callout"
    assert res1["nodes"][0]["limitInfo"]["stepId"] == "heavy_plot"

    work["payload"]["limitOverrides"] = ["heavy_plot"]
    status2, res2, _ = execute_work_item(work, {"demoMod": mod}, cancel_event=threading.Event())
    assert status2 == "complete"
    assert res2["nodes"][0]["type"] == "text"
    assert res2["nodes"][0]["content"] == "plotted 100"


def test_report_plot_serializes_altair_chart_above_5000_rows():
    alt = pytest.importorskip("altair")
    df = pl.DataFrame({"x": list(range(6_000)), "y": list(range(6_000))})
    chart = alt.Chart(df).mark_circle().encode(x="x:Q", y="y:Q")
    report = jasp.Report()
    node = report.plot("big_scatter", "Big Scatter", chart)
    assert node.kind == "vega_lite"
    assert isinstance(node.spec, dict)
    assert "datasets" in node.spec


def test_report_plot_externalizes_large_data_to_arrow_sidecar(tmp_path: Path) -> None:
    alt = pytest.importorskip("altair")
    ds = _make_dataset(tmp_path, n_rows=10, n_cols=2)
    out_dir = tmp_path / "results_out"

    pts = pl.DataFrame(
        {
            "x": [float(i) for i in range(6_000)],
            "y": [float(i) * 0.5 for i in range(6_000)],
            "_row_id": list(range(6_000)),
        }
    )
    diag = pl.DataFrame({"x": [0.0, 6000.0], "y": [0.0, 3000.0]})
    orig_pts_chart = alt.Chart(pts).mark_circle().encode(x="x:Q", y="y:Q")
    orig_line_chart = alt.Chart(diag).mark_line().encode(x="x:Q", y="y:Q")
    layered = orig_pts_chart + orig_line_chart

    @jasp.analysis("ArrowSidecarDemo")
    def arrow_sidecar_demo(data: jasp.Dataset, opts: dict[str, Any]) -> jasp.Report:
        report = jasp.Report()
        report.plot("plots/qq/var1", "Q-Q Plot", layered)
        return report

    out = jasp.run_analysis(arrow_sidecar_demo, ds, {}, output_dir=out_dir)
    node = out.document.nodes[0]
    assert node.type == "plot" and node.kind == "vega_lite"
    assert node.rowCount == 6_002
    assert node.selectable is True

    # Large points layer externalized to Arrow IPC; tiny diagonal line stays inline.
    layers = node.spec["layer"]
    assert layers[0]["data"]["format"] == {"type": "arrow"}
    fname = layers[0]["data"]["url"]
    assert fname.endswith(".arrow")
    assert "/" not in fname
    arrow_path = out_dir / fname
    assert arrow_path.exists()
    loaded = pl.read_ipc(arrow_path)
    assert loaded.height == 6_000
    assert loaded["_row_id"].to_list()[:3] == [0, 1, 2]

    # Small diagonal layer stays inline in datasets (only 2 rows, below threshold).
    assert "datasets" in node.spec
    assert sum(len(v) for v in node.spec["datasets"].values()) == 2

    # Original Altair chart must remain unmutated.
    assert orig_pts_chart.data is pts


def test_worker_forwards_output_dir_for_arrow_plot_sidecars(tmp_path: Path) -> None:
    alt = pytest.importorskip("altair")
    ds = _make_dataset(tmp_path, n_rows=10, n_cols=2)
    out_dir = tmp_path / "worker_out"

    @jasp.analysis("WorkerArrowDemo")
    def worker_arrow_demo(data: jasp.Dataset, opts: dict[str, Any]) -> jasp.Report:
        df = pl.DataFrame({"x": list(range(3_500)), "y": list(range(3_500))})
        report = jasp.Report()
        report.plot("plots/scatter", "Scatter", alt.Chart(df).mark_circle().encode(x="x:Q", y="y:Q"))
        return report

    mod = JaspModule(name="demoMod", version="0.1.0", analyses={"WorkerArrowDemo": worker_arrow_demo})
    work: dict[str, Any] = {
        "dataset_paths": {"ds-1": str(ds.path)},
        "output_dir": str(out_dir),
        "payload": {
            "module": "demoMod",
            "analysis": "WorkerArrowDemo",
            "options": {},
        },
    }

    status, res, _ = execute_work_item(work, {"demoMod": mod}, cancel_event=threading.Event())
    assert status == "complete"
    plot_node = res["nodes"][0]
    assert plot_node["rowCount"] == 3_500
    assert plot_node["spec"]["data"]["format"] == {"type": "arrow"}
    fname = plot_node["spec"]["data"]["url"]
    assert (out_dir / fname).exists()
