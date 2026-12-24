"""Tests for Stage 1 declarative analysis data outputs (columns, datasets, 0-input analyses)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import polars as pl
import pytest

import jasp
from jasp.worker import _execute_work_item_with_stats


class _ResidOpts(jasp.OptionsModel):
    y: str
    x: str
    save_residuals: bool = True
    save_predicted: bool = False


class _SimOpts(jasp.OptionsModel):
    n: int = 12
    seed: int = 42
    title: str = "Simulated Sample"


@jasp.analysis("LinearFit")
def _linear_fit(data: jasp.Dataset, opts: _ResidOpts) -> jasp.Report:
    report = jasp.Report()
    df = data.select([opts.y, opts.x]).to_polars(include_row_id=True).drop_nulls()
    slope = 2.0
    fitted = df[opts.x] * slope
    resid = df[opts.y] - fitted

    if opts.save_residuals:
        report.output_column(
            "residuals",
            name=f"{opts.y} Residuals",
            values=resid,
            row_ids=df["__row_id"],
            column_type="scale",
            description=f"OLS residuals for {opts.y}",
        )
    if opts.save_predicted:
        report.output_columns(
            pl.DataFrame({"Predicted": fitted, "Bucket": ["low" if v < 5 else "high" for v in fitted.to_list()]}),
            key_prefix="fit_",
            row_ids=df["__row_id"],
            column_types={"Predicted": "scale", "Bucket": "ordinal"},
            levels={"Bucket": ["low", "high"]},
            labels={"Bucket": {"low": "Low Score", "high": "High Score"}},
        )
    return report


@jasp.analysis("SimulateData")
def _simulate_data(opts: _SimOpts) -> jasp.Report:
    report = jasp.Report()
    df = pl.DataFrame(
        {
            "id": list(range(1, opts.n + 1)),
            "x": [float(i) * 1.5 for i in range(opts.n)],
            "group": ["A" if i % 2 == 0 else "B" for i in range(opts.n)],
        }
    )
    report.output_dataset(
        "simulated",
        title=opts.title,
        description="Synthetic benchmark dataset",
        data=df,
        column_types={"id": "scale", "x": "scale", "group": "nominal"},
        levels={"group": ["A", "B"]},
        labels={"group": {"A": "Control", "B": "Treatment"}},
        column_descriptions={"x": "Simulated predictor"},
        empty_values={"group": ["MISSING"]},
    )
    return report


def test_sparse_column_output_with_row_ids_and_metadata() -> None:
    raw = {
        "y": [2.5, None, 6.2, 8.1, None],
        "x": [1.0, 2.0, 3.0, 4.0, 5.0],
    }
    res = jasp.testing.run(
        _linear_fit,
        raw,
        {"y": "y", "x": "x", "save_residuals": True, "save_predicted": True},
        dataset_id="ds-1",
    )

    assert res.data_outputs is not None
    cols = {c["output_key"]: c for c in res.data_outputs["columns"]}
    assert set(cols.keys()) == {"residuals", "fit_Predicted", "fit_Bucket"}

    # Sparse row_id column preserves non-null indices [0, 2, 3].
    resid_frame = res.output_column_frame("residuals")
    assert resid_frame.columns == ["__row_id", "value"]
    assert resid_frame["__row_id"].to_list() == [0, 2, 3]
    assert resid_frame["value"].to_list() == pytest.approx([0.5, 0.2, 0.1])

    # Structured `jasp-table-v3` ColumnDescriptor on ordinal Bucket column + pl.Enum loaded cleanly.
    bucket_df = res.output_column_tables["fit_Bucket"]
    assert isinstance(bucket_df, pl.DataFrame)
    assert isinstance(bucket_df.schema["value"], pl.Enum)
    assert bucket_df.schema["value"].categories.to_list() == ["low", "high"]

    bucket_desc = res.output_column_descriptor("fit_Bucket")
    assert bucket_desc["display_name"] == "Bucket"
    assert bucket_desc["measure"] == "ordinal"
    assert bucket_desc["data_type"] == "dictionary"
    assert bucket_desc["levels"] == ["low", "high"]
    assert bucket_desc["labels"] == {"low": "Low Score", "high": "High Score"}
    assert "levels_blob" not in bucket_desc

    # ColumnOutputNode card was emitted and validated.
    card = res.node("output_column/residuals")
    assert isinstance(card, jasp.ColumnOutputNode)
    assert card.outputKey == "residuals"
    assert card.columnName == "y Residuals"
    assert card.nonNullCount == 3
    assert card.totalRows == 5
    assert cols["residuals"]["row_id_column"] == "__row_id"
    assert cols["residuals"]["content_hash"]


def test_encoded_d11_column_output_decodes_display_name() -> None:
    raw = {
        "Reaction Time": [2.5, 4.1, 6.2],
        "Trial Index": [1.0, 2.0, 3.0],
    }
    res = jasp.testing.run(
        _linear_fit,
        raw,
        {"y": "Reaction Time", "x": "Trial Index", "save_residuals": True},
        encoded=True,
    )
    assert res.data_outputs is not None
    col_spec = res.data_outputs["columns"][0]
    assert col_spec["display_name"] == "Reaction Time Residuals"
    assert "jasp_enc_hex_" not in col_spec["display_name"]

    card = res.node("output_column/residuals")
    assert isinstance(card, jasp.ColumnOutputNode)
    assert card.columnName == "Reaction Time Residuals"
    assert card.description == "OLS residuals for Reaction Time"


def test_view_aligned_filtered_v3_manifest_passes_base_row_path_and_rev(tmp_path: Path) -> None:
    # Build a filtered `jasp-table-v3` view manifest: 5 base rows (row_rev=7), 3 active rows [1, 3, 4].
    cols_dir = tmp_path / "cols"
    rows_dir = tmp_path / "rows"
    cols_dir.mkdir(parents=True)
    rows_dir.mkdir(parents=True)
    col_path = cols_dir / "c0.arrow"
    row_path = rows_dir / "r0.arrow"
    pl.DataFrame({"c0": [10.0, 20.0, 30.0]}).write_ipc(col_path, compression="lz4")
    pl.DataFrame({"__base_row": pl.Series([1, 3, 4], dtype=pl.Int32)}).write_ipc(row_path, compression="lz4")

    manifest_path = tmp_path / "view_v3.json"
    manifest_path.write_text(
        json.dumps(
            {
                "format_version": "jasp-table-v3",
                "kind": "view",
                "dataset_id": "ds-9",
                "dataset_uid": "uid-9",
                "revision": 4,
                "rows": 3,
                "row_rev": 7,
                "columns": [
                    {
                        "name": "x_scale",
                        "display_name": "x",
                        "measure": "scale",
                        "data_type": "float64",
                        "nullable": True,
                        "col_hash": "ch-x",
                        "blob": "cols/c0.arrow",
                        "blob_col": "c0",
                        "view": {"source_token": "x", "cast": "scale"},
                    }
                ],
                "view": {
                    "view_id": "v1",
                    "row_mask_hash": "rmh-1",
                    "base_row": {
                        "blob": "rows/r0.arrow",
                        "blob_col": "__base_row",
                        "base_rows": 5,
                        "base_row_rev": 7,
                    },
                    "spec": {},
                },
            }
        ),
        encoding="utf-8",
    )
    ds = jasp.Dataset(manifest_path, dataset_id="ds-9")
    assert ds.num_rows == 3
    assert ds.base_rows == 5
    assert ds.base_row_rev == 7

    # include_row_id reads __base_row [1, 3, 4] cleanly!
    df_with_ids = ds.select(["x"]).to_polars(include_row_id=True)
    assert df_with_ids["__row_id"].to_list() == [1, 3, 4]

    @jasp.analysis("ViewAlignedOut")
    def _view_aligned(d: jasp.Dataset, _opts: dict) -> jasp.Report:
        rep = jasp.Report()
        vals = d.select(["x"]).to_polars()["x"] * 2.0
        # View-aligned without explicit row_ids -> attaches base_row_path automatically!
        rep.output_column("doubled", name="Doubled", values=vals)
        return rep

    res = jasp.testing.run(_view_aligned, ds, {})
    assert res.data_outputs is not None
    spec = res.data_outputs["columns"][0]
    assert spec["target_dataset_id"] == "ds-9"
    assert spec["base_row_path"] == str(row_path.resolve())
    assert spec["expected_row_rev"] == 7
    assert "row_id_column" not in spec


def test_zero_input_analysis_dataset_output_and_worker_envelope(tmp_path: Path) -> None:
    res = jasp.testing.run(_simulate_data, None, {"n": 8, "title": "Monte Carlo"})
    assert res.data_outputs is not None
    assert len(res.data_outputs["datasets"]) == 1
    ds_spec = res.data_outputs["datasets"][0]
    assert ds_spec["output_key"] == "simulated"
    assert ds_spec["title"] == "Monte Carlo"
    assert ds_spec["content_hash"]

    sim_df = res.output_dataset("simulated")
    assert sim_df.shape == (8, 3)
    assert sim_df.columns == ["id", "x", "group"]

    # Check structured `ColumnDescriptor` metadata emitted in `data_outputs` + `pl.Enum` promotion!
    sim_tbl = res.output_dataset_tables["simulated"]
    assert isinstance(sim_tbl, pl.DataFrame)
    assert isinstance(sim_tbl.schema["group"], pl.Enum)
    assert sim_tbl.schema["group"].categories.to_list() == ["A", "B"]

    desc_by_name = res.output_dataset_descriptor_map("simulated")
    g_desc = desc_by_name["group"]
    assert g_desc["measure"] == "nominal"
    assert g_desc["data_type"] == "dictionary"
    assert g_desc["levels"] == ["A", "B"]
    assert g_desc["labels"] == {"A": "Control", "B": "Treatment"}
    assert g_desc["empty_values"] == ["MISSING"]
    assert desc_by_name["x"]["description"] == "Simulated predictor"

    # Check DatasetOutputNode card & mini preview.
    card = res.node("output_dataset/simulated")
    assert isinstance(card, jasp.DatasetOutputNode)
    assert card.rows == 8
    assert card.cols == 3
    assert card.preview is not None
    assert card.preview.columns == ["id", "x", "group"]
    assert len(card.preview.rows) == 5

    # Check worker._execute_work_item_with_stats emits data_outputs for 0-input work.
    mod = jasp.JaspModule(name="jaspSim", version="0.1.0", analyses={"SimulateData": _simulate_data})
    out_dir = tmp_path / "results_0"
    work = {
        "work_id": "a7",
        "revision": 0,
        "dataset_ids": [],
        "output_dir": str(out_dir),
        "payload": {
            "module": "jaspSim",
            "analysis": "SimulateData",
            "options": {"n": 6, "title": "Worker Sim"},
        },
    }
    status, doc_dict, mod_ver, _stats, data_outputs = _execute_work_item_with_stats(
        work,
        {"jaspSim": mod},
        cancel_event=threading.Event(),
        use_cache=False,
    )
    assert status == "complete"
    assert mod_ver == "0.1.0"
    assert data_outputs is not None
    assert len(data_outputs["datasets"]) == 1
    staged_file = out_dir / data_outputs["datasets"][0]["staging_path"]
    assert staged_file.is_file()
    staged_df = pl.read_ipc(staged_file)
    assert staged_df.height == 6
    # Verify pure Arrow IPC bytes carry ZERO `jasp:*` headers!
    assert b"jasp:" not in staged_file.read_bytes()


def test_content_hash_determinism_and_length_mismatch_error() -> None:
    raw = {"y": [1.0, 2.0, 3.0], "x": [1.0, 2.0, 3.0]}
    r1 = jasp.testing.run(_linear_fit, raw, {"y": "y", "x": "x"})
    r2 = jasp.testing.run(_linear_fit, raw, {"y": "y", "x": "x"})
    assert r1.data_outputs is not None and r2.data_outputs is not None
    assert r1.data_outputs["columns"][0]["content_hash"] == r2.data_outputs["columns"][0]["content_hash"]

    @jasp.analysis("BadLen")
    def _bad_len(data: jasp.Dataset, _opts: dict) -> jasp.Report:
        rep = jasp.Report()
        rep.output_column("bad", name="Bad", values=[1.0, 2.0])  # base dataset has 3 rows!
        return rep

    with pytest.raises(ValueError, match="does not match base dataset row count"):
        jasp.testing.run(_bad_len, raw, {})


class _JoinOpts(jasp.OptionsModel):
    left_key: str = ""
    right_key: str = ""
    how: str = "inner"
    attach_match_flag: bool = False


@jasp.analysis("JoinTwo")
def _join_two(datasets: dict[str, jasp.Dataset], opts: _JoinOpts) -> jasp.Report:
    report = jasp.Report()
    left = datasets["left"]
    right = datasets["right"]
    lk_disp = left.display_name(opts.left_key)
    rk_disp = right.display_name(opts.right_key)

    ldf = left.to_polars(display_names=True)
    rdf = right.to_polars(display_names=True)
    joined = ldf.join(rdf, left_on=lk_disp, right_on=rk_disp, how=opts.how, suffix="_right")  # type: ignore[arg-type]

    report.callout(
        "join_summary",
        f"Joined {opts.left_key} with {opts.right_key} -> {joined.height} rows.",
        level="info",
    )
    report.output_dataset("joined", title="Joined Output", data=joined)
    if opts.attach_match_flag:
        right_keys = set(rdf.get_column(rk_disp).to_list())
        matched = [1 if v in right_keys else 0 for v in ldf.get_column(lk_disp).to_list()]
        report.output_column(
            "matched_flag",
            name="Has Match",
            values=matched,
            target="left",
            column_type="nominal",
        )
    return report


def test_multi_dataset_named_slots_d11_decoding_and_worker_envelope(tmp_path: Path) -> None:
    assert _join_two.__jasp_analysis__.input_mode == "multi"

    left_tbl = {"Customer ID": [1, 2, 3], "Spend ($)": [10.0, 20.0, 30.0]}
    right_tbl = {"Acct Key": [2, 3, 4], "Tier": ["Gold", "Silver", "Bronze"]}

    # Run with encoded=True: both left & right use D11 jasp_enc_hex_* tokens!
    res = jasp.testing.run(
        _join_two,
        {"left": left_tbl, "right": right_tbl},
        {"leftKey": "Customer ID", "rightKey": "Acct Key", "how": "inner", "attachMatchFlag": True},
        encoded=True,
    )
    # D11 decoding across BOTH input datasets decodes callout text cleanly!
    callout = res.node("join_summary")
    assert isinstance(callout, jasp.CalloutNode)
    assert "Customer ID" in callout.content
    assert "Acct Key" in callout.content
    assert "jasp_enc_hex_" not in callout.content

    # Output dataset has decoded human-readable column names!
    joined_df = res.output_dataset("joined")
    assert joined_df.height == 2
    assert set(joined_df.columns) == {"Customer ID", "Spend ($)", "Tier"}

    # `target="left"` resolved to the left slot's dataset_id and staged the column!
    assert res.data_outputs is not None
    assert len(res.data_outputs["columns"]) == 1
    assert res.data_outputs["columns"][0]["target_dataset_id"].endswith("-left")
    assert res.output_column("matched_flag").to_list() == [0, 1, 1]

    # Worker envelope with `dataset_slots` (distinct datasets AND self-join).
    left_ds = jasp.Dataset.from_polars(
        pl.DataFrame({"id": [1, 2], "a": [10.0, 20.0]}), tmp_path / "left.json", dataset_id="ds-1"
    )
    right_ds = jasp.Dataset.from_polars(
        pl.DataFrame({"id": [2, 3], "b": [200.0, 300.0]}), tmp_path / "right.json", dataset_id="ds-2"
    )
    left_path = left_ds.path
    right_path = right_ds.path

    mod = jasp.JaspModule(name="jaspJoinTest", version="0.1.0", analyses={"JoinTwo": _join_two})
    out_dir = tmp_path / "results_join"
    work = {
        "work_id": "a-join",
        "revision": 1,
        "dataset_ids": ["ds-1", "ds-2"],
        "dataset_slots": {"left": "ds-1", "right": "ds-2"},
        "dataset_paths": {"ds-1": str(left_path), "ds-2": str(right_path)},
        "output_dir": str(out_dir),
        "payload": {
            "module": "jaspJoinTest",
            "analysis": "JoinTwo",
            "options": {"leftKey": "id", "rightKey": "id", "how": "inner"},
        },
    }
    status, _doc, _ver, _stats, data_outputs = _execute_work_item_with_stats(
        work,
        {"jaspJoinTest": mod},
        cancel_event=threading.Event(),
        use_cache=False,
    )
    assert status == "complete"
    assert data_outputs is not None and len(data_outputs["datasets"]) == 1

    # Self-join (`left` = ds-1, `right` = ds-1) shares one Dataset handle cleanly.
    out_dir_self = tmp_path / "results_self"
    self_work = {
        "work_id": "a-self",
        "revision": 1,
        "dataset_ids": ["ds-1"],
        "dataset_slots": {"left": "ds-1", "right": "ds-1"},
        "dataset_paths": {"ds-1": str(left_path)},
        "output_dir": str(out_dir_self),
        "payload": {
            "module": "jaspJoinTest",
            "analysis": "JoinTwo",
            "options": {"leftKey": "id", "rightKey": "id", "how": "inner"},
        },
    }
    status2, _doc2, _ver2, _stats2, data_outputs2 = _execute_work_item_with_stats(
        self_work,
        {"jaspJoinTest": mod},
        cancel_event=threading.Event(),
        use_cache=False,
    )
    assert status2 == "complete"
    assert data_outputs2 is not None and len(data_outputs2["datasets"]) == 1


def test_output_commit_mode_spec_and_validation() -> None:
    @jasp.analysis("CommitModes")
    def _commit_modes(data: jasp.Dataset, _opts: dict) -> jasp.Report:
        rep = jasp.Report()
        rep.output_column("c_auto", name="Auto Col", values=[1.0, 2.0])
        rep.output_column("c_manual", name="Manual Col", values=[3.0, 4.0], commit="manual")
        rep.output_columns({"m1": [5.0, 6.0]}, commit="manual")
        rep.output_dataset("d_auto", title="Auto DS", data={"a": [1, 2]})
        rep.output_dataset("d_manual", title="Manual DS", data={"a": [3, 4]}, commit="manual")
        return rep

    res = jasp.testing.run(_commit_modes, {"x": [1.0, 2.0]}, {})
    assert res.data_outputs is not None
    cols = {c["output_key"]: c["commit"] for c in res.data_outputs["columns"]}
    ds = {d["output_key"]: d["commit"] for d in res.data_outputs["datasets"]}
    assert cols == {"c_auto": "auto", "c_manual": "manual", "m1": "manual"}
    assert ds == {"d_auto": "auto", "d_manual": "manual"}

    rep = jasp.Report()
    with pytest.raises(ValueError, match="invalid commit"):
        rep.output_dataset("bad", title="Bad", data={"a": [1]}, commit="ask")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid commit"):
        rep.output_column("bad", name="Bad", values=[1.0], target="ds-1", commit="ask")  # type: ignore[arg-type]
