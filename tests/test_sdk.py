"""Unit & integration tests for the `jasp-sdk` runtime, CAS, codecs, DatasetView, streaming, cancellation, and `jasp.testing`."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import polars as pl
import pytest
from pydantic import BaseModel, Field

import jasp
from jasp.cache import LocalDiskCas, decode_value, encode_value
from jasp.results import (
    CustomPlotNode,
    ResultDocument,
    TableColumn,
    TableNode,
    VegaLitePlotNode,
)


class _SampleModel(BaseModel):
    label: str
    value: float
    maybe_nan: float
    count: int = Field(ge=0)


class _OpaqueObject:
    def __init__(self, tag: str, payload: list[int]) -> None:
        self.tag = tag
        self.payload = payload

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _OpaqueObject)
            and self.tag == other.tag
            and self.payload == other.payload
        )


def test_tiered_codecs_roundtrip() -> None:
    """Every codec tier (Polars, NumPy, Pydantic w/ NaN, msgpack, pickle5) round-trips faithfully."""
    df = pl.DataFrame({"a": [1, 2, 3], "b": [1.5, float("nan"), -2.0], "c": ["x", "y", None]})
    blob, codec = encode_value(df)
    assert codec == "polars_arrow_lz4"
    df_out = decode_value(blob)
    assert isinstance(df_out, pl.DataFrame)
    assert df_out.schema == df.schema
    assert df_out["a"].to_list() == [1, 2, 3]
    assert math.isnan(df_out["b"][1])

    arr = np.linspace(0.0, 1.0, 2048, dtype=np.float64)
    blob, codec = encode_value(arr)
    assert codec == "numpy_npy"
    arr_out = decode_value(blob)
    assert np.array_equal(arr_out, arr)

    model = _SampleModel(label="mw", value=3.14, maybe_nan=float("nan"), count=7)
    blob, codec = encode_value(model)
    assert codec == "pydantic_msgpack_zstd"
    model_out = decode_value(blob)
    assert isinstance(model_out, _SampleModel)
    assert model_out.label == "mw"
    assert model_out.value == pytest.approx(3.14)
    assert math.isnan(model_out.maybe_nan)
    assert model_out.count == 7

    plain = {"k": [1, 2, 3], "ok": True, "nested": {"v": 2.5}}
    blob, codec = encode_value(plain)
    assert codec == "msgpack"
    assert decode_value(blob) == plain

    opaque = _OpaqueObject("custom", [4, 5, 6])
    blob, codec = encode_value(opaque)
    assert codec == "pickle5_zstd"
    assert decode_value(blob) == opaque


def test_dataset_view_projection_and_column_granular_fingerprints(tmp_path: Path) -> None:
    """Editing an unrelated column preserves DatasetView.fingerprint; editing selected col or filter invalidates."""
    df_v1 = pl.DataFrame(
        {
            "score": [10.0, 12.0, 14.0, 16.0],
            "group": ["A", "A", "B", "B"],
            "notes": ["ok", "ok", "ok", "ok"],
        }
    )
    ds_v1 = jasp.Dataset.from_polars(df_v1, tmp_path / "v1.json")

    view_v1 = ds_v1.select(["score", "group"])
    assert set(view_v1.to_polars().columns) == {"score", "group"}
    assert not hasattr(view_v1, "to_pyarrow")
    assert not hasattr(ds_v1, "to_pyarrow")

    # Enforced projection: attempting to narrow to an unselected column raises PermissionError.
    with pytest.raises(PermissionError):
        view_v1.select(["notes"])

    # Edit unrelated column `notes`: full dataset hash changes, projected view hash stays identical!
    df_v2 = df_v1.with_columns(pl.lit("edited-note").alias("notes"))
    ds_v2 = jasp.Dataset.from_polars(df_v2, tmp_path / "v2.json")
    view_v2 = ds_v2.select(["score", "group"])
    assert ds_v2.fingerprint != ds_v1.fingerprint
    assert view_v2.fingerprint == view_v1.fingerprint

    # Column selection order does not cause false cache misses.
    assert ds_v2.select(["group", "score"]).fingerprint == view_v1.fingerprint

    # Edit selected column `score`: projected view hash changes.
    df_v3 = df_v1.with_columns((pl.col("score") + 1.0).alias("score"))
    ds_v3 = jasp.Dataset.from_polars(df_v3, tmp_path / "v3.json")
    assert ds_v3.select(["score", "group"]).fingerprint != view_v1.fingerprint

    # Change active filter_hash: projected view hash changes.
    ds_v1_filtered = jasp.Dataset(tmp_path / "v1.json", filter_hash="score > 10")
    assert ds_v1_filtered.select(["score", "group"]).fingerprint != view_v1.fingerprint

    # Undo back to original data produces the exact same fingerprint again.
    ds_undo = jasp.Dataset.from_polars(df_v1, tmp_path / "undo.json")
    assert ds_undo.select(["score", "group"]).fingerprint == view_v1.fingerprint


def test_step_cache_policies_versioning_and_dag_provenance(tmp_path: Path) -> None:
    """Verify cache='auto' threshold, cache='always', cache='never', version bumps, and upstream DAG edges."""
    cas = LocalDiskCas(tmp_path / "cas")
    calls = {"fast": 0, "slow": 0, "always": 0, "never": 0, "downstream": 0, "v1": 0, "v2": 0}

    @jasp.step(cache="auto")
    def fast_step(x: int) -> int:
        calls["fast"] += 1
        return x + 1

    @jasp.step(cache="auto")
    def slow_step(x: int) -> dict[str, int]:
        calls["slow"] += 1
        time.sleep(0.025)
        return {"val": x * 10}

    @jasp.step(cache="always")
    def always_step(x: int) -> int:
        calls["always"] += 1
        return x * 100

    @jasp.step(cache="never")
    def never_step(x: int) -> int:
        calls["never"] += 1
        return x + 5

    @jasp.step(cache="always")
    def downstream_step(upstream_out: dict[str, int], mult: int) -> int:
        calls["downstream"] += 1
        return upstream_out["val"] * mult

    @jasp.step(cache="always", version=1)
    def versioned_step_v1(x: int) -> int:
        calls["v1"] += 1
        return x + 1

    @jasp.step(cache="always", version=2)
    def versioned_step_v2(x: int) -> int:
        calls["v2"] += 1
        return x + 2

    class _Opts(BaseModel):
        x: int = 3
        mult: int = 2

    @jasp.analysis("PolicyTest")
    def policy_analysis(data: jasp.Dataset, opts: _Opts) -> jasp.Report:
        r = jasp.Report()
        f = fast_step(opts.x)
        s = slow_step(opts.x)
        a = always_step(opts.x)
        n = never_step(opts.x)
        d = downstream_step(s, opts.mult)
        v1 = versioned_step_v1(opts.x)
        v2 = versioned_step_v2(opts.x)
        r.table(
            "summary",
            "Summary",
            columns=[TableColumn(key="k", label="Key", type="string"), TableColumn(key="v", label="Val", type="int")],
            rows=[
                {"k": "fast", "v": f},
                {"k": "slow", "v": s["val"]},
                {"k": "always", "v": a},
                {"k": "never", "v": n},
                {"k": "downstream", "v": d},
                {"k": "v1", "v": v1},
                {"k": "v2", "v": v2},
            ],
        )
        return r

    ds = jasp.Dataset.from_polars(pl.DataFrame({"a": [1, 2]}), tmp_path / "d.arrow")

    # Run 1: cold CAS
    out1 = jasp.run_analysis(policy_analysis, ds, {"x": 3, "mult": 2}, cache=cas, cas_threshold_ms=15.0)
    assert out1.stats.hits == 0
    assert out1.stats.misses_skipped_fast == 1  # fast_step (<15 ms) skipped CAS
    assert out1.stats.misses_persisted == 5  # slow, always, downstream, v1, v2
    assert out1.stats.misses_never == 1
    assert len(out1.used_keys) == 5

    # Run 2: warm CAS — slow, always, downstream, v1, v2 all HIT; fast & never re-run
    out2 = jasp.run_analysis(policy_analysis, ds, {"x": 3, "mult": 2}, cache=cas, cas_threshold_ms=15.0)
    assert out2.stats.hits == 5
    assert out2.stats.misses_skipped_fast == 1
    assert out2.stats.misses_never == 1
    assert calls["slow"] == 1
    assert calls["always"] == 1
    assert calls["downstream"] == 1
    assert calls["fast"] == 2
    assert calls["never"] == 2

    # Changing upstream input `x` invalidates slow_step AND downstream_step automatically via DAG provenance.
    out3 = jasp.run_analysis(policy_analysis, ds, {"x": 4, "mult": 2}, cache=cas, cas_threshold_ms=15.0)
    assert out3.stats.hits == 0
    assert calls["slow"] == 2
    assert calls["downstream"] == 2


def test_step_max_cache_bytes_and_tuple_dag_provenance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `max_cache_bytes` cap on `cache='auto'`, `cache='always'` override, and unpacked tuple O(1) DAG keys."""
    cas = LocalDiskCas(tmp_path / "cas_cap")
    calls = {"capped": 0, "always_big": 0, "tuple_prod": 0, "tuple_cons": 0}

    @jasp.step(cache="auto", max_cache_bytes=256)
    def capped_auto(seed: int) -> np.ndarray:
        calls["capped"] += 1
        return np.random.default_rng(seed).normal(size=2000)

    @jasp.step(cache="always")
    def always_uncapped(seed: int) -> np.ndarray:
        calls["always_big"] += 1
        return np.random.default_rng(seed).normal(size=2000)

    @jasp.step(cache="always")
    def produce_tuple(seed: int) -> tuple[np.ndarray, dict[str, int]]:
        calls["tuple_prod"] += 1
        return np.arange(500, dtype=np.float64) + seed, {"count": 500}

    @jasp.step(cache="always")
    def consume_unpacked(arr: np.ndarray, meta: dict[str, int]) -> float:
        calls["tuple_cons"] += 1
        return float(np.sum(arr)) + meta["count"]

    @jasp.analysis("CapAndTupleTest")
    def check_analysis(data: jasp.Dataset, opts: dict[str, Any]) -> jasp.Report:
        r = jasp.Report()
        _ = capped_auto(opts["seed"])
        _ = always_uncapped(opts["seed"])
        arr, meta = produce_tuple(opts["seed"])
        # Confirm unpacked non-primitive tuple elements were registered in O(1) value_keys!
        ctx = jasp.runtime.current_context()
        assert ctx is not None
        assert id(arr) in ctx.value_keys and ctx.value_keys[id(arr)][1].endswith("[0]")
        assert id(meta) in ctx.value_keys and ctx.value_keys[id(meta)][1].endswith("[1]")
        total = consume_unpacked(arr, meta)
        r.table(
            "out",
            "Out",
            columns=[TableColumn(key="total", label="Total", type="number")],
            rows=[{"total": total}],
        )
        return r

    ds = jasp.Dataset.from_polars(pl.DataFrame({"a": [1, 2]}), tmp_path / "d.arrow")

    out1 = jasp.run_analysis(check_analysis, ds, {"seed": 7}, cache=cas, cas_threshold_ms=0.0)
    assert out1.stats.misses_skipped_large == 1  # capped_auto exceeded 256 bytes
    assert out1.stats.misses_persisted == 3  # always_uncapped, produce_tuple, consume_unpacked
    captured = capsys.readouterr()
    assert "exceeding max_cache_bytes" in captured.err

    out2 = jasp.run_analysis(check_analysis, ds, {"seed": 7}, cache=cas, cas_threshold_ms=0.0)
    assert out2.stats.hits == 3
    assert out2.stats.misses_skipped_large == 1
    assert calls["capped"] == 2  # skipped CAS -> ran again
    assert calls["always_big"] == 1  # cache="always" overrode cap -> hit!
    assert calls["tuple_prod"] == 1
    assert calls["tuple_cons"] == 1  # O(1) unpacked tuple DAG key hit!


def test_progressive_streaming_progress_and_concurrent_cancellation(tmp_path: Path) -> None:
    """Verify pending placeholders stream partials, progress reports fire, and concurrent cancel aborts cleanly."""
    ds = jasp.Dataset.from_polars(pl.DataFrame({"x": [1.0, 2.0]}), tmp_path / "c.arrow")

    class _StreamOpts(BaseModel):
        steps: int = 6

    @jasp.analysis("StreamingAnalysis")
    def streaming_analysis(data: jasp.Dataset, opts: _StreamOpts) -> jasp.Report:
        report = jasp.Report()
        report.pending("main_tbl", "Main Table", node_type="table")
        report.pending("slow_plot", "Slow Plot", node_type="plot")
        report.table(
            "main_tbl",
            "Main Table",
            columns=[TableColumn(key="val", label="Val", type="number")],
            rows=[{"val": float("nan")}, {"val": float("inf")}, {"val": 1.25}],
        )
        with jasp.progress("Working", total=opts.steps, min_interval_s=0.0) as bar:
            for _ in range(opts.steps):
                time.sleep(0.01)
                bar.advance(1)
        report.custom_plot(
            "slow_plot",
            "Slow Plot",
            asset="assets/custom.svg",
            recipe_key="blake3-abc",
            editable=True,
        )
        return report

    partials: list[ResultDocument] = []
    progress_events: list[jasp.ProgressEvent] = []
    out = jasp.run_analysis(
        streaming_analysis,
        ds,
        {"steps": 4},
        on_partial_results=partials.append,
        on_progress=progress_events.append,
        partial_min_interval_s=0.0,
    )

    assert len(partials) >= 3
    assert partials[0].nodes[0].id == "main_tbl"
    assert partials[0].nodes[0].status == "pending"
    reloaded = jasp.testing.assert_valid_document(out.document)
    assert isinstance(reloaded.nodes[0], TableNode)
    assert reloaded.nodes[0].rows == [{"val": "NaN"}, {"val": "Inf"}, {"val": 1.25}]
    assert isinstance(reloaded.nodes[1], CustomPlotNode)
    assert reloaded.nodes[1].recipeKey == "blake3-abc"
    assert reloaded.nodes[1].editable is True
    assert len(progress_events) >= 2
    assert progress_events[-1].fraction == pytest.approx(1.0)

    # Concurrent cancellation from another thread (the Python concurrent-listener model!)
    cancel_evt = threading.Event()

    def _cancel_soon() -> None:
        time.sleep(0.025)
        cancel_evt.set()

    t = threading.Thread(target=_cancel_soon)
    t.start()
    with pytest.raises(jasp.CancelledError):
        jasp.run_analysis(
            streaming_analysis,
            ds,
            {"steps": 200},
            cancel_event=cancel_evt,
        )
    t.join(timeout=2.0)


def test_jasp_testing_helpers_and_pytest11_fixtures(
    tmp_path: Path,
    jasp_cas: LocalDiskCas,
    jasp_run: Callable[..., Any],
) -> None:
    """Verify `jasp.testing` validators, table/snapshot assertions, and auto-loaded `pytest11` fixtures."""
    assert isinstance(jasp_cas, LocalDiskCas)

    class _MiniOpts(BaseModel):
        col: str = "x"

    @jasp.analysis("MiniMean")
    def mini_mean(data: jasp.Dataset, opts: _MiniOpts) -> jasp.Report:
        r = jasp.Report()
        vals = data.select([opts.col]).to_polars().get_column(opts.col).to_numpy()
        r.table(
            "mean_tbl",
            "Mean",
            columns=[
                TableColumn(key="var", label="", type="string"),
                TableColumn(key="mean", label="Mean", type="number"),
                TableColumn(key="nan_col", label="NaN", type="number"),
            ],
            rows=[{"var": opts.col, "mean": float(np.mean(vals)), "nan_col": float("nan")}],
        )
        return r

    res = jasp_run(mini_mean, {"x": [2.0, 4.0, 6.0]}, {"col": "x"})
    tbl = res.table("mean_tbl")
    jasp.testing.assert_table_close(tbl, [{"var": "x", "mean": 4.0000001, "nan_col": "NaN"}], rel=1e-5)

    with pytest.raises(AssertionError, match="mismatch"):
        jasp.testing.assert_table_close(tbl, [{"var": "x", "mean": 99.0}])

    # Float-tolerant golden snapshot round-trip
    snap = tmp_path / "golden" / "mini_mean.json"
    jasp.testing.assert_snapshot_close(tbl, snap, update=True)
    jasp.testing.assert_snapshot_close(tbl, snap, rel=1e-6)

    # Validation catches broken neo-v2 invariants
    bad_pending = ResultDocument(
        status="complete",
        nodes=[VegaLitePlotNode(id="p1", status="pending")],
    )
    with pytest.raises(AssertionError, match="unfinished node"):
        jasp.testing.assert_valid_document(bad_pending)

    bad_dup = ResultDocument(
        status="complete",
        nodes=[
            TableNode(id="dup", columns=[]),
            TableNode(id="dup", columns=[]),
        ],
    )
    with pytest.raises(AssertionError, match="Duplicate ResultNode id"):
        jasp.testing.assert_valid_document(bad_dup)

    bad_plot = ResultDocument(
        status="complete",
        nodes=[VegaLitePlotNode(id="empty_plot", spec={"width": 400})],
    )
    with pytest.raises(AssertionError, match="top-level Vega-Lite view key"):
        jasp.testing.assert_valid_document(bad_plot)


def test_discover_modules_and_options_schema() -> None:
    """Installed workspace module `jasp-ttests` is auto-discovered via importlib.metadata entry points."""
    mods = jasp.discover_modules()
    assert "jaspTTestsNeo" in mods
    ttests_mod = mods["jaspTTestsNeo"]
    assert "TTestIndependentSamples" in ttests_mod.analyses
    assert "TTestBayesianIndependentSamples" in ttests_mod.analyses
    assert ttests_mod.ui_dir is not None
    assert (ttests_mod.ui_dir / "Description.qml").is_file()

    schema = ttests_mod.options_schema("TTestIndependentSamples")
    assert schema is not None
    assert "dependent" in schema["properties"]
    assert "group" in schema["properties"]


def test_local_disk_cas_lru_eviction(tmp_path: Path) -> None:
    """LocalDiskCas evicts least-recently-used blobs once total size exceeds `max_total_bytes`."""
    import os

    cas_dir = tmp_path / "cas_lru"
    cas = LocalDiskCas(cas_dir, max_total_bytes=250)

    cas.put("k1", b"a" * 100)
    cas.put("k2", b"b" * 100)
    # Give deterministic mtimes: k1 older than k2 initially
    os.utime(cas_dir / "k1", (1_000_000, 1_000_000))
    os.utime(cas_dir / "k2", (1_000_010, 1_000_010))

    # Access k1 -> marks k1 as most recently used (mtime bumped to now > k2)
    assert cas.get("k1") == b"a" * 100

    # Adding k3 pushes total to 300 > 250 -> must evict k2 (oldest), keeping k1 & k3!
    cas.put("k3", b"c" * 100)
    assert cas.has("k1")
    assert not cas.has("k2")
    assert cas.has("k3")
    total_size = sum(p.stat().st_size for p in cas_dir.iterdir() if p.is_file())
    assert total_size <= 250



def test_options_model_accepts_snake_and_camel_case() -> None:
    class DemoOpts(jasp.OptionsModel):
        dependent_vars: list[str] = []
        mean_difference_ci: bool = False
        ci_level: float = 0.95

    a = DemoOpts.model_validate({"dependentVars": ["Score"], "meanDifferenceCi": True, "ciLevel": 0.99, "ignoredExtra": 123})
    assert a.dependent_vars == ["Score"]
    assert a.mean_difference_ci is True
    assert a.ci_level == 0.99

    b = DemoOpts.model_validate({"dependent_vars": ["Score"], "mean_difference_ci": True})
    assert b.dependent_vars == ["Score"]
    assert b.mean_difference_ci is True


def test_assert_valid_module_and_cli_for_all_workspace_modules() -> None:
    mods = jasp.discover_modules()
    assert {"jaspTTestsNeo", "jaspAnovaNeo"} <= set(mods.keys())
    for mod in mods.values():
        jasp.testing.assert_valid_module(mod)
    assert jasp.testing.check_cli_main([]) == 0


def test_jasp_run_encoded_v3_d11_token_decoding(jasp_run) -> None:
    class Opts(jasp.OptionsModel):
        score_col: str
        group_col: str

    @jasp.analysis("EncodedProbe")
    def probe(data: jasp.Dataset, opts: Opts) -> jasp.Report:
        df = data.select([opts.score_col, opts.group_col]).to_polars()
        r = jasp.Report()
        r.table(
            "summary",
            f"Summary of {opts.score_col}",
            columns=[
                jasp.TableColumn(key="var", label="Variable", type="string"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
            ],
            rows=[{"var": opts.score_col, "mean": float(df[opts.score_col].mean())}],
        )
        return r

    res = jasp_run(
        probe,
        {"My Score (%)": [1.0, 2.0, 3.0], "Group Name": ["A", "A", "B"]},
        {"scoreCol": "My Score (%)", "groupCol": "Group Name"},
        encoded=True,
    )
    tbl = res.table("summary")
    assert tbl.title == "Summary of My Score (%)"
    assert tbl.rows == [{"var": "My Score (%)", "mean": 2.0}]


def test_jasp_table_v3_dictionary_preserves_factor_level_order_as_polars_enum(tmp_path: Path) -> None:
    """`jasp-table-v3` `dictionary` columns decode to `pl.Enum` preserving exact non-alphabetical
    level order across `Dataset` & `DatasetView` using pure Polars (zero pyarrow)."""
    df_in = pl.DataFrame(
        {
            "grp": pl.Series(["Zebra", "Zebra", "Alpha", None, "Alpha"], dtype=pl.Enum(["Zebra", "Alpha"])),
            "y": pl.Series([1.0, 2.0, 3.0, 4.0, 5.0], dtype=pl.Float64),
        }
    )
    ds = jasp.Dataset.from_polars(df_in, tmp_path / "custom_levels.json")
    for df in (
        ds.to_polars(),
        ds.scan_polars().collect(),
        ds.select(["grp", "y"]).to_polars(),
        ds.select(["grp", "y"]).scan_polars(include_row_id=True).collect(),
    ):
        assert isinstance(df["grp"].dtype, pl.Enum)
        assert df["grp"].dtype.categories.to_list() == ["Zebra", "Alpha"]
        assert df["grp"].to_list() == ["Zebra", "Zebra", "Alpha", None, "Alpha"]


def test_factor_levels_and_codes_preserve_enum_and_numeric_order() -> None:
    enum_s = pl.Series("g", ["Zebra", "Alpha", None], dtype=pl.Enum(["Zebra", "Middle", "Alpha"]))
    assert jasp.factor_levels(enum_s) == ["Zebra", "Alpha"]
    assert jasp.factor_levels(enum_s, observed_only=False) == ["Zebra", "Middle", "Alpha"]
    lvls, codes = jasp.factor_codes(enum_s)
    assert lvls == ["Zebra", "Alpha"]
    assert codes == [0, 1, None]

    num_s = pl.Series("k", [10, 2, 1, None, 2])
    assert jasp.factor_levels(num_s) == ["1", "2", "10"]
    lvls_n, codes_n = jasp.factor_codes(num_s)
    assert lvls_n == ["1", "2", "10"]
    assert codes_n == [2, 1, 0, None, 1]

    flt_s = pl.Series("f", [10.0, float("nan"), 2.0, None])
    lvls_f, codes_f = jasp.factor_codes(flt_s)
    assert lvls_f == ["2.0", "10.0"]
    assert codes_f == [1, None, 0, None]

    str_s = pl.Series("s", ["b", "a", "c", None])
    assert jasp.factor_levels(str_s) == ["a", "b", "c"]


def test_slug_node_id_and_report_hygiene() -> None:
    assert jasp.slug_node_id("plots/qq_residuals") == "plots/qq_residuals"
    tok_plain = "jasp_enc_hex_" + "contNormal".encode("utf-8").hex() + "_end"
    assert jasp.slug_node_id(f"qq_{tok_plain}") == "qq_contNormal"

    tok_pct = "jasp_enc_hex_" + "My Score (%)".encode("utf-8").hex() + "_end"
    tok_usd = "jasp_enc_hex_" + "My Score ($)".encode("utf-8").hex() + "_end"
    s_pct = jasp.slug_node_id(f"tbl/{tok_pct}")
    s_usd = jasp.slug_node_id(f"tbl/{tok_usd}")
    assert s_pct.startswith("tbl/My_Score_") and "jasp_enc_hex_" not in s_pct
    assert s_usd.startswith("tbl/My_Score_") and "jasp_enc_hex_" not in s_usd
    assert s_pct != s_usd

    tok_lit = "jasp_enc_hex_" + tok_plain.encode("utf-8").hex() + "_end"
    assert "jasp_enc_hex_" not in jasp.slug_node_id(f"sec/{tok_lit}")

    rep = jasp.Report()
    pending = rep.pending(f"plot/{tok_plain}", node_type="plot")
    assert pending.id == "plot/contNormal"
    node = rep.plot(f"plot/{tok_plain}", "Plot", {"mark": "point", "data": {"values": []}})
    assert node.id == "plot/contNormal"
    assert len(rep.to_document().nodes) == 1
    jasp.testing.assert_no_leaked_tokens(rep.to_document(), check_ids=True)

    # Confirm assert_no_leaked_tokens catches raw D11 token in node.id when check_ids=True.
    bad_doc = {"nodes": [{"type": "text", "id": f"bad/{tok_plain}", "content": "ok"}]}
    with pytest.raises(AssertionError, match="Leaked D11 token"):
        jasp.testing.assert_no_leaked_tokens(bad_doc, check_ids=True)
    jasp.testing.assert_no_leaked_tokens(bad_doc, check_ids=False)


def test_chart_to_vegalite_spec_validate_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    from jasp.results import _chart_to_vegalite_spec

    seen: list[bool] = []

    class FakeChart:
        def to_dict(self, validate: bool = True) -> dict[str, Any]:
            seen.append(validate)
            return {"mark": "point"}

    monkeypatch.delenv("JASP_ALTAIR_VALIDATE", raising=False)
    _chart_to_vegalite_spec(FakeChart())
    assert seen == [False]

    monkeypatch.setenv("JASP_ALTAIR_VALIDATE", "1")
    _chart_to_vegalite_spec(FakeChart())
    assert seen == [False, True]

    class NoKwargsChart:
        def to_dict(self) -> dict[str, Any]:
            return {"mark": "line"}

    assert _chart_to_vegalite_spec(NoKwargsChart()) == {"mark": "line"}


def test_lazy_testing_import_and_zero_import_module_discovery() -> None:
    """`import jasp` keeps core SDK deps eager, skips `jasp.testing`, and `discover_module_handles()`
    discovers all installed modules with zero eager module imports."""
    import json
    import subprocess
    import sys

    code = (
        "import json, sys, jasp\n"
        "before_testing = 'jasp.testing' in sys.modules\n"
        "has_polars = 'polars' in sys.modules\n"
        "handles = jasp.discover_module_handles()\n"
        "loaded_count = sum(1 for m in handles.values() if not isinstance(m, jasp.LazyJaspModule) or m.is_loaded)\n"
        "leaked = [p for p in ('jasp_ttests', 'jasp_descriptives', 'jasp_anova', 'jasp_machine_learning', 'sklearn') if p in sys.modules]\n"
        "tmod = jasp.testing\n"
        "after_testing = ('jasp.testing' in sys.modules) and callable(tmod.run)\n"
        "print(json.dumps({\n"
        "  'before_testing': before_testing,\n"
        "  'has_polars': has_polars,\n"
        "  'count': len(handles),\n"
        "  'loaded_count': loaded_count,\n"
        "  'leaked': leaked,\n"
        "  'after_testing': after_testing,\n"
        "}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info["before_testing"] is False
    assert info["has_polars"] is True
    assert info["count"] >= 2
    assert info["loaded_count"] == 0
    assert info["leaked"] == []
    assert info["after_testing"] is True

    # Parity check: every handle from discover_module_handles() matches eager discover_modules().
    handles = jasp.discover_module_handles()
    eager = jasp.discover_modules()
    assert set(handles.keys()) == set(eager.keys())
    for name, mod in eager.items():
        h = handles[name]
        assert h.name == mod.name
        assert h.version == mod.version
        assert (h.ui_dir.resolve() if h.ui_dir else None) == (mod.ui_dir.resolve() if mod.ui_dir else None)


def test_locate_package_ui_dir_rejects_ambiguous_multi_module_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Packages containing multiple Description.qml folders fall back cleanly to eager `ep.load()`."""
    import importlib.machinery
    import importlib.util
    from jasp.module import _locate_package_ui_dir

    pkg = tmp_path / "multi_pkg"
    (pkg / "ModA").mkdir(parents=True)
    (pkg / "ModA" / "Description.qml").write_text("Description {}", encoding="utf-8")
    (pkg / "ModB").mkdir(parents=True)
    (pkg / "ModB" / "Description.qml").write_text("Description {}", encoding="utf-8")

    spec = importlib.machinery.ModuleSpec("multi_pkg", loader=None, is_package=True)
    spec.submodule_search_locations = [str(pkg)]
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec if name == "multi_pkg" else None)

    assert _locate_package_ui_dir("multi_pkg") is None
    (pkg / "ModB" / "Description.qml").unlink()
    assert _locate_package_ui_dir("multi_pkg") == pkg / "ModA"
