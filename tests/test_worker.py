"""Tests for `jasp.worker` framing, view-alias Arrow reading, Option 2 D11 result decoding, and live NNG round-trip."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import polars as pl
import pynng
import pytest

import jasp
from jasp.data import DatasetFingerprints, decode_jasp_token
from jasp.worker import _error_document, execute_work_item, pack_frame, run_worker, unpack_frame


def _d11_token(display: str) -> str:
    return "jasp_enc_hex_" + display.encode("utf-8").hex() + "_end"


def _write_single_col_blob(path: Path, series: pl.Series) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([series]).write_ipc(path, compression="lz4")


def _write_jasp_view_ipc(
    path: Path,
    *,
    score_name: str = "Score",
    group_name: str = "Group",
    groups: list[str] | None = None,
) -> tuple[str, str]:
    """Write a synthetic orchestrator-materialized `jasp-table-v3` view manifest + per-column `.arrow` blobs."""
    scores = [10.1, 11.2, 9.8, 10.5, 11.0, 7.2, 6.9, 7.8, 7.1, 7.5]
    grp_vals = groups if groups is not None else (["Treatment"] * 5 + ["Control"] * 5)
    grp_levels = list(dict.fromkeys(grp_vals))
    base_rows = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]  # Simulates filtered rows

    tok_score = _d11_token(score_name)
    tok_group = _d11_token(group_name)
    f_score = f"{tok_score}_scale"
    f_group = f"{tok_group}_nominal"

    cols_dir = path.parent / "cols"
    rows_dir = path.parent / "rows"
    stem = path.stem
    score_blob = cols_dir / f"{stem}_score.arrow"
    group_blob = cols_dir / f"{stem}_group.arrow"
    row_blob = rows_dir / f"{stem}_rows.arrow"

    _write_single_col_blob(score_blob, pl.Series("c0", scores, dtype=pl.Float64))
    _write_single_col_blob(group_blob, pl.Series("c0", grp_vals, dtype=pl.String))
    _write_single_col_blob(row_blob, pl.Series("__base_row", base_rows, dtype=pl.Int32))

    manifest = {
        "format_version": "jasp-table-v3",
        "kind": "view",
        "dataset_id": "ds-1",
        "dataset_uid": f"uid-{stem}",
        "revision": 0,
        "rows": len(scores),
        "row_rev": 0,
        "columns": [
            {
                "name": f_score,
                "display_name": score_name,
                "measure": "scale",
                "data_type": "float64",
                "nullable": True,
                "col_hash": f"ch-{stem}-score",
                "blob": f"cols/{stem}_score.arrow",
                "blob_col": "c0",
                "view": {"source_token": tok_score, "cast": "scale"},
            },
            {
                "name": f_group,
                "display_name": group_name,
                "measure": "nominal",
                "data_type": "dictionary",
                "nullable": True,
                "col_hash": f"ch-{stem}-group",
                "blob": f"cols/{stem}_group.arrow",
                "blob_col": "c0",
                "levels": grp_levels,
                "view": {"source_token": tok_group, "cast": "nominal"},
            },
        ],
        "view": {
            "view_id": f"v-{stem}",
            "row_mask_hash": f"rmh-{stem}",
            "base_row": {
                "blob": f"rows/{stem}_rows.arrow",
                "blob_col": "__base_row",
                "base_rows": 20,
                "base_row_rev": 0,
            },
            "spec": {},
        },
    }
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return tok_score, tok_group


def _assert_no_leaked_tokens_in_display_fields(doc: dict[str, Any]) -> None:
    """Assert no D11 token leaks into any user-visible string (structural IDs stay encoded)."""
    structural = {"id", "key", "col", "field", "dataRef", "rowsRef", "asset", "recipeKey"}

    def _check(obj: Any, path: str = "$") -> None:
        if isinstance(obj, str):
            assert "jasp_enc_hex_" not in obj, f"Leaked D11 token at {path}: {obj!r}"
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                _check(item, f"{path}[{i}]")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if k in structural:
                    continue
                _check(v, f"{path}.{k}")

    _check(doc)


def test_frame_roundtrip() -> None:
    msg = {"v": 1, "type": "activity", "id": "a1"}
    raw = pack_frame(msg, b"\x01\x02")
    decoded, tail = unpack_frame(raw)
    assert decoded == msg
    assert tail == b"\x01\x02"


def test_error_document_preserves_message_for_error_and_warning() -> None:
    """Error callouts populate `node.error.message` (so UI never hides the real error), warnings render as amber callouts."""
    err_doc = _error_document("MyAnalysis", "Numeric overflow in computation", severity="error")
    err_node = err_doc["nodes"][0]
    assert err_node["type"] == "callout"
    assert err_node["status"] == "error"
    assert err_node["content"] == "Numeric overflow in computation"
    assert err_node["error"]["message"] == "Numeric overflow in computation"
    assert err_doc["errorMessage"] == "Numeric overflow in computation"

    warn_doc = _error_document("MyAnalysis", "Sample size exceeds 50,000 limit", severity="warning")
    warn_node = warn_doc["nodes"][0]
    assert warn_node["type"] == "callout"
    assert warn_node["level"] == "warning"
    assert warn_node["status"] == "complete"
    assert warn_node["content"] == "Sample size exceeds 50,000 limit"
    assert "error" not in warn_node
    assert warn_doc["errorMessage"] == "Sample size exceeds 50,000 limit"


def test_decode_jasp_token_stateless() -> None:
    assert decode_jasp_token("jasp_enc_hex_636f6e744e6f726d616c_end") == "contNormal"
    assert decode_jasp_token("jasp_enc_hex_636f6e744e6f726d616c_end_scale") == "contNormal"
    assert decode_jasp_token(_d11_token("국어 점수")) == "국어 점수"
    assert decode_jasp_token("jasp_enc_hex_636f6e744e6f726d616c") is None
    assert decode_jasp_token("jasp_enc_hex_zz_end") is None
    assert decode_jasp_token("jasp_enc_hex_6_end") is None
    assert decode_jasp_token("plain_name") is None


def test_dataset_reads_materialized_view_and_base_rows(tmp_path: Path) -> None:
    view_path = tmp_path / "view.json"
    _write_jasp_view_ipc(view_path)

    ds = jasp.Dataset(view_path, dataset_id="ds-1", filter_hash="v-test-1")
    sub = ds.select(["Score", "Group"])
    df = sub.to_polars()
    assert df.columns == ["Score", "Group"]
    assert df.height == 10
    assert sub.base_row_ids() == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]


def test_d11_schema_gated_lax_decode_and_collision_safety(tmp_path: Path) -> None:
    """Mirrors R `walk_test.R` invariants: token-first select, schema gate, boundary guard, single-pass."""
    tok_a = _d11_token("a")  # "jasp_enc_hex_61_end"
    tok_literal = _d11_token("jasp_enc_hex_61_end")
    tok_kor = _d11_token("국어 점수")

    cols_dir = tmp_path / "cols"
    cols_dir.mkdir(parents=True)
    blob = cols_dir / "g0.arrow"
    pl.DataFrame({"c0": [1.0, 2.0], "c1": [10.0, 20.0], "c2": [3.0, 4.0]}).write_ipc(
        blob, compression="lz4"
    )
    manifest_path = tmp_path / "rev_0.json"
    manifest_path.write_text(
        json.dumps(
            {
                "format_version": "jasp-table-v3",
                "kind": "dataset",
                "dataset_id": "ds-collision",
                "dataset_uid": "uid-col",
                "revision": 0,
                "rows": 2,
                "row_rev": 0,
                "columns": [
                    {
                        "name": tok_a,
                        "display_name": "a",
                        "measure": "scale",
                        "data_type": "float64",
                        "nullable": True,
                        "col_hash": "h0",
                        "blob": "cols/g0.arrow",
                        "blob_col": "c0",
                    },
                    {
                        "name": tok_literal,
                        "display_name": "jasp_enc_hex_61_end",
                        "measure": "scale",
                        "data_type": "float64",
                        "nullable": True,
                        "col_hash": "h1",
                        "blob": "cols/g0.arrow",
                        "blob_col": "c1",
                    },
                    {
                        "name": tok_kor,
                        "display_name": "국어 점수",
                        "measure": "scale",
                        "data_type": "float64",
                        "nullable": True,
                        "col_hash": "h2",
                        "blob": "cols/g0.arrow",
                        "blob_col": "c2",
                    },
                ],
                "storage": {"next_rev": 1, "filters": []},
            }
        ),
        encoding="utf-8",
    )

    ds = jasp.Dataset(manifest_path, dataset_id="ds-collision")

    # Token-first resolution selects the two distinct columns cleanly under D11.
    df = ds.select([tok_a, tok_literal]).to_polars()
    assert df[tok_a].to_list() == [1.0, 2.0]
    assert df[tok_literal].to_list() == [10.0, 20.0]

    # Single-pass lax decode: `tok_literal` decodes ONCE to "jasp_enc_hex_61_end" (NOT double-decoded to "a").
    assert ds.decode_text(f"mean of {tok_literal} vs {tok_a} ({tok_kor})") == (
        "mean of jasp_enc_hex_61_end vs a (국어 점수)"
    )
    # `_end` terminator allows decoding even when a hex-starting suffix (`0`, `female`) is concatenated.
    assert ds.decode_text(f"{tok_a}0 - {tok_a}1 / {tok_a}female") == "a0 - a1 / afemale"
    # Schema gate blocks unknown tokens.
    assert ds.decode_text("jasp_enc_hex_deadbeef_end here") == "jasp_enc_hex_deadbeef_end here"
    # Left boundary guard blocks mid-identifier matches.
    assert ds.decode_text(f"x{tok_a}") == f"x{tok_a}"
    # Right boundary guard prevents prefix-matching a longer unknown hex token.
    assert ds.decode_text("jasp_enc_hex_6162") == "jasp_enc_hex_6162"


def test_jasp_decode_in_context_and_standalone(tmp_path: Path) -> None:
    """`jasp.decode(...)` resolves tokens inside `@jasp.analysis` (for custom/magic plots) and is a no-op outside."""
    view_path = tmp_path / "view_custom.json"
    tok_score, tok_group = _write_jasp_view_ipc(
        view_path, score_name="Age (years)", group_name="Treatment/Arm"
    )
    ds = jasp.Dataset(view_path, dataset_id="ds-custom")

    # Outside RunContext: no-op
    assert jasp.decode(tok_score) == tok_score

    seen_in_analysis: dict[str, str] = {}

    @jasp.analysis("CustomMagicPlot")
    def custom_analysis(data: jasp.Dataset, opts: dict[str, Any]) -> jasp.Report:
        seen_in_analysis["raw_var"] = opts["var"]
        seen_in_analysis["decoded_var"] = jasp.decode(opts["var"])
        seen_in_analysis["decoded_title"] = jasp.decode(f"{opts['var']} by {opts['group']}")
        rep = jasp.Report()
        with jasp.progress(f"Plotting {opts['var']}", total=1) as bar:
            bar.advance(1)
        rep.text(f"note/{opts['var']}", f"Summary for {opts['var']} by {opts['group']}", title=opts["var"])
        return rep

    progress_msgs: list[str] = []
    out = jasp.run_analysis(
        custom_analysis,
        ds,
        {"var": tok_score, "group": tok_group},
        on_progress=lambda ev: progress_msgs.append(ev.message),
    )
    # Compute saw canonical token; `jasp.decode` decoded it for custom plots; output & progress decoded automatically.
    assert seen_in_analysis["raw_var"] == tok_score
    assert seen_in_analysis["decoded_var"] == "Age (years)"
    assert seen_in_analysis["decoded_title"] == "Age (years) by Treatment/Arm"
    assert progress_msgs and all(m == "Plotting Age (years)" for m in progress_msgs)
    node = out.document.nodes[0]
    assert node.id.startswith("note/Age_years_") and "jasp_enc_hex_" not in node.id
    assert node.title == "Age (years)"
    assert node.content == "Summary for Age (years) by Treatment/Arm"


def test_execute_work_item_decodes_d11_tokens_at_result_boundary(tmp_path: Path) -> None:
    """End-to-end check that D11 tokens stay safe during compute and decode cleanly in tables, plots, and errors."""
    view_path = tmp_path / "view_encoded.json"
    tok_score, tok_group = _write_jasp_view_ipc(
        view_path, score_name="contNormal", group_name="contBinom"
    )
    mods = jasp.discover_modules()
    assert "jaspTTestsNeo" in mods

    # 1. Classical Independent Samples T-Test with encoded tokens + descriptives & raincloud plots
    classical_work = {
        "work_id": "a_cls",
        "revision": 1,
        "output_dir": str(tmp_path / "session" / "a_cls" / "results_1"),
        "view_refs": [{"dataset_id": "ds-1", "view_id": "v-test-1", "path": str(view_path)}],
        "payload": {
            "module": "jaspTTestsNeo",
            "analysis": "TTestIndependentSamples",
            "options": {
                "dependent": {"value": [tok_score], "types": ["scale"]},
                "group": {"value": tok_group, "types": "nominal"},
                "student": True,
                "descriptives": True,
                "descriptives_plot": True,
                "raincloud_plot": True,
            },
        },
    }
    status_c, doc_c, _ = execute_work_item(classical_work, mods, cancel_event=threading.Event())
    assert status_c == "complete"
    _assert_no_leaked_tokens_in_display_fields(doc_c)
    main_tbl = next(n for n in doc_c["nodes"] if n["id"] == "ttest_main")
    assert main_tbl["rows"][0]["var"] == "contNormal"
    desc_plot = next(n for n in doc_c["nodes"] if n["id"] == "plots/descriptives/contNormal")
    assert desc_plot["title"] == "Descriptives Plot — contNormal"
    assert "contBinom" in json.dumps(desc_plot["spec"])
    assert "contNormal" in json.dumps(desc_plot["spec"])
    rain_plot = next(n for n in doc_c["nodes"] if n["id"] == "plots/raincloud/contNormal")
    assert rain_plot["title"] == "Raincloud Plot — contNormal"
    assert "contBinom" in json.dumps(rain_plot["spec"])

    # 2. Bayesian Independent Samples T-Test with encoded tokens + prior/posterior plot
    bayes_work = {
        "work_id": "a_bay",
        "revision": 1,
        "output_dir": str(tmp_path / "session" / "a_bay" / "results_1"),
        "view_refs": [{"dataset_id": "ds-1", "view_id": "v-test-1", "path": str(view_path)}],
        "payload": {
            "module": "jaspTTestsNeo",
            "analysis": "TTestBayesianIndependentSamples",
            "options": {
                "dependent": {"value": [tok_score], "types": ["scale"]},
                "group": {"value": tok_group, "types": "nominal"},
                "prior_and_posterior_plot": True,
                "descriptives": True,
            },
        },
    }
    status_b, doc_b, _ = execute_work_item(bayes_work, mods, cancel_event=threading.Event())
    assert status_b == "complete"
    _assert_no_leaked_tokens_in_display_fields(doc_b)
    bayes_tbl = next(n for n in doc_b["nodes"] if n["id"] == "bayesian_ttest_main")
    assert bayes_tbl["rows"][0]["var"] == "contNormal"
    pp_plot = next(n for n in doc_b["nodes"] if n["id"] == "plots/prior_posterior/contNormal")
    assert pp_plot["title"] == "Prior and Posterior — contNormal"

    # 3. Validation error (e.g. 3 levels in grouping variable) also decodes column name in error message!
    bad_view = tmp_path / "view_3levels.json"
    tok_s3, tok_g3 = _write_jasp_view_ipc(
        bad_view,
        score_name="contNormal",
        group_name="facThree",
        groups=["A", "A", "A", "B", "B", "B", "C", "C", "C", "C"],
    )
    err_work = {
        "work_id": "a_err",
        "revision": 1,
        "output_dir": str(tmp_path / "session" / "a_err" / "results_1"),
        "view_refs": [{"dataset_id": "ds-1", "view_id": "v-err-1", "path": str(bad_view)}],
        "payload": {
            "module": "jaspTTestsNeo",
            "analysis": "TTestIndependentSamples",
            "options": {
                "dependent": {"value": [tok_s3], "types": ["scale"]},
                "group": {"value": tok_g3, "types": "nominal"},
            },
        },
    }
    status_e, doc_e, _ = execute_work_item(err_work, mods, cancel_event=threading.Event())
    assert status_e == "validationError"
    assert "facThree" in doc_e["errorMessage"]
    assert doc_e["nodes"][0]["status"] == "complete"
    assert doc_e["nodes"][0]["level"] == "warning"
    assert "facThree" in doc_e["nodes"][0]["content"]
    _assert_no_leaked_tokens_in_display_fields(doc_e)


def test_execute_work_item_with_qml_wrapped_options_and_empty_state(tmp_path: Path) -> None:
    view_path = tmp_path / "view.json"
    tok_score, tok_group = _write_jasp_view_ipc(view_path)
    out_dir = tmp_path / "session" / "a1" / "results_0"
    mods = jasp.discover_modules()
    assert "jaspTTestsNeo" in mods

    # 1. Empty selection (form first opened) -> graceful complete with info callout
    empty_work = {
        "work_id": "a1",
        "revision": 0,
        "output_dir": str(out_dir),
        "view_refs": [{"dataset_id": "ds-1", "view_id": "v-test-1", "path": str(view_path)}],
        "payload": {
            "module": "jaspTTestsNeo",
            "analysis": "TTestIndependentSamples",
            "options": {
                "dependent": {"value": [], "types": []},
                "group": {"value": "", "types": ""},
                ".meta": {},
            },
        },
    }
    status, doc, _ = execute_work_item(empty_work, mods, cancel_event=threading.Event())
    assert status == "complete"
    assert doc["schemaVersion"] == "neo-v2"
    assert any(n["type"] == "callout" for n in doc["nodes"])

    # 2. Full QML-style wrapped variables (D11 tokens) + raincloud preserving `__base_row`
    full_work = {
        "work_id": "a1",
        "revision": 1,
        "output_dir": str(tmp_path / "session" / "a1" / "results_1"),
        "view_refs": [{"dataset_id": "ds-1", "view_id": "v-test-1", "path": str(view_path)}],
        "payload": {
            "module": "jaspTTestsNeo",
            "analysis": "TTestIndependentSamples",
            "options": {
                "dependent": {"value": [tok_score], "types": ["scale"]},
                "group": {"value": tok_group, "types": "nominal"},
                "student": True,
                "welch": True,
                "alternative": "twoSided",
                "mean_difference": True,
                "mean_difference_ci": True,
                "mean_difference_ci_level": 95,
                "raincloud_plot": True,
            },
        },
    }
    status2, doc2, ver = execute_work_item(full_work, mods, cancel_event=threading.Event())
    assert status2 == "complete"
    assert ver == "0.1.0"
    assert doc2["schemaVersion"] == "neo-v2"
    _assert_no_leaked_tokens_in_display_fields(doc2)
    rain_node = next(n for n in doc2["nodes"] if n["id"] == "plots/raincloud/Score")
    assert rain_node["title"] == "Raincloud Plot — Score"
    # Verify __base_row survived into the Vega-Lite datasets!
    datasets = rain_node["spec"].get("datasets", {})
    pts_values = next(
        rows
        for rows in datasets.values()
        if isinstance(rows, list) and rows and isinstance(rows[0], dict) and "_row_id" in rows[0]
    )
    assert sorted(r["_row_id"] for r in pts_values) == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]


def test_live_nng_worker_handshake_and_work(tmp_path: Path) -> None:
    """End-to-end NNG socket test: mock orchestrator (Rep0 + Pair1) <-> real `run_worker`."""
    ctrl_url = f"ipc://{tmp_path / 'ctrl.sock'}"
    chan_url = f"ipc://{tmp_path / 'chan.sock'}"
    view_path = tmp_path / "view.json"
    tok_score, tok_group = _write_jasp_view_ipc(view_path)
    out_dir = tmp_path / "session" / "a1" / "results_0"

    received_frames: list[dict[str, Any]] = []
    server_errors: list[Exception] = []

    def mock_orchestrator() -> None:
        try:
            with pynng.Rep0(listen=ctrl_url, recv_timeout=5000, send_timeout=5000) as rep, \
                 pynng.Pair1(listen=chan_url, recv_timeout=5000, send_timeout=5000) as pair:
                reg, _ = unpack_frame(rep.recv())
                received_frames.append(reg)
                assert reg["type"] == "register"
                caps = reg["capabilities"]
                assert any(c["name"] == "jaspTTestsNeo" and c["base_uri"].endswith("/jaspTTestsNeo/") for c in caps)
                rep.send(pack_frame({
                    "v": 1,
                    "type": "register_ack",
                    "ok": True,
                    "runner_id": "r-test-1",
                    "channel_url": chan_url,
                }))

                act, _ = unpack_frame(pair.recv())
                received_frames.append(act)
                assert act["type"] == "activity"

                pair.send(pack_frame({
                    "v": 1,
                    "id": "w-req-1",
                    "type": "work",
                    "session_id": "s-1",
                    "work_id": "a1",
                    "revision": 0,
                    "output_dir": str(out_dir),
                    "view_refs": [{"dataset_id": "ds-1", "view_id": "v-test-1", "path": str(view_path)}],
                    "kind": "analysis_ng",
                    "payload": {
                        "module": "jaspTTestsNeo",
                        "module_version": "0.1.0",
                        "analysis": "TTestIndependentSamples",
                        "options": {"dependent": [tok_score], "group": tok_group, "student": True},
                    },
                }))

                while True:
                    msg, _ = unpack_frame(pair.recv())
                    received_frames.append(msg)
                    if msg.get("type") == "result" and msg.get("status") != "running":
                        break
        except Exception as exc:
            server_errors.append(exc)

    srv = threading.Thread(target=mock_orchestrator, daemon=True)
    srv.start()

    worker_thread = threading.Thread(
        target=lambda: run_worker(ctrl_url, dev=True, module_filter="jaspTTestsNeo", idle_timeout_s=5.0),
        daemon=True,
    )
    worker_thread.start()
    srv.join(timeout=10.0)
    worker_thread.join(timeout=5.0)

    assert not server_errors, f"Server errors: {server_errors}"
    terminals = [m for m in received_frames if m.get("type") == "result" and m.get("status") == "complete"]
    assert len(terminals) == 1
    results = terminals[0]["payload"]["results"]
    assert results["schemaVersion"] == "neo-v2"
    _assert_no_leaked_tokens_in_display_fields(results)
    assert (out_dir / "results.json").is_file()


def test_removing_dependent_hits_cas_across_different_view_ids_and_reads_zero_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Removing 1 of 2 dependents mints a new `view_id`, yet untouched dependents hit CAS in O(1)."""
    tok_s1 = _d11_token("smallEffect")
    tok_s2 = _d11_token("nullEffect")
    tok_g = _d11_token("group")

    row_mask_hash = "rmh-fixed-abc123"
    ch_s1 = "ch-smallEffect-v0"
    ch_s2 = "ch-nullEffect-v0"
    ch_g = "ch-group-v0"

    cols_dir = tmp_path / "cols"
    rows_dir = tmp_path / "rows"
    s1_blob = cols_dir / f"{ch_s1}.arrow"
    s2_blob = cols_dir / f"{ch_s2}.arrow"
    g_blob = cols_dir / f"{ch_g}.arrow"
    r_blob = rows_dir / f"{row_mask_hash}.arrow"
    _write_single_col_blob(s1_blob, pl.Series("c0", [1.0, 2.0, 3.0, 4.0], dtype=pl.Float64))
    _write_single_col_blob(s2_blob, pl.Series("c0", [5.0, 6.0, 7.0, 8.0], dtype=pl.Float64))
    _write_single_col_blob(g_blob, pl.Series("c0", ["A", "A", "B", "B"], dtype=pl.String))
    _write_single_col_blob(r_blob, pl.Series("__base_row", [0, 1, 2, 3], dtype=pl.Int32))

    def _write_view(path: Path, *, view_id: str, include_s2: bool) -> None:
        columns: list[dict[str, Any]] = [
            {
                "name": f"{tok_s1}_scale",
                "display_name": "smallEffect",
                "measure": "scale",
                "data_type": "float64",
                "nullable": True,
                "col_hash": ch_s1,
                "blob": str(s1_blob),
                "blob_col": "c0",
                "view": {"source_token": tok_s1, "cast": "scale"},
            },
            {
                "name": f"{tok_g}_nominal",
                "display_name": "group",
                "measure": "nominal",
                "data_type": "dictionary",
                "nullable": True,
                "col_hash": ch_g,
                "blob": str(g_blob),
                "blob_col": "c0",
                "levels": ["A", "B"],
                "view": {"source_token": tok_g, "cast": "nominal"},
            },
        ]
        if include_s2:
            columns.insert(
                1,
                {
                    "name": f"{tok_s2}_scale",
                    "display_name": "nullEffect",
                    "measure": "scale",
                    "data_type": "float64",
                    "nullable": True,
                    "col_hash": ch_s2,
                    "blob": str(s2_blob),
                    "blob_col": "c0",
                    "view": {"source_token": tok_s2, "cast": "scale"},
                },
            )
        meta = {
            "format_version": "jasp-table-v3",
            "kind": "view",
            "dataset_id": "ds-1",
            "dataset_uid": "uid-cas",
            "revision": 0,
            "rows": 4,
            "row_rev": 0,
            "columns": columns,
            "view": {
                "view_id": view_id,
                "row_mask_hash": row_mask_hash,
                "base_row": {
                    "blob": str(r_blob),
                    "blob_col": "__base_row",
                    "base_rows": 4,
                    "base_row_rev": 0,
                },
                "spec": {},
            },
        }
        path.write_text(json.dumps(meta), encoding="utf-8")

    v_two = tmp_path / "v_two.json"
    v_one = tmp_path / "v_one.json"
    _write_view(v_two, view_id="v-two-deps", include_s2=True)
    _write_view(v_one, view_id="v-one-dep", include_s2=False)

    # Verify O(1) manifest fast path: `DatasetFingerprints.from_manifest` MUST NOT open any Arrow file!
    scan_calls: list[str] = []
    real_scan_ipc = pl.scan_ipc

    def _tracking_scan_ipc(source: Any, *args: Any, **kwargs: Any) -> Any:
        scan_calls.append(str(source))
        return real_scan_ipc(source, *args, **kwargs)

    monkeypatch.setattr(pl, "scan_ipc", _tracking_scan_ipc)
    _ = DatasetFingerprints.from_manifest(v_two, dataset_id="ds-1")
    assert scan_calls == []

    calls: dict[str, int] = {}

    @jasp.step(cache="always")
    def summarize_var(sub: jasp.DatasetView, var: str, grp: str) -> float:
        calls[var] = calls.get(var, 0) + 1
        return float(sub.to_polars()[var].mean())

    @jasp.analysis("TwoDepDemo")
    def two_dep_demo(data: jasp.Dataset, opts: dict[str, Any]) -> jasp.Report:
        rep = jasp.Report()
        for v in opts["dependent"]:
            sub = data.select([v, opts["group"]])
            m = summarize_var(sub, v, opts["group"])
            rep.text(f"t_{v}", f"{v}={m:.2f}")
        return rep

    mod = jasp.JaspModule(name="demoMod", version="0.1.0", analyses={"TwoDepDemo": two_dep_demo})
    modules = {"demoMod": mod}

    out0 = tmp_path / "s-1" / "a0" / "results_0"
    out1 = tmp_path / "s-1" / "a0" / "results_1"

    status0, _, _ = execute_work_item(
        {
            "work_id": "a0",
            "revision": 0,
            "output_dir": str(out0),
            "view_refs": [{"dataset_id": "ds-1", "view_id": "v-two-deps", "path": str(v_two)}],
            "payload": {
                "module": "demoMod",
                "analysis": "TwoDepDemo",
                "options": {"dependent": [tok_s1, tok_s2], "group": tok_g},
            },
        },
        modules,
        cancel_event=threading.Event(),
    )
    assert status0 == "complete"
    assert calls == {tok_s1: 1, tok_s2: 1}

    # Remove `nullEffect` -> new view file & new `view_id`, yet `smallEffect` MUST hit CAS!
    status1, _, _ = execute_work_item(
        {
            "work_id": "a0",
            "revision": 1,
            "output_dir": str(out1),
            "view_refs": [{"dataset_id": "ds-1", "view_id": "v-one-dep", "path": str(v_one)}],
            "payload": {
                "module": "demoMod",
                "analysis": "TwoDepDemo",
                "options": {"dependent": [tok_s1], "group": tok_g},
            },
        },
        modules,
        cancel_event=threading.Event(),
    )
    assert status1 == "complete"
    assert calls == {tok_s1: 1, tok_s2: 1}


def test_v3_c0_named_blobs_polars_multi_column(tmp_path: Path) -> None:
    """1-column `jasp-table-v3` blobs use fixed internal Arrow field name `"c0"` so base dataset blobs
    can be zero-copy hardlinked into views; Polars reads must alias them to their logical/physical
    output names without duplicate-column collisions."""
    cols_dir = tmp_path / "views" / "cols"
    rows_dir = tmp_path / "views" / "rows"
    cols_dir.mkdir(parents=True, exist_ok=True)
    rows_dir.mkdir(parents=True, exist_ok=True)

    tok_a = _d11_token("alpha")
    tok_b = _d11_token("beta")
    a_blob = cols_dir / "a.arrow"
    b_blob = cols_dir / "b.arrow"
    r_blob = rows_dir / "r.arrow"
    pl.DataFrame({"c0": [1.5, 2.5, 3.5]}).write_ipc(a_blob, compression="lz4")
    pl.DataFrame({"c0": ["x", "y", "x"]}).write_ipc(b_blob, compression="lz4")
    pl.DataFrame({"__base_row": pl.Series([0, 1, 2], dtype=pl.Int32)}).write_ipc(r_blob, compression="lz4")

    manifest_path = tmp_path / "views" / "v_test.json"
    manifest_path.write_text(
        json.dumps(
            {
                "format_version": "jasp-table-v3",
                "kind": "view",
                "dataset_id": "ds-1",
                "dataset_uid": "uid-c0",
                "revision": 0,
                "rows": 3,
                "row_rev": 0,
                "columns": [
                    {
                        "name": f"{tok_a}_scale",
                        "display_name": "alpha",
                        "measure": "scale",
                        "data_type": "float64",
                        "nullable": True,
                        "col_hash": "ha",
                        "blob": str(a_blob),
                        "blob_col": "c0",
                        "view": {"source_token": tok_a, "cast": "scale"},
                    },
                    {
                        "name": f"{tok_b}_nominal",
                        "display_name": "beta",
                        "measure": "nominal",
                        "data_type": "dictionary",
                        "nullable": True,
                        "col_hash": "hb",
                        "blob": str(b_blob),
                        "blob_col": "c0",
                        "levels": ["y", "x"],
                        "view": {"source_token": tok_b, "cast": "nominal"},
                    },
                ],
                "view": {
                    "view_id": "v_test",
                    "row_mask_hash": "rhash_0",
                    "base_row": {
                        "blob": "rows/r.arrow",
                        "blob_col": "__base_row",
                        "base_rows": 3,
                        "base_row_rev": 0,
                    },
                    "spec": {},
                },
            }
        ),
        encoding="utf-8",
    )

    ds = jasp.Dataset(manifest_path)
    full_pl = ds.to_polars()
    assert full_pl.columns == [f"{tok_a}_scale", f"{tok_b}_nominal"]
    assert full_pl[f"{tok_a}_scale"].to_list() == [1.5, 2.5, 3.5]
    assert isinstance(full_pl.schema[f"{tok_b}_nominal"], pl.Enum)
    assert full_pl.schema[f"{tok_b}_nominal"].categories.to_list() == ["y", "x"]

    sub = ds.select([tok_a, "beta"])
    sub_pl = sub.to_polars()
    assert sub_pl.columns == [tok_a, "beta"]
    assert sub_pl["beta"].to_list() == ["x", "y", "x"]
    assert isinstance(sub_pl.schema["beta"], pl.Enum)
    assert sub_pl.schema["beta"].categories.to_list() == ["y", "x"]


def test_v3_dataset_passthrough_o1_fingerprint_and_projected_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass-through `jasp-table-v3` `kind='dataset'` manifests resolve fingerprints in O(1) without
    opening any `.arrow` blobs, and support Polars multi-column reads over `"c0"` blobs."""
    ds_dir = tmp_path / "datasets" / "ds-1"
    cols_dir = ds_dir / "cols"
    cols_dir.mkdir(parents=True, exist_ok=True)

    tok_x = _d11_token("score")
    tok_g = _d11_token("group")
    pl.DataFrame({"c0": [10.0, 20.0, 30.0]}).write_ipc(cols_dir / "x.arrow", compression="lz4")
    pl.DataFrame({"c0": ["A", "B", "A"]}).write_ipc(cols_dir / "g.arrow", compression="lz4")

    manifest_path = ds_dir / "rev_0.json"
    manifest_path.write_text(
        json.dumps(
            {
                "format_version": "jasp-table-v3",
                "kind": "dataset",
                "dataset_id": "ds-1",
                "dataset_uid": "uid-123",
                "revision": 0,
                "rows": 3,
                "row_rev": 0,
                "columns": [
                    {
                        "name": tok_x,
                        "display_name": "score",
                        "measure": "scale",
                        "data_type": "float64",
                        "nullable": True,
                        "col_hash": "hx-0",
                        "blob": "cols/x.arrow",
                        "blob_col": "c0",
                    },
                    {
                        "name": tok_g,
                        "display_name": "group",
                        "measure": "nominal",
                        "data_type": "dictionary",
                        "nullable": True,
                        "col_hash": "hg-0",
                        "blob": "cols/g.arrow",
                        "blob_col": "c0",
                        "levels": ["B", "A"],
                    },
                ],
                "storage": {"next_rev": 1, "filters": []},
            }
        ),
        encoding="utf-8",
    )

    # Fingerprinting a `jasp-table-v3` manifest MUST NOT open any Arrow file.
    def _forbid_scan(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("O(1) v3 manifest fingerprinting must not open Arrow IPC files")

    monkeypatch.setattr(pl, "scan_ipc", _forbid_scan)
    monkeypatch.setattr(pl, "read_ipc", _forbid_scan)
    fps = DatasetFingerprints.from_manifest(manifest_path, dataset_id="ds-1")
    assert fps.display_name(tok_x) == "score"
    assert fps.resolve_physical("score") == tok_x
    assert fps.resolve_physical("group") == tok_g
    monkeypatch.undo()

    ds = jasp.Dataset(manifest_path, fps)
    df = ds.select(["score", tok_g]).to_polars()
    assert df.columns == ["score", tok_g]
    assert df["score"].to_list() == [10.0, 20.0, 30.0]
    assert df[tok_g].to_list() == ["A", "B", "A"]
    assert isinstance(df.schema[tok_g], pl.Enum)
    assert df.schema[tok_g].categories.to_list() == ["B", "A"]


def test_clumped_multiblob_v3_dataset_and_view_reads_grouped_and_ordered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clumped multi-column `jasp-table-v3` dataset & view manifests honor `blob_col`, open each
    distinct blob ONCE, and preserve exact requested column ordering even when interleaved."""
    ds_dir = tmp_path / "datasets" / "ds-clumped"
    cols_dir = ds_dir / "cols"
    cols_dir.mkdir(parents=True, exist_ok=True)

    pl.DataFrame({"c0": [1.0, 2.0, 3.0], "c1": ["A", "B", "A"]}).write_ipc(
        cols_dir / "g0.arrow", compression="lz4"
    )
    pl.DataFrame({"c0": [10.0, 20.0, 30.0], "c1": [100.0, 200.0, 300.0]}).write_ipc(
        cols_dir / "g1.arrow", compression="lz4"
    )

    toks = [_d11_token(n) for n in ("a", "b", "c", "d")]
    ds_manifest = ds_dir / "rev_0.json"
    ds_manifest.write_text(
        json.dumps(
            {
                "format_version": "jasp-table-v3",
                "kind": "dataset",
                "dataset_id": "ds-clumped",
                "dataset_uid": "uid-clump",
                "revision": 0,
                "rows": 3,
                "row_rev": 0,
                "columns": [
                    {
                        "name": toks[0],
                        "display_name": "a",
                        "measure": "scale",
                        "data_type": "float64",
                        "nullable": True,
                        "col_hash": "h0",
                        "blob": "cols/g0.arrow",
                        "blob_col": "c0",
                    },
                    {
                        "name": toks[1],
                        "display_name": "b",
                        "measure": "nominal",
                        "data_type": "dictionary",
                        "nullable": True,
                        "col_hash": "h1",
                        "blob": "cols/g0.arrow",
                        "blob_col": "c1",
                        "levels": ["A", "B"],
                    },
                    {
                        "name": toks[2],
                        "display_name": "c",
                        "measure": "scale",
                        "data_type": "float64",
                        "nullable": True,
                        "col_hash": "h2",
                        "blob": "cols/g1.arrow",
                        "blob_col": "c0",
                    },
                    {
                        "name": toks[3],
                        "display_name": "d",
                        "measure": "scale",
                        "data_type": "float64",
                        "nullable": True,
                        "col_hash": "h3",
                        "blob": "cols/g1.arrow",
                        "blob_col": "c1",
                    },
                ],
                "storage": {"next_rev": 1, "filters": []},
            }
        ),
        encoding="utf-8",
    )

    opened_blobs: list[str] = []
    real_scan_ipc = pl.scan_ipc

    def _count_scan_ipc(source: Any, *args: Any, **kwargs: Any) -> Any:
        opened_blobs.append(str(source))
        return real_scan_ipc(source, *args, **kwargs)

    monkeypatch.setattr(pl, "scan_ipc", _count_scan_ipc)

    ds = jasp.Dataset(ds_manifest, dataset_id="ds-clumped")
    # Interleaved selection across g1, g0, g1, g0 -> only 2 unique blobs opened (once each)!
    view = ds.select(["d", "a", "c", "b"])
    df = view.to_polars()
    assert len(opened_blobs) == 2
    assert df.columns == ["d", "a", "c", "b"]
    assert df["d"].to_list() == [100.0, 200.0, 300.0]
    assert df["a"].to_list() == [1.0, 2.0, 3.0]
    assert df["c"].to_list() == [10.0, 20.0, 30.0]
    assert df["b"].to_list() == ["A", "B", "A"]
    assert isinstance(df.schema["b"], pl.Enum)

    # Clumped `kind == "view"` manifest referencing both blobs via absolute paths:
    view_manifest = tmp_path / "view_clumped.json"
    row_blob = tmp_path / "rows.arrow"
    pl.DataFrame({"__base_row": pl.Series([0, 1, 2], dtype=pl.Int32)}).write_ipc(
        row_blob, compression="lz4"
    )
    view_manifest.write_text(
        json.dumps(
            {
                "format_version": "jasp-table-v3",
                "kind": "view",
                "dataset_id": "ds-clumped",
                "dataset_uid": "uid-clump",
                "revision": 0,
                "rows": 3,
                "row_rev": 0,
                "columns": [
                    {
                        "name": f"{toks[2]}_scale",
                        "display_name": "c",
                        "measure": "scale",
                        "data_type": "float64",
                        "nullable": True,
                        "col_hash": "h2",
                        "blob": str(cols_dir / "g1.arrow"),
                        "blob_col": "c0",
                        "view": {"source_token": toks[2], "cast": "scale"},
                    },
                    {
                        "name": f"{toks[0]}_scale",
                        "display_name": "a",
                        "measure": "scale",
                        "data_type": "float64",
                        "nullable": True,
                        "col_hash": "h0",
                        "blob": str(cols_dir / "g0.arrow"),
                        "blob_col": "c0",
                        "view": {"source_token": toks[0], "cast": "scale"},
                    },
                    {
                        "name": f"{toks[1]}_nominal",
                        "display_name": "b",
                        "measure": "nominal",
                        "data_type": "dictionary",
                        "nullable": True,
                        "col_hash": "h1",
                        "blob": str(cols_dir / "g0.arrow"),
                        "blob_col": "c1",
                        "levels": ["B", "A"],
                        "view": {"source_token": toks[1], "cast": "nominal"},
                    },
                ],
                "view": {
                    "view_id": "v-clump",
                    "row_mask_hash": "rmh-clump",
                    "base_row": {
                        "blob": str(row_blob),
                        "blob_col": "__base_row",
                        "base_rows": 3,
                        "base_row_rev": 0,
                    },
                    "spec": {},
                },
            }
        ),
        encoding="utf-8",
    )
    opened_blobs.clear()
    vds = jasp.Dataset(view_manifest, dataset_id="ds-clumped")
    vdf = vds.select(["b", "c", "a"]).to_polars()
    assert len(opened_blobs) == 2
    assert vdf.columns == ["b", "c", "a"]
    assert vdf["b"].to_list() == ["A", "B", "A"]
    assert isinstance(vdf.schema["b"], pl.Enum)
    assert vdf.schema["b"].categories.to_list() == ["B", "A"]
    assert vdf["c"].to_list() == [10.0, 20.0, 30.0]
    assert vdf["a"].to_list() == [1.0, 2.0, 3.0]



def test_discover_worker_url_cross_platform(tmp_path: Path) -> None:
    from jasp.worker import discover_worker_url, normalize_nng_url, resolve_channel_url

    # 1. Env var precedence: JASP_ORCH_WORKER_URL > JASP_ORCH_URL
    assert (
        discover_worker_url(
            env={"JASP_ORCH_WORKER_URL": "ipc:///from-worker", "JASP_ORCH_URL": "ipc:///from-url"},
            platform_name="linux",
        )
        == "ipc:///from-worker"
    )
    assert discover_worker_url(env={"JASP_ORCH_URL": "tcp://127.0.0.1:9556"}, platform_name="linux") == "tcp://127.0.0.1:9556"

    # 2. Linux XDG_DATA_HOME worker-url
    xdg = tmp_path / "xdg"
    (xdg / "JASP" / "orchestrator").mkdir(parents=True)
    (xdg / "JASP" / "orchestrator" / "worker-url").write_text("ipc:///run/jasp-w.sock\n", encoding="utf-8")
    assert discover_worker_url(env={"XDG_DATA_HOME": str(xdg)}, platform_name="linux", temp_dir=tmp_path / "empty_tmp") == "ipc:///run/jasp-w.sock"

    # 3. macOS Application Support worker-url
    mac_home = tmp_path / "mac_home"
    (mac_home / "Library" / "Application Support" / "JASP" / "orchestrator").mkdir(parents=True)
    (mac_home / "Library" / "Application Support" / "JASP" / "orchestrator" / "worker-url").write_text(
        "ipc:///tmp/mac-worker.sock\n", encoding="utf-8"
    )
    assert discover_worker_url(env={}, platform_name="darwin", home=mac_home, temp_dir=tmp_path / "empty_tmp") == "ipc:///tmp/mac-worker.sock"

    # 4. Windows LOCALAPPDATA worker-url + default named-pipe fallback
    win_local = tmp_path / "win_local"
    assert discover_worker_url(env={"LOCALAPPDATA": str(win_local)}, platform_name="win32", temp_dir=tmp_path / "empty_tmp") == "ipc://jasp-orch-worker"
    (win_local / "JASP" / "orchestrator").mkdir(parents=True)
    (win_local / "JASP" / "orchestrator" / "worker-url").write_text("ipc://jasp-custom-pipe\n", encoding="utf-8")
    assert discover_worker_url(env={"LOCALAPPDATA": str(win_local)}, platform_name="win32", temp_dir=tmp_path / "empty_tmp") == "ipc://jasp-custom-pipe"

    # 5. Unix fallback socket `s/worker-ctrl.sock`
    sock_root = tmp_path / "sock_root"
    (sock_root / "s").mkdir(parents=True)
    sock_file = sock_root / "s" / "worker-ctrl.sock"
    sock_file.write_text("", encoding="utf-8")
    assert discover_worker_url(orch_root=sock_root, env={}, platform_name="linux") == f"ipc://{sock_file}"

    # 6. Actionable RuntimeError when nothing exists
    with pytest.raises(RuntimeError, match="Developer mode"):
        discover_worker_url(orch_root=tmp_path / "nonexistent", env={}, platform_name="linux")

    # 7. Wildcard TCP channel rewrite + winpipe normalization
    assert resolve_channel_url("tcp://0.0.0.0:41234", "tcp://192.168.1.50:9556") == "tcp://192.168.1.50:41234"
    assert resolve_channel_url("tcp://[::]:41234", "tcp://host.docker.internal:9556") == "tcp://host.docker.internal:41234"
    assert resolve_channel_url("tcp://127.0.0.1:41234", "tcp://192.168.1.50:9556") == "tcp://127.0.0.1:41234"
    assert normalize_nng_url("winpipe://jasp-orch-worker") == "ipc://jasp-orch-worker"
    assert normalize_nng_url("ipc:///tmp/w.sock") == "ipc:///tmp/w.sock"


def test_resolve_dev_modules_from_path_and_instance(tmp_path: Path) -> None:
    from jasp.dev import resolve_dev_modules

    # Create a mini standalone module checkout with pyproject.toml + src/
    mod_root = tmp_path / "mini_mod_repo"
    pkg_dir = mod_root / "src" / "mini_jasp_pkg"
    ui_dir = pkg_dir / "jaspMiniDemo"
    ui_dir.mkdir(parents=True)
    (mod_root / "pyproject.toml").write_text(
        '[project]\nname = "mini-jasp-pkg"\nversion = "0.2.0"\n'
        '[project.entry-points."jasp.modules"]\nmini = "mini_jasp_pkg:MODULE"\n',
        encoding="utf-8",
    )
    (pkg_dir / "__init__.py").write_text(
        "from pathlib import Path\nimport jasp\n"
        "@jasp.analysis('Ping')\n"
        "def ping(data, opts):\n"
        "    r = jasp.Report(); r.text('ok', 'pong'); return r\n"
        "MODULE = jasp.JaspModule(name='jaspMiniDemo', version='0.2.0', analyses={'Ping': ping}, "
        "ui_dir=Path(__file__).parent / 'jaspMiniDemo')\n",
        encoding="utf-8",
    )

    loaded = resolve_dev_modules(module_paths=[mod_root])
    assert list(loaded.keys()) == ["jaspMiniDemo"]
    assert loaded["jaspMiniDemo"].version == "0.2.0"

    # Direct in-memory JaspModule + ui_dir override
    alt_ui = tmp_path / "jaspMiniDemo"
    alt_ui.mkdir()
    direct = resolve_dev_modules(modules=loaded["jaspMiniDemo"], ui_dir=alt_ui)
    assert direct["jaspMiniDemo"].ui_dir == alt_ui.resolve()


def test_attach_dev_session_caller_thread_fresh_cas_and_abort(tmp_path: Path) -> None:
    """Verify dev attach executes on the caller thread, uses fresh per-attach CAS, and supports cooperative abort."""
    import time

    exec_threads: list[int] = []
    step_calls = 0
    started_slow = threading.Event()

    @jasp.step(cache="always")
    def expensive_step(x: int) -> int:
        nonlocal step_calls
        step_calls += 1
        return x * 10

    @jasp.analysis("DevProbe")
    def dev_probe(data: jasp.Dataset, opts: dict[str, Any]) -> jasp.Report:
        exec_threads.append(threading.get_ident())
        r = jasp.Report()
        if opts.get("sleep_for_abort"):
            started_slow.set()
            for _ in range(200):
                jasp.check_cancelled()
                time.sleep(0.01)
        val = expensive_step(int(opts.get("x", 3)))
        r.text("out", f"val={val}")
        with jasp.progress("Finishing probe", total=2, min_interval_s=0.0) as bar:
            bar.advance(1)
        return r

    mod = jasp.JaspModule(name="jaspDevProbe", version="0.1.0", analyses={"DevProbe": dev_probe})
    ctrl_url = f"ipc://{tmp_path}/dev-ctrl.sock"
    chan_url = f"ipc://{tmp_path}/dev-chan.sock"
    out_dir = tmp_path / "session" / "w1" / "rev1"
    out_dir.mkdir(parents=True)

    reg_seen: dict[str, Any] = {}
    results_seen: list[dict[str, Any]] = []
    prog_frames_seen: list[dict[str, Any]] = []

    def fake_orch() -> None:
        def recv_terminal(pair: Any) -> dict[str, Any]:
            while True:
                msg, _ = unpack_frame(pair.recv())
                if msg.get("type") == "result":
                    if msg.get("status") == "running":
                        if str(msg.get("id", "")).startswith("py-prog"):
                            prog_frames_seen.append(msg)
                        continue
                    return msg

        with pynng.Rep0(listen=ctrl_url, recv_timeout=5000) as rep, pynng.Pair1(listen=chan_url, recv_timeout=5000) as pair:
            reg_raw = rep.recv()
            reg, _ = unpack_frame(reg_raw)
            reg_seen.update(reg)
            rep.send(pack_frame({"v": 1, "type": "register_ack", "ok": True, "runner_id": "r-dev-1", "channel_url": chan_url}))

            # Run 1: miss -> persists into dev fresh CAS (NOT into out_dir.parent/.jasp_cas)
            act, _ = unpack_frame(pair.recv())
            assert act["type"] == "activity"
            pair.send(pack_frame({
                "v": 1, "id": "m1", "type": "work", "work_id": "w1", "revision": 1, "session_id": "s1",
                "output_dir": str(out_dir),
                "payload": {"module": "jaspDevProbe", "analysis": "DevProbe", "options": {"x": 4}},
            }))
            results_seen.append(recv_terminal(pair))

            # Run 2: same inputs within same attach -> CAS HIT!
            act, _ = unpack_frame(pair.recv())
            assert act["type"] == "activity"
            pair.send(pack_frame({
                "v": 1, "id": "m2", "type": "work", "work_id": "w1", "revision": 2, "session_id": "s1",
                "output_dir": str(out_dir),
                "payload": {"module": "jaspDevProbe", "analysis": "DevProbe", "options": {"x": 4}},
            }))
            results_seen.append(recv_terminal(pair))

            # Run 3: cooperative abort via background watcher while analysis runs on caller thread!
            act, _ = unpack_frame(pair.recv())
            assert act["type"] == "activity"
            pair.send(pack_frame({
                "v": 1, "id": "m3", "type": "work", "work_id": "w1", "revision": 3, "session_id": "s1",
                "output_dir": str(out_dir),
                "payload": {"module": "jaspDevProbe", "analysis": "DevProbe", "options": {"sleep_for_abort": True}},
            }))
            assert started_slow.wait(timeout=3.0)
            pair.send(pack_frame({"v": 1, "id": "ab1", "type": "abort", "work_id": "w1"}))
            results_seen.append(recv_terminal(pair))
            # Closing `pair` cleanly triggers pipe_closed so dev session detaches.

    orch_thread = threading.Thread(target=fake_orch, daemon=True)
    orch_thread.start()

    caller_tid = threading.get_ident()
    jasp.attach_dev_session(ctrl_url, modules=mod, no_ui=True, idle_timeout_s=10.0)
    orch_thread.join(timeout=5.0)
    assert not orch_thread.is_alive()

    # Registration metadata
    assert reg_seen["dev"] is True
    assert reg_seen["priority"] == 10
    assert str(reg_seen["runner_id"]).startswith("dev-python-")
    assert "base_uri" not in reg_seen["capabilities"][0]
    assert reg_seen["environment"]["view_formats"] == ["jasp-table-v3"]
    assert reg_seen["environment"]["result_schemas"] == ["neo-v2"]

    # Every run executed directly on the calling thread (required for pdb / IDE breakpoints)
    assert exec_threads == [caller_tid, caller_tid, caller_tid]
    # Run 1 missed, Run 2 hit fresh per-attach CAS -> step ran exactly once!
    assert step_calls == 1
    assert results_seen[0]["status"] == "complete"
    assert results_seen[1]["status"] == "complete"
    assert results_seen[2]["status"] == "aborted"
    # Progress frames must stay slim (never re-attach the accumulated ResultDocument)
    assert len(prog_frames_seen) >= 2
    assert all((m.get("payload") or {}).get("results") is None for m in prog_frames_seen)
    # Fresh dev CAS never polluted the session's shared `.jasp_cas` dir!
    assert not (out_dir.parent / ".jasp_cas").exists()


def test_resolve_datasets_per_slot_filtered_views_including_self_join(tmp_path: Path) -> None:
    """Slot-tagged `view_refs` bind independent filtered views per slot, even for a self-join on ds-1."""
    from jasp.worker import _resolve_datasets_from_work

    left_path = tmp_path / "left_view.json"
    right_path = tmp_path / "right_view.json"
    jasp.Dataset.from_polars(pl.DataFrame({"id": [1, 2], "x": [10.0, 20.0]}), left_path, dataset_id="ds-1")
    jasp.Dataset.from_polars(pl.DataFrame({"id": [3, 4], "x": [30.0, 40.0]}), right_path, dataset_id="ds-1")

    work = {
        "dataset_ids": ["ds-1"],
        "dataset_slots": {"left": "ds-1", "right": "ds-1"},
        "view_refs": [
            {"dataset_id": "ds-1", "slot": "left", "view_id": "v-left", "path": str(left_path)},
            {"dataset_id": "ds-1", "slot": "right", "view_id": "v-right", "path": str(right_path)},
        ],
    }
    resolved = _resolve_datasets_from_work(work)
    assert set(resolved.keys()) == {"left", "right"}
    assert resolved["left"] is not resolved["right"]
    assert resolved["left"].to_polars()["id"].to_list() == [1, 2]
    assert resolved["right"].to_polars()["id"].to_list() == [3, 4]

    # When both slots share the same resolved path, they reuse one Dataset instance.
    work_shared = {
        "dataset_ids": ["ds-1"],
        "dataset_slots": {"left": "ds-1", "right": "ds-1"},
        "view_refs": [
            {"dataset_id": "ds-1", "slot": "left", "view_id": "v-same", "path": str(left_path)},
            {"dataset_id": "ds-1", "slot": "right", "view_id": "v-same", "path": str(left_path)},
        ],
    }
    resolved_shared = _resolve_datasets_from_work(work_shared)
    assert resolved_shared["left"] is resolved_shared["right"]


def test_worker_lazy_module_resolves_once_and_handles_load_failure(tmp_path: Path) -> None:
    """Worker resolves `LazyJaspModule` on first work item, caches it, and surfaces import errors cleanly."""
    from jasp.worker import execute_plot_render_item, execute_work_item

    @jasp.analysis("Echo")
    def echo_analysis(data: jasp.Dataset, opts: dict[str, Any]) -> jasp.Report:
        rep = jasp.Report()
        rep.text("msg", "hello lazy")
        return rep

    real_mod = jasp.JaspModule(
        name="LazyDemo",
        version="1.2.3",
        analyses={"Echo": echo_analysis},
    )

    loads = 0

    class FakeEntryPoint:
        name = "lazy_demo"
        value = "lazy_demo:MODULE"

        def load(self) -> jasp.JaspModule:
            nonlocal loads
            loads += 1
            return real_mod

    handle = jasp.LazyJaspModule(
        name="LazyDemo",
        version="1.2.3",
        ui_dir=None,
        entry_point=FakeEntryPoint(),  # type: ignore[arg-type]
    )
    modules: dict[str, jasp.JaspModule | jasp.LazyJaspModule] = {"LazyDemo": handle}
    assert not handle.is_loaded

    work = {
        "work_id": "w-lazy-1",
        "output_dir": str(tmp_path / "out1"),
        "payload": {
            "module": "LazyDemo",
            "module_version": "1.2.3",
            "analysis": "Echo",
            "options": {},
        },
    }
    status1, res1, ver1 = execute_work_item(work, modules, cancel_event=threading.Event(), use_cache=False)
    assert status1 == "complete"
    assert ver1 == "1.2.3"
    assert loads == 1
    assert isinstance(modules["LazyDemo"], jasp.JaspModule)
    assert res1["nodes"][0]["content"] == "hello lazy"

    # Second execution reuses the cached resolved JaspModule without calling ep.load() again.
    status2, _, _ = execute_work_item(work, modules, cancel_event=threading.Event(), use_cache=False)
    assert status2 == "complete"
    assert loads == 1

    # Broken lazy entry point surfaces a clean fatalError on both analysis and plot_render items.
    class BrokenEntryPoint:
        name = "broken_mod"
        value = "broken_mod:MODULE"

        def load(self) -> Any:
            raise ImportError("missing optional dep")

    broken_modules: dict[str, jasp.JaspModule | jasp.LazyJaspModule] = {
        "BrokenMod": jasp.LazyJaspModule(
            name="BrokenMod",
            version="0.1.0",
            ui_dir=None,
            entry_point=BrokenEntryPoint(),  # type: ignore[arg-type]
        )
    }
    bad_status, bad_res, bad_ver = execute_work_item(
        {
            "work_id": "w-bad-1",
            "payload": {"module": "BrokenMod", "module_version": "0.1.0", "analysis": "X", "options": {}},
        },
        broken_modules,
        cancel_event=threading.Event(),
        use_cache=False,
    )
    assert bad_status == "fatalError"
    assert bad_ver == "0.1.0"
    assert "missing optional dep" in str(bad_res)

    pr_status, pr_payload, pr_ver = execute_plot_render_item(
        {
            "output_dir": str(tmp_path / "pr"),
            "payload": {
                "module": "BrokenMod",
                "module_version": "0.1.0",
                "node_id": "p1",
                "recipe": "r1",
            },
        },
        broken_modules,
    )
    assert pr_status == "fatalError"
    assert pr_ver == "0.1.0"
    assert "missing optional dep" in pr_payload["error"]


def test_worker_idle_prewarm_imports_targets_and_ignores_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Idle provisioned worker pre-warms configured shared libraries incrementally and ignores missing ones."""
    import importlib
    import time
    import pynng
    import jasp.worker as worker_mod

    imported: list[str] = []
    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> Any:
        if name == "_jasp_fake_prewarm_ok":
            imported.append(name)
            return object()
        if name == "_jasp_fake_prewarm_missing":
            imported.append(name)
            raise ModuleNotFoundError(name)
        return real_import(name, package)

    monkeypatch.setattr(worker_mod, "_IDLE_PREWARM_MODULES", ("_jasp_fake_prewarm_ok", "_jasp_fake_prewarm_missing"))
    monkeypatch.setattr(worker_mod.importlib, "import_module", fake_import)

    ctrl_url = f"ipc://{tmp_path / 'pw-ctrl.sock'}"
    chan_url = f"ipc://{tmp_path / 'pw-chan.sock'}"
    done_evt = threading.Event()
    server_errors: list[Exception] = []

    def mock_orch() -> None:
        try:
            with pynng.Rep0(listen=ctrl_url, recv_timeout=5000, send_timeout=5000) as rep, pynng.Pair1(
                listen=chan_url, recv_timeout=5000, send_timeout=5000
            ) as pair:
                _reg, _ = unpack_frame(rep.recv())
                rep.send(
                    pack_frame(
                        {
                            "v": 1,
                            "type": "register_ack",
                            "ok": True,
                            "runner_id": "r-pw-1",
                            "channel_url": chan_url,
                        }
                    )
                )
                act, _ = unpack_frame(pair.recv())
                assert act["type"] == "activity"
                # Wait until idle worker has popped both pre-warm entries (each takes ~20 ms idle tick).
                deadline = time.monotonic() + 3.0
                while len(imported) < 2 and time.monotonic() < deadline:
                    time.sleep(0.02)
                done_evt.set()
        except Exception as exc:
            server_errors.append(exc)

    @jasp.analysis("Noop")
    def noop(data: jasp.Dataset, opts: dict[str, Any]) -> jasp.Report:
        return jasp.Report()

    mod = jasp.JaspModule(name="PrewarmDemo", version="0.1.0", analyses={"Noop": noop})
    srv = threading.Thread(target=mock_orch, daemon=True)
    srv.start()
    wrk = threading.Thread(
        target=lambda: run_worker(
            ctrl_url,
            dev=False,
            modules={"PrewarmDemo": mod},
            idle_timeout_s=5.0,
            prewarm=True,
        ),
        daemon=True,
    )
    wrk.start()
    srv.join(timeout=5.0)
    wrk.join(timeout=5.0)

    assert not server_errors, f"Server errors: {server_errors}"
    assert done_evt.is_set()
    assert imported == ["_jasp_fake_prewarm_ok", "_jasp_fake_prewarm_missing"]


def test_worker_fast_roundtrip_and_prompt_abort() -> None:
    import time
    import uuid

    tag = uuid.uuid4().hex
    ctrl_url = f"inproc://jasp-fast-ctrl-{tag}"
    chan_url = f"inproc://jasp-fast-chan-{tag}"
    started_long = threading.Event()
    server_errors: list[Exception] = []
    timings_ms: list[float] = []
    abort_elapsed_ms: list[float] = []

    @jasp.analysis("Trivial")
    def trivial(data: jasp.Dataset, opts: dict[str, Any]) -> jasp.Report:
        return jasp.Report()

    @jasp.analysis("Cancellable")
    def cancellable(data: jasp.Dataset, opts: dict[str, Any]) -> jasp.Report:
        started_long.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            jasp.check_cancelled()
            time.sleep(0.002)
        return jasp.Report()

    mod = jasp.JaspModule(
        name="FastLatencyDemo",
        version="0.1.0",
        analyses={"Trivial": trivial, "Cancellable": cancellable},
    )

    def mock_orch() -> None:
        try:
            with pynng.Rep0(listen=ctrl_url, recv_timeout=5000, send_timeout=5000) as rep, pynng.Pair1(
                listen=chan_url, recv_timeout=5000, send_timeout=5000
            ) as pair:
                _reg, _ = unpack_frame(rep.recv())
                rep.send(
                    pack_frame(
                        {
                            "v": 1,
                            "type": "register_ack",
                            "ok": True,
                            "runner_id": "r-fast-1",
                            "channel_url": chan_url,
                        }
                    )
                )

                # Run 3 trivial requests; verify warm round-trips stay well under 30 ms
                # (previously floored at ~50 ms by abort_watcher.join()).
                for i in range(3):
                    act, _ = unpack_frame(pair.recv())
                    assert act["type"] == "activity"
                    t0 = time.perf_counter()
                    pair.send(
                        pack_frame(
                            {
                                "v": 1,
                                "id": f"w-{i}",
                                "type": "work",
                                "work_id": f"wk-{i}",
                                "revision": 1,
                                "session_id": "s1",
                                "kind": "analysis_ng",
                                "payload": {
                                    "module": "FastLatencyDemo",
                                    "analysis": "Trivial",
                                    "options": {},
                                },
                            }
                        )
                    )
                    res, _ = unpack_frame(pair.recv())
                    timings_ms.append((time.perf_counter() - t0) * 1000.0)
                    assert res["type"] == "result"
                    assert res["status"] == "complete"

                # Mid-run abort must interrupt quickly without a 50 ms shutdown stall.
                act, _ = unpack_frame(pair.recv())
                assert act["type"] == "activity"
                pair.send(
                    pack_frame(
                        {
                            "v": 1,
                            "id": "w-abort",
                            "type": "work",
                            "work_id": "wk-abort",
                            "revision": 1,
                            "session_id": "s1",
                            "kind": "analysis_ng",
                            "payload": {
                                "module": "FastLatencyDemo",
                                "analysis": "Cancellable",
                                "options": {},
                            },
                        }
                    )
                )
                assert started_long.wait(timeout=2.0)
                t_abort = time.perf_counter()
                pair.send(pack_frame({"v": 1, "id": "ab-1", "type": "abort", "work_id": "wk-abort"}))
                res_ab, _ = unpack_frame(pair.recv())
                abort_elapsed_ms.append((time.perf_counter() - t_abort) * 1000.0)
                assert res_ab["type"] == "result"
                assert res_ab["status"] == "aborted"
        except Exception as exc:
            server_errors.append(exc)

    srv = threading.Thread(target=mock_orch, daemon=True)
    srv.start()
    wrk = threading.Thread(
        target=lambda: run_worker(
            ctrl_url,
            dev=False,
            modules={"FastLatencyDemo": mod},
            idle_timeout_s=5.0,
            prewarm=False,
        ),
        daemon=True,
    )
    wrk.start()
    srv.join(timeout=5.0)
    wrk.join(timeout=5.0)

    assert not server_errors, f"Server errors: {server_errors}"
    assert len(timings_ms) == 3
    assert min(timings_ms[1:]) < 30.0, f"Expected < 30 ms warm round-trip, got {timings_ms}"
    assert abort_elapsed_ms and abort_elapsed_ms[0] < 100.0, f"Slow abort: {abort_elapsed_ms}"
