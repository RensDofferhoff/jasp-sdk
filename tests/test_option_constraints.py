"""Unit and integration tests for declarative backend-owned column constraints and structured option_errors."""

from __future__ import annotations

import json
import threading
from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl
import pynng
import pytest
from pydantic import BaseModel, ConfigDict, Field, model_validator

import jasp
from jasp.testing import assert_no_leaked_tokens, make_encoded_dataset
from jasp.worker import (
    _execute_work_item_full,
    execute_work_item,
    execute_work_item_payload,
    pack_frame,
    run_worker,
    unpack_frame,
)


def _d11_token(display: str) -> str:
    return "jasp_enc_hex_" + display.encode("utf-8").hex() + "_end"


# ── API unit tests: ColumnConstraints, Var, Vars, OptionError, OptionValidationError ──


def test_var_vars_field_metadata_aliases_and_extra_preservation() -> None:
    user_extra = {"ui_hint": "factor_dropzone"}

    class DemoOpts(jasp.OptionsModel):
        fixed_factors: list[str] = jasp.Vars(
            min_levels=2,
            json_schema_extra=user_extra,
        )
        default_vars: list[str] = jasp.Vars(default=["a", "b"], max_levels=5)
        weights: str = jasp.Var(alias="wlsWeights", positive=True)
        plain_var: str = jasp.Var()

    # Caller dict was not mutated
    assert user_extra == {"ui_hint": "factor_dropzone"}

    # Auto-camelCase alias from OptionsModel and explicit alias override
    ff_info = DemoOpts.model_fields["fixed_factors"]
    assert ff_info.alias == "fixedFactors"
    assert isinstance(ff_info.json_schema_extra, dict)
    assert ff_info.json_schema_extra["ui_hint"] == "factor_dropzone"
    assert ff_info.json_schema_extra["jasp_col_constraints"] == jasp.ColumnConstraints(min_levels=2)

    w_info = DemoOpts.model_fields["weights"]
    assert w_info.alias == "wlsWeights"
    assert w_info.json_schema_extra["jasp_col_constraints"] == jasp.ColumnConstraints(positive=True)

    # Fresh list instance per model instantiation (no shared mutable default)
    m1 = DemoOpts()
    m2 = DemoOpts()
    assert m1.fixed_factors == []
    assert m1.default_vars == ["a", "b"]
    m1.default_vars.append("c")
    assert m2.default_vars == ["a", "b"]

    # JSON schema generation succeeds with ColumnConstraints in json_schema_extra
    schema = DemoOpts.model_json_schema()
    assert "fixedFactors" in schema["properties"]
    assert "wlsWeights" in schema["properties"]


def test_option_error_and_option_validation_error_contracts() -> None:
    e_min = jasp.OptionError(option="group", message="Need 2 levels.")
    assert e_min.to_wire_dict() == {"option": "group", "message": "Need 2 levels."}

    e_full = jasp.OptionError(
        option="fixedFactors",
        message="Minimum number of levels is 2.",
        variable="Group",
        code="min_levels",
    )
    assert e_full.to_wire_dict() == {
        "option": "fixedFactors",
        "message": "Minimum number of levels is 2.",
        "variable": "Group",
        "code": "min_levels",
    }

    # Sequence constructor
    err_multi = jasp.OptionValidationError([e_min, e_full])
    assert isinstance(err_multi, ValueError)
    assert err_multi.errors == [e_min, e_full]
    assert str(err_multi) == "Need 2 levels.\nMinimum number of levels is 2."

    # Single-message constructor with kwargs
    err_single = jasp.OptionValidationError(
        "Not enough observations.",
        option="dependent",
        variable="Score",
        code="min_non_missing",
    )
    assert isinstance(err_single, ValueError)
    assert str(err_single) == "Not enough observations."
    assert err_single.errors == [
        jasp.OptionError(
            option="dependent",
            message="Not enough observations.",
            variable="Score",
            code="min_non_missing",
        )
    ]

    # Single-message constructor without option
    err_bare = jasp.OptionValidationError("General validation problem.")
    assert str(err_bare) == "General validation problem."
    assert len(err_bare.errors) == 1
    assert err_bare.errors[0].option == ""
    assert err_bare.errors[0].message == "General validation problem."


# ── Declarative column constraints in run_analysis() ──────────────────────────


def test_all_column_constraints_pass_and_fail(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {
            "one_lvl": ["A", "A", "A", None],
            "two_lvl": ["A", "B", "A", None],
            "three_lvl": ["A", "B", "C", "A"],
            "const_num": [5.0, 5.0, float("nan"), float("inf")],
            "two_num": [1.0, 2.0, float("nan"), None],
            "four_num": [1.0, 2.0, 3.0, 4.0],
            "str_num_2": [" 1 ", "2.0", "1.0", "not_a_num"],
            "str_non_num": ["foo", "bar", "baz", None],
            "dec_col": pl.Series([Decimal("1.50"), Decimal("1.5"), Decimal("2.5"), None]),
            "sparse_float": [1.0, float("nan"), float("inf"), None],
            "with_neg": [-0.5, 1.0, 2.0, None],
            "with_zero": [0.0, 1.0, 2.0, None],
            "all_pos": [0.1, 1.5, 2.0, float("nan")],
        }
    )
    ds = jasp.Dataset.from_polars(df, tmp_path / "constraints.json")

    class AllConstraintsOpts(jasp.OptionsModel):
        group_exact_two: str = jasp.Var(min_levels=2, max_levels=2)
        numeric_range: list[str] = jasp.Vars(min_numeric_levels=2, max_numeric_levels=3)
        obs_col: str = jasp.Var(min_non_missing=2)
        non_neg_col: str = jasp.Var(non_negative=True)
        pos_col: str = jasp.Var(alias="wlsWeights", positive=True)

    called = {"count": 0}

    @jasp.analysis("ConstraintsDemo")
    def demo(data: jasp.Dataset, opts: AllConstraintsOpts) -> jasp.Report:
        called["count"] += 1
        rep = jasp.Report()
        rep.text("ok", "passed")
        return rep

    # 1. All valid assignments pass
    out = jasp.run_analysis(
        demo,
        ds,
        {
            "groupExactTwo": "two_lvl",
            "numericRange": ["two_num", "str_num_2", "dec_col"],
            "obsCol": "two_num",
            "nonNegCol": "with_zero",
            "wlsWeights": "all_pos",
        },
    )
    assert out.document.status == "complete"
    assert called["count"] == 1

    # 2. min_levels (singular "1 level"), max_numeric_levels, min_non_missing, non_negative, positive
    with pytest.raises(jasp.OptionValidationError) as exc_info:
        jasp.run_analysis(
            demo,
            ds,
            {
                "groupExactTwo": "one_lvl",
                "numericRange": ["const_num", "four_num", "str_non_num"],
                "obsCol": "sparse_float",
                "nonNegCol": "with_neg",
                "wlsWeights": "with_zero",
            },
        )
    # Analysis function must NOT have run!
    assert called["count"] == 1

    errs = exc_info.value.errors
    by_key = {(e.option, e.variable, e.code): e for e in errs}
    assert ("groupExactTwo", "one_lvl", "min_levels") in by_key
    assert (
        by_key[("groupExactTwo", "one_lvl", "min_levels")].message
        == "Minimum number of levels is 2. Variable one_lvl has only 1 level."
    )
    assert ("numericRange", "const_num", "min_numeric_levels") in by_key
    assert (
        by_key[("numericRange", "const_num", "min_numeric_levels")].message
        == "Minimum number of numeric values is 2. Variable const_num has only 1 different numeric values."
    )
    assert ("numericRange", "four_num", "max_numeric_levels") in by_key
    assert (
        by_key[("numericRange", "four_num", "max_numeric_levels")].message
        == "Maximum number of numeric values is 3. Variable four_num has 4 different numeric values."
    )
    assert ("numericRange", "str_non_num", "min_numeric_levels") in by_key
    assert (
        by_key[("numericRange", "str_non_num", "min_numeric_levels")].message
        == "Minimum number of numeric values is 2. Variable str_non_num has only 0 different numeric values."
    )
    assert ("obsCol", "sparse_float", "min_non_missing") in by_key
    assert ("nonNegCol", "with_neg", "non_negative") in by_key
    assert ("wlsWeights", "with_zero", "positive") in by_key
    assert len(errs) == 7

    # 3. max_levels error message
    with pytest.raises(jasp.OptionValidationError) as exc_max:
        jasp.run_analysis(demo, ds, {"groupExactTwo": "three_lvl"})
    assert len(exc_max.value.errors) == 1
    e_max = exc_max.value.errors[0]
    assert e_max.option == "groupExactTwo"
    assert e_max.variable == "three_lvl"
    assert e_max.code == "max_levels"
    assert e_max.message == "Maximum number of levels is 2. Variable three_lvl has 3 levels."


def test_enum_unused_filtered_levels_use_observed_only(tmp_path: Path) -> None:
    """Categorical pl.Enum with 5 declared levels where only 2 appear in filtered rows passes max_levels=2."""
    # Only 2 of the 5 enum levels appear in the filtered rows!
    df_two_obs = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "facFive": pl.Series(
                ["L2", "L4", "L2", None],
                dtype=pl.Enum(["L1", "L2", "L3", "L4", "L5"]),
            ),
        }
    )
    ds_two = jasp.Dataset.from_polars(
        df_two_obs,
        tmp_path / "filtered_two.json",
        levels={"facFive": ["L1", "L2", "L3", "L4", "L5"]},
    )

    class TwoLevelOpts(jasp.OptionsModel):
        group: str = jasp.Var(min_levels=2, max_levels=2)

    @jasp.analysis("TwoLevelCheck")
    def two_level_check(data: jasp.Dataset, opts: TwoLevelOpts) -> jasp.Report:
        rep = jasp.Report()
        rep.text("ok", opts.group)
        return rep

    # Confirm the column indeed loads as pl.Enum with all 5 categories
    loaded = ds_two.select(["facFive"]).to_polars()["facFive"]
    assert isinstance(loaded.dtype, pl.Enum)
    assert loaded.dtype.categories.to_list() == ["L1", "L2", "L3", "L4", "L5"]

    # Passes because observed_only=True sees 2 levels ("L2", "L4")!
    out = jasp.run_analysis(two_level_check, ds_two, {"group": "facFive"})
    assert out.document.status == "complete"

    # Now filter down so only 1 of the 5 levels is observed -> must fail min_levels=2!
    df_one_obs = pl.DataFrame(
        {
            "y": [1.0, 2.0],
            "facFive": pl.Series(["L3", None], dtype=pl.Enum(["L1", "L2", "L3", "L4", "L5"])),
        }
    )
    ds_one = jasp.Dataset.from_polars(
        df_one_obs,
        tmp_path / "filtered_one.json",
        levels={"facFive": ["L1", "L2", "L3", "L4", "L5"]},
    )
    with pytest.raises(jasp.OptionValidationError) as exc_info:
        jasp.run_analysis(two_level_check, ds_one, {"group": "facFive"})
    assert len(exc_info.value.errors) == 1
    assert exc_info.value.errors[0].code == "min_levels"
    assert (
        exc_info.value.errors[0].message
        == "Minimum number of levels is 2. Variable facFive has only 1 level."
    )


def test_empty_slots_and_missing_columns_pass_with_zero_arrow_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df = pl.DataFrame({"x": [1.0, 2.0], "g": ["A", "A"]})
    ds = jasp.Dataset.from_polars(df, tmp_path / "empty_slot.json")

    class Opts(jasp.OptionsModel):
        group: str = jasp.Var(min_levels=2, max_levels=2)
        fixed_factors: list[str] = jasp.Vars(min_levels=2)
        unconstrained: str = jasp.Var()

    @jasp.analysis("EmptySlotAnalysis")
    def empty_slot(data: jasp.Dataset, opts: Opts) -> jasp.Report:
        rep = jasp.Report()
        rep.callout("empty", "Please assign variables.", level="info")
        return rep

    scans: list[str] = []
    real_scan_ipc = pl.scan_ipc

    def _track_scan(source: Any, *args: Any, **kwargs: Any) -> Any:
        scans.append(str(source))
        return real_scan_ipc(source, *args, **kwargs)

    monkeypatch.setattr(pl, "scan_ipc", _track_scan)

    # Empty slots ("", []) and unconstrained / non-existent columns never fail and read ZERO blobs!
    out = jasp.run_analysis(
        empty_slot,
        ds,
        {"group": "", "fixedFactors": [], "unconstrained": "x"},
    )
    assert out.document.status == "complete"
    assert scans == []

    out2 = jasp.run_analysis(
        empty_slot,
        ds,
        {"group": "deleted_col", "fixedFactors": ["", "missing_col"]},
    )
    assert out2.document.status == "complete"
    assert scans == []


def test_multi_dataset_slot_constraints(tmp_path: Path) -> None:
    left_ds = jasp.Dataset.from_polars(
        pl.DataFrame({"grp": ["OnlyOne", "OnlyOne"]}),
        tmp_path / "left.json",
        dataset_id="ds-left",
    )
    right_ds = jasp.Dataset.from_polars(
        pl.DataFrame({"wt": [-1.0, 2.0]}),
        tmp_path / "right.json",
        dataset_id="ds-right",
    )

    class MultiOpts(jasp.OptionsModel):
        left_group: str = jasp.Var(min_levels=2, dataset_slot="left")
        right_weight: str = jasp.Var(positive=True, dataset_slot="right")

    @jasp.analysis("MultiSlotCheck")
    def multi_check(datasets: dict[str, jasp.Dataset], opts: MultiOpts) -> jasp.Report:
        return jasp.Report()

    with pytest.raises(jasp.OptionValidationError) as exc_info:
        jasp.run_analysis(
            multi_check,
            {"left": left_ds, "right": right_ds},
            {"leftGroup": "grp", "rightWeight": "wt"},
        )
    errs = exc_info.value.errors
    assert len(errs) == 2
    assert {(e.option, e.variable, e.code) for e in errs} == {
        ("leftGroup", "grp", "min_levels"),
        ("rightWeight", "wt", "positive"),
    }


def test_d11_tokens_decoded_in_declarative_and_manual_errors(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {
            "Score (points)": [10.0, float("nan"), None],
            "Group / Arm": ["OnlyA", "OnlyA", "OnlyA"],
        }
    )
    ds, d2t = make_encoded_dataset(df, tmp_path / "d11_v3", dataset_id="ds-d11")
    tok_score = d2t["Score (points)"]
    tok_group = d2t["Group / Arm"]
    assert tok_group.startswith("jasp_enc_hex_") and tok_group.endswith("_end")

    # 1. Declarative constraint error never leaks D11 tokens
    class DeclOpts(jasp.OptionsModel):
        fixed_factors: list[str] = jasp.Vars(min_levels=2)

    @jasp.analysis("DeclD11")
    def decl_d11(data: jasp.Dataset, opts: DeclOpts) -> jasp.Report:
        return jasp.Report()

    with pytest.raises(jasp.OptionValidationError) as exc_decl:
        jasp.run_analysis(decl_d11, ds, {"fixedFactors": [tok_group]})

    err = exc_decl.value.errors[0]
    assert err.option == "fixedFactors"
    assert err.variable == "Group / Arm"
    assert err.code == "min_levels"
    assert err.message == "Minimum number of levels is 2. Variable Group / Arm has only 1 level."
    assert "jasp_enc_hex_" not in err.message
    assert "jasp_enc_hex_" not in (err.variable or "")

    # 2. Manual OptionValidationError inside analysis body (e.g. post-listwise NA check) with raw D11 token
    class ManualOpts(jasp.OptionsModel):
        dependent_var: str = jasp.Var()
        grouping_var: str = jasp.Var()

    @jasp.analysis("ManualListwise")
    def manual_listwise(data: jasp.Dataset, opts: ManualOpts) -> jasp.Report:
        sub = data.select([opts.dependent_var, opts.grouping_var]).to_polars()
        valid = sub.drop_nulls().filter(pl.col(opts.dependent_var).is_finite())
        if valid.height < 2:
            raise jasp.OptionValidationError(
                f"After listwise deletion, {opts.dependent_var} has only {valid.height} valid observation.",
                option="dependentVar",
                variable=opts.dependent_var,
                code="listwise_min_obs",
            )
        return jasp.Report()

    mod = jasp.JaspModule(name="demoD11", version="0.1.0", analyses={"ManualListwise": manual_listwise})
    work = {
        "work_id": "w-d11",
        "revision": 1,
        "output_dir": str(tmp_path / "out_manual"),
        "view_refs": [{"dataset_id": "ds-d11", "view_id": "v1", "path": str(ds.path)}],
        "payload": {
            "module": "demoD11",
            "analysis": "ManualListwise",
            "options": {"dependentVar": tok_score, "groupingVar": tok_group},
        },
    }
    status, wire_payload, mod_ver = execute_work_item_payload(
        work, {"demoD11": mod}, cancel_event=threading.Event()
    )
    assert status == "validationError"
    assert mod_ver == "0.1.0"
    assert_no_leaked_tokens(wire_payload["results"], check_ids=True)
    assert wire_payload["option_errors"] == [
        {
            "option": "dependentVar",
            "message": "After listwise deletion, Score (points) has only 1 valid observation.",
            "variable": "Score (points)",
            "code": "listwise_min_obs",
        }
    ]
    assert "Score (points)" in wire_payload["results"]["errorMessage"]
    assert "jasp_enc_hex_" not in json.dumps(wire_payload)


# ── Worker wire payload & live NNG emission tests ─────────────────────────────


def test_worker_wire_payload_and_pydantic_validation_option_errors(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {
            "Score": [1.0, 2.0, 3.0],
            "FacOne": ["A", "A", "A"],
            "BadWeight": [0.0, 1.0, 2.0],
        }
    )
    ds, d2t = make_encoded_dataset(df, tmp_path / "worker_v3", dataset_id="ds-w")
    tok_fac = d2t["FacOne"]
    tok_wt = d2t["BadWeight"]

    class AnovaDemoOpts(jasp.OptionsModel):
        fixed_factors: list[str] = jasp.Vars(min_levels=2)
        weights: str = jasp.Var(alias="wlsWeights", positive=True)
        ci_level: float = Field(default=0.95, gt=0.0, lt=1.0)

        @model_validator(mode="before")
        @classmethod
        def _unwrap_qml(cls, data: Any) -> Any:
            if not isinstance(data, dict):
                return data
            return {
                k: (v["value"] if isinstance(v, dict) and "value" in v and "types" in v else v)
                for k, v in data.items()
            }

    @jasp.analysis("AnovaDemo")
    def anova_demo(data: jasp.Dataset, opts: AnovaDemoOpts) -> jasp.Report:
        return jasp.Report()

    mod = jasp.JaspModule(name="demoAnova", version="0.2.0", analyses={"AnovaDemo": anova_demo})
    modules = {"demoAnova": mod}

    # 1. Declarative ColumnConstraints violation -> camelCase QML aliases + valid results error doc
    work_col_err = {
        "work_id": "w-col",
        "revision": 1,
        "output_dir": str(tmp_path / "out_col"),
        "view_refs": [{"dataset_id": "ds-w", "view_id": "v1", "path": str(ds.path)}],
        "payload": {
            "module": "demoAnova",
            "analysis": "AnovaDemo",
            "options": {
                "fixedFactors": {"value": [tok_fac], "types": ["nominal"]},
                "wlsWeights": {"value": tok_wt, "types": "scale"},
            },
        },
    }

    # Back-compat 3-tuple execute_work_item still returns valid warning error document
    st3, res3, ver3 = execute_work_item(work_col_err, modules, cancel_event=threading.Event())
    assert st3 == "validationError"
    assert ver3 == "0.2.0"
    assert res3["error"] is True
    assert "FacOne" in res3["errorMessage"]
    assert_no_leaked_tokens(res3, check_ids=True)

    # Wire payload contains both `results` and `option_errors` with camelCase aliases
    st_p, payload_p, ver_p = execute_work_item_payload(
        work_col_err, modules, cancel_event=threading.Event()
    )
    assert st_p == "validationError"
    assert ver_p == "0.2.0"
    assert payload_p["results"]["error"] is True
    assert payload_p["results"]["nodes"][0]["level"] == "warning"
    assert_no_leaked_tokens(payload_p["results"], check_ids=True)

    opt_errs = payload_p["option_errors"]
    assert len(opt_errs) == 2
    assert opt_errs[0] == {
        "option": "fixedFactors",
        "message": "Minimum number of levels is 2. Variable FacOne has only 1 level.",
        "variable": "FacOne",
        "code": "min_levels",
    }
    assert opt_errs[1]["option"] == "wlsWeights"
    assert opt_errs[1]["variable"] == "BadWeight"
    assert opt_errs[1]["code"] == "positive"
    assert "jasp_enc_hex_" not in json.dumps(payload_p)

    # 2. Pydantic ValidationError with snake_case input maps `loc[0]` -> camelCase field alias!
    work_pyd_err = {
        "work_id": "w-pyd",
        "revision": 1,
        "output_dir": str(tmp_path / "out_pyd"),
        "view_refs": [{"dataset_id": "ds-w", "view_id": "v1", "path": str(ds.path)}],
        "payload": {
            "module": "demoAnova",
            "analysis": "AnovaDemo",
            "options": {"ci_level": 1.5},
        },
    }
    st_v, payload_v, _ = execute_work_item_payload(
        work_pyd_err, modules, cancel_event=threading.Event()
    )
    assert st_v == "validationError"
    assert payload_v["results"]["error"] is True
    assert payload_v["option_errors"] == [
        {
            "option": "ciLevel",
            "message": "Input should be less than 1",
            "code": "less_than",
        }
    ]

    # 3. Pydantic ValidationError on explicit-alias field using python name maps to explicit alias
    work_pyd_alias = {
        "work_id": "w-pyd-alias",
        "revision": 1,
        "output_dir": str(tmp_path / "out_pyd_alias"),
        "view_refs": [{"dataset_id": "ds-w", "view_id": "v1", "path": str(ds.path)}],
        "payload": {
            "module": "demoAnova",
            "analysis": "AnovaDemo",
            "options": {"weights": 12345},
        },
    }
    st_a, payload_a, _ = execute_work_item_payload(
        work_pyd_alias, modules, cancel_event=threading.Event()
    )
    assert st_a == "validationError"
    assert payload_a["option_errors"][0]["option"] == "wlsWeights"

    # 4. Internal _execute_work_item_full emits None option_errors for complete runs
    work_ok = {
        "work_id": "w-ok",
        "revision": 1,
        "output_dir": str(tmp_path / "out_ok"),
        "view_refs": [{"dataset_id": "ds-w", "view_id": "v1", "path": str(ds.path)}],
        "payload": {
            "module": "demoAnova",
            "analysis": "AnovaDemo",
            "options": {},
        },
    }
    st_ok, _res_ok, _ver_ok, _stats, _dout, opt_errs_ok = _execute_work_item_full(
        work_ok, modules, cancel_event=threading.Event()
    )
    assert st_ok == "complete"
    assert opt_errs_ok is None


def test_live_nng_worker_emits_option_errors_on_wire(tmp_path: Path) -> None:
    """End-to-end NNG round-trip verifying wire `result.payload.option_errors` and `results`."""
    ctrl_url = f"ipc://{tmp_path / 'ctrl.sock'}"
    chan_url = f"ipc://{tmp_path / 'chan.sock'}"
    out_dir = tmp_path / "session" / "a1" / "results_0"

    df = pl.DataFrame({"Score": [1.0, 2.0, 3.0], "Single Group": ["Only", "Only", "Only"]})
    ds, d2t = make_encoded_dataset(df, tmp_path / "nng_v3", dataset_id="ds-nng")
    tok_grp = d2t["Single Group"]

    class WireOpts(jasp.OptionsModel):
        fixed_factors: list[str] = jasp.Vars(min_levels=2)

    @jasp.analysis("WireCheck")
    def wire_check(data: jasp.Dataset, opts: WireOpts) -> jasp.Report:
        return jasp.Report()

    mod = jasp.JaspModule(name="demoWire", version="0.1.0", analyses={"WireCheck": wire_check})

    received_frames: list[dict[str, Any]] = []
    server_errors: list[Exception] = []

    def mock_orchestrator() -> None:
        try:
            with pynng.Rep0(listen=ctrl_url, recv_timeout=5000, send_timeout=5000) as rep, \
                 pynng.Pair1(listen=chan_url, recv_timeout=5000, send_timeout=5000) as pair:
                reg, _ = unpack_frame(rep.recv())
                assert reg["type"] == "register"
                rep.send(
                    pack_frame(
                        {
                            "v": 1,
                            "type": "register_ack",
                            "ok": True,
                            "runner_id": "r-opt-err-1",
                            "channel_url": chan_url,
                        }
                    )
                )

                act, _ = unpack_frame(pair.recv())
                assert act["type"] == "activity"

                pair.send(
                    pack_frame(
                        {
                            "v": 1,
                            "id": "w-req-1",
                            "type": "work",
                            "session_id": "s-1",
                            "work_id": "a1",
                            "revision": 0,
                            "output_dir": str(out_dir),
                            "view_refs": [
                                {"dataset_id": "ds-nng", "view_id": "v1", "path": str(ds.path)}
                            ],
                            "kind": "analysis_ng",
                            "payload": {
                                "module": "demoWire",
                                "module_version": "0.1.0",
                                "analysis": "WireCheck",
                                "options": {"fixedFactors": [tok_grp]},
                            },
                        }
                    )
                )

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
        target=lambda: run_worker(
            ctrl_url,
            dev=True,
            modules={"demoWire": mod},
            idle_timeout_s=5.0,
            no_ui=True,
        ),
        daemon=True,
    )
    worker_thread.start()
    srv.join(timeout=10.0)
    worker_thread.join(timeout=5.0)

    assert not server_errors, f"Server errors: {server_errors}"
    terminals = [m for m in received_frames if m.get("type") == "result"]
    assert len(terminals) == 1
    term = terminals[0]
    assert term["status"] == "validationError"
    assert term["payload"]["option_errors"] == [
        {
            "option": "fixedFactors",
            "message": "Minimum number of levels is 2. Variable Single Group has only 1 level.",
            "variable": "Single Group",
            "code": "min_levels",
        }
    ]
    assert term["payload"]["results"]["error"] is True
    assert "Single Group" in term["payload"]["results"]["errorMessage"]
    assert "jasp_enc_hex_" not in json.dumps(term["payload"])
    assert (out_dir / "results.json").is_file()


def test_option_validation_error_inside_pydantic_model_validator(tmp_path: Path) -> None:
    df = pl.DataFrame({"x": [1.0, 2.0]})
    ds = jasp.Dataset.from_polars(df, tmp_path / "mv.json")

    class CrossOpts(jasp.OptionsModel):
        lower_bound: float = 0.0
        upper_bound: float = 1.0

        @model_validator(mode="after")
        def _check_bounds(self) -> "CrossOpts":
            if self.lower_bound >= self.upper_bound:
                raise jasp.OptionValidationError(
                    "Lower bound must be less than upper bound.",
                    option="lowerBound",
                    code="invalid_range",
                )
            return self

    @jasp.analysis("BoundsCheck")
    def bounds_check(data: jasp.Dataset, opts: CrossOpts) -> jasp.Report:
        return jasp.Report()

    mod = jasp.JaspModule(name="demoBounds", version="0.1.0", analyses={"BoundsCheck": bounds_check})
    work = {
        "work_id": "w-bounds",
        "revision": 0,
        "output_dir": str(tmp_path / "out_bounds"),
        "dataset_paths": {"ds-1": str(ds.path)},
        "payload": {
            "module": "demoBounds",
            "analysis": "BoundsCheck",
            "options": {"lowerBound": 5.0, "upperBound": 2.0},
        },
    }
    status, payload, _ = execute_work_item_payload(
        work, {"demoBounds": mod}, cancel_event=threading.Event()
    )
    assert status == "validationError"
    assert payload["option_errors"] == [
        {
            "option": "lowerBound",
            "message": "Lower bound must be less than upper bound.",
            "code": "invalid_range",
        }
    ]


def test_plain_basemodel_with_explicit_alias_and_snake_fallback(tmp_path: Path) -> None:
    df = pl.DataFrame({"a": [1.0, 1.0], "b": [-3.0, 2.0]})
    ds = jasp.Dataset.from_polars(df, tmp_path / "plain.json")

    class PlainOpts(BaseModel):
        model_config = ConfigDict(populate_by_name=True, extra="ignore")

        factor_col: str = jasp.Var(min_levels=2)
        wt_col: str = jasp.Var(alias="wlsWeights", non_negative=True)

    @jasp.analysis("PlainCheck")
    def plain_check(data: jasp.Dataset, opts: PlainOpts) -> jasp.Report:
        return jasp.Report()

    with pytest.raises(jasp.OptionValidationError) as exc_info:
        jasp.run_analysis(plain_check, ds, {"factor_col": "a", "wlsWeights": "b"})

    assert [(e.option, e.variable, e.code) for e in exc_info.value.errors] == [
        ("factor_col", "a", "min_levels"),
        ("wlsWeights", "b", "non_negative"),
    ]
