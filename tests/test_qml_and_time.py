"""Unit tests for `jasp.qml`, upgraded `jasp.OptionsModel`, `jasp.time`, and footnote/slug helpers."""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import polars as pl
import pytest
from pydantic import AliasChoices, Field

import jasp


class PriorRow(jasp.OptionsModel):
    type: jasp.QmlStr = "normal"
    mu: jasp.QmlFormula = 0.0
    sigma: jasp.QmlFormula = 1.0
    truncation_lower: jasp.QmlFormulaInf = -math.inf
    truncation_upper: jasp.QmlFormulaInf = math.inf
    prior_weight: jasp.QmlFormula = 1.0


class ComplexTestOptions(jasp.OptionsModel):
    dependent: jasp.QmlVar = jasp.Var()
    variables: jasp.QmlVars = jasp.Vars()
    variables_types: list[str] = Field(default_factory=list)
    pairs: jasp.QmlPairs = []
    student: jasp.QmlBool = False
    welch: jasp.QmlBool = True
    n_samples: jasp.QmlInt = 5000
    seed: jasp.QmlOptInt = None
    threshold: jasp.QmlFloat = 1.5
    upper_bound: jasp.QmlOptFloat = None
    ci_level: jasp.QmlCI = 0.90
    opacity: jasp.QmlProportion = 0.5
    prior_scale: jasp.QmlFormula = 0.707
    opt_scale: jasp.QmlOptFormula = None
    mann_whitney: jasp.QmlBool = Field(default=False, validation_alias=AliasChoices("mannWhitneyU", "mann_whitney"))
    priors: list[PriorRow] = []
    extra_user_rows: list[dict[str, Any]] = []


def test_options_model_unwraps_all_qml_wire_quirks() -> None:
    raw = {
        "dependent": {"value": ["Score"], "types": ["scale"]},
        "variables": {"value": ["A", "", "B"], "types": ["scale", "ordinal"]},
        "pairs": {"value": [["X", "Y"], ["", ""], {"value": ["Z", "W"], "types": ["scale", "scale"]}], "types": []},
        "student": {"value": "true"},
        "welch": ["false"],
        "nSamples": ["2500.0"],
        "seed": "",
        "threshold": {"$jaspFloat": "Inf"},
        "upperBound": {"$jaspFloat": "-Inf"},
        "ciLevel": "95%",
        "opacity": 75,
        "priorScale": ["1/sqrt(2)"],
        "optScale": "",
        "mannWhitneyU": 1,
        "priors": [
            {
                "type": ["cauchy"],
                "mu": ["0"],
                "sigma": "1/sqrt(2)",
                "truncationLower": {"$jaspFloat": "-Inf"},
                "truncationUpper": "pi/2",
                "priorWeight": "",  # blank falls back to field default 1.0
            }
        ],
        # User dict with a "value" column must NOT be stripped as a QML envelope!
        "extraUserRows": [{"name": "Mean", "value": 1.25}],
    }

    opts = ComplexTestOptions.model_validate(raw)
    assert opts.dependent == "Score"
    assert opts.qml_type("dependent") == "scale"
    assert opts.variables == ["A", "B"]
    assert opts.qml_types_for("variables") == ["scale", "ordinal"]
    assert opts.qml_type_map("variables") == {"A": "scale", "B": "ordinal"}
    assert opts.qml_type_map("dependent") == {"Score": "scale"}
    assert opts.variables_types == ["scale", "ordinal"]
    assert opts.pairs == [("X", "Y"), ("Z", "W")]
    assert opts.student is True
    assert opts.welch is False
    assert opts.n_samples == 2500
    assert opts.seed is None
    assert math.isinf(opts.threshold) and opts.threshold > 0
    assert opts.upper_bound == -math.inf
    assert opts.ci_level == pytest.approx(0.95)
    assert opts.opacity == pytest.approx(0.75)
    assert opts.prior_scale == pytest.approx(1.0 / math.sqrt(2.0))
    assert opts.opt_scale is None
    assert opts.mann_whitney is True

    assert len(opts.priors) == 1
    p = opts.priors[0]
    assert p.type == "cauchy"
    assert p.mu == 0.0
    assert p.sigma == pytest.approx(1.0 / math.sqrt(2.0))
    assert p.truncation_lower == -math.inf
    assert p.truncation_upper == pytest.approx(math.pi / 2.0)
    assert p.prior_weight == 1.0

    assert opts.extra_user_rows == [{"name": "Mean", "value": 1.25}]
    # PrivateAttr must not leak into model_dump
    dumped = opts.model_dump()
    assert "_qml_types" not in dumped


def test_options_model_empty_and_bool_fallbacks_preserve_field_defaults() -> None:
    raw = {
        "nSamples": "",
        "threshold": None,
        "ciLevel": "",
        "opacity": True,  # bool must not silently become 1.0
        "welch": None,
        "priorScale": [],
        "dependent.types": "nominal",
        "dependent": "Grp",
    }
    opts = ComplexTestOptions.model_validate(raw)
    assert opts.n_samples == 5000
    assert opts.threshold == 1.5
    assert opts.ci_level == 0.90  # field default, NOT hardcoded 0.95!
    assert opts.opacity == 0.5
    assert opts.welch is True
    assert opts.prior_scale == 0.707
    assert opts.dependent == "Grp"
    assert opts.qml_type("dependent") == "nominal"


def test_options_model_rejects_malformed_formula_syntax() -> None:
    with pytest.raises(Exception, match="Invalid expression"):
        ComplexTestOptions.model_validate({"priorScale": "1 + * 2"})


def test_sem_multikey_option_key_node_preserved() -> None:
    sem_node = {
        "value": ["a", "b"],
        "types": ["scale", "scale"],
        "optionKey": "variable",
        "columns": ["a", "b"],
        "extra": {"$jaspFloat": "Inf"},
    }
    assert jasp.qml.is_qml_envelope(sem_node) is False
    unwrapped = jasp.qml.unwrap_qml_recursive(sem_node)
    assert isinstance(unwrapped, dict)
    assert unwrapped["columns"] == ["a", "b"]
    assert unwrapped["extra"] == math.inf


def test_time_helpers_and_series_coercion() -> None:
    # Native Date series
    s_date = pl.Series("d", [dt.date(2024, 1, 1), dt.date(2024, 1, 2), dt.date(2024, 1, 3)])
    info = jasp.interpret_time_column(s_date)
    assert info["status"] == "date"
    assert len(info["t"]) == 3
    assert jasp.epoch_to_display_utc(info["t"][0]) == "2024-01-01"
    assert jasp.epoch_to_iso_utc(info["t"][0]) == "2024-01-01T00:00:00Z"

    # Unambiguous DMY string parsing
    dmy = jasp.interpret_time_values(["15-01-2024", "16-01-2024", "01-02-2024"])
    assert dmy["status"] == "date"
    assert dmy["date_conventions"] == ["dmy"]

    # Ambiguous DMY/MDY rejected
    amb = jasp.interpret_time_values(["01-02-2024", "02-03-2024"])
    assert amb["status"] == "ambiguous"

    # Calendar stepping (months & years, leap-year clamp, include_start)
    start = jasp.parse_single_timestamp("2024-01-31")
    steps_m = jasp.make_period_steps(start, 2, "months")
    assert jasp.format_timestamps_display(steps_m) == ["2024-02-29", "2024-03-31"]
    steps_inc = jasp.make_period_steps(start, 2, "months", include_start=True)
    assert jasp.format_timestamps_display(steps_inc) == ["2024-01-31", "2024-02-29", "2024-03-31"]


def test_nested_options_model_preserves_own_qml_types_and_literal_list_scalar() -> None:
    from typing import Literal

    class FactorRow(jasp.OptionsModel):
        value: jasp.QmlStr = ""
        indicators: jasp.QmlVars = jasp.Vars()
        mode: Literal["additive", "multiplicative"] = "additive"

    class ParentOpts(jasp.OptionsModel):
        factors: list[FactorRow] = []

    opts = ParentOpts.model_validate(
        {
            "factors": [
                {
                    "value": "Factor 1",
                    "indicators": {"value": ["i1", "i2"], "types": ["ordinal", "scale"]},
                    "mode": ["multiplicative"],
                },
                {"value": "EmptyTab"},  # 1-key dict with 'value' must NOT collapse to bare string!
            ]
        }
    )
    assert len(opts.factors) == 2
    assert opts.factors[0].value == "Factor 1"
    assert opts.factors[0].indicators == ["i1", "i2"]
    assert opts.factors[0].qml_types_for("indicators") == ["ordinal", "scale"]
    assert opts.factors[0].qml_type_map("indicators") == {"i1": "ordinal", "i2": "scale"}
    assert opts.factors[0].mode == "multiplicative"
    assert opts.factors[1].value == "EmptyTab"

    # Duration scaling via ColumnMeta
    s_dur = pl.Series("dur", [dt.timedelta(minutes=2), dt.timedelta(minutes=5)])
    meta = jasp.ColumnMeta(name="dur", display_name="Dur", measure="scale", data_type="duration", duration_unit="min")
    floats = jasp.series_to_numeric_float(s_dur, meta)
    assert floats.to_list() == pytest.approx([2.0, 5.0])
    assert jasp.column_meta_to_dict(meta)["duration_unit"] == "min"


def test_make_footnotes_and_report_table_strings_and_slugs() -> None:
    fns = jasp.make_footnotes(["Note 1", None, "", jasp.Footnote(id="custom", text="Note 2")], prefix="tbl")
    assert [f.id for f in fns] == ["tbl_1", "custom"]
    assert [f.text for f in fns] == ["Note 1", "Note 2"]

    rep = jasp.Report()
    tbl = rep.table(
        "t1",
        "Test",
        columns=[jasp.Column(key="x", label="X", type="number")],
        rows=[{"x": 1.0}],
        footnotes=["Plain string note"],
    )
    assert len(tbl.footnotes) == 1
    assert tbl.footnotes[0].text == "Plain string note"

    tok = f"jasp_enc_hex_{'Score (€)'.encode().hex()}_end"
    sid = jasp.safe_slug_id("plot", tok, 0)
    assert "jasp_enc_hex_" not in sid
    assert sid.startswith("plot_0_Score")
    assert jasp.format_term_display([tok, "Group"]) == "Score (€) * Group"


def test_level_and_series_coercion_helpers() -> None:
    import numpy as np

    assert jasp.format_level_value(None) == ""
    assert jasp.format_level_value(True) == "TRUE"
    assert jasp.format_level_value(False) == "FALSE"
    assert jasp.format_level_value(3) == "3"
    assert jasp.format_level_value(3.0) == "3"
    assert jasp.format_level_value(3.25) == "3.25"
    assert jasp.format_level_value(np.int64(7)) == "7"
    assert jasp.format_level_value(np.float64(2.0)) == "2"
    assert jasp.format_level_value("A") == "A"

    s_str = pl.Series("x", [" 1.5 ", "2", "bad", None])
    out_num = jasp.series_to_numeric(s_str)
    assert out_num.dtype == pl.Float64
    assert out_num.to_list() == [1.5, 2.0, None, None]

    s_enum = pl.Series("e", ["10", "20", None], dtype=pl.Enum(["20", "10"]))
    assert jasp.series_to_numeric(s_enum).to_list() == [10.0, 20.0, None]

    s_bool = pl.Series("b", [True, False, None])
    assert jasp.series_to_numeric(s_bool).to_list() == [1.0, 0.0, None]

    s_flt = pl.Series("g", [1.0, 2.5, float("nan"), None])
    assert jasp.series_to_factor_labels(s_flt) == ["1", "2.5", None, None]
    assert jasp.series_to_factor_labels(s_bool) == ["TRUE", "FALSE", None]
    assert jasp.series_to_factor_labels(pl.Series("i", [0, 1, None])) == ["0", "1", None]
