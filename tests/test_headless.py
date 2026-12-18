"""Unit tests for `jasp.headless` live-attach headless E2E helpers."""

from __future__ import annotations

from jasp.headless import (
    _coerce_option_values,
    _collect_nodes_summary,
    build_everything_on_options,
)


def test_coerce_option_values_respects_dict_vs_list_shape() -> None:
    option_meta = {
        "dependent": {
            "kind": "variables",
            "single": True,
            "allowedTypes": ["scale"],
            "variables": {"contNormal": "scale"},
            "shape": {"types": "list<string>", "value": "string"},
        },
        "fixedFactors": {
            "kind": "variables",
            "single": False,
            "allowedTypes": ["nominal", "ordinal"],
            "variables": {"facGender": "nominal", "facFive": "ordinal"},
            "shape": {"types": "list<string>", "value": "list<string>"},
        },
        "repeatedMeasuresCells": {
            "kind": "variables",
            "single": False,
            "allowedTypes": ["scale"],
            "variables": {"beerpos": "scale", "beerneg": "scale"},
            "shape": ["string"],
        },
    }
    coerced = _coerce_option_values(
        {
            "dependent": "contNormal",
            "fixedFactors": ["facGender", "facFive"],
            "repeatedMeasuresCells": ["beerpos", "beerneg"],
            "extraFlag": True,
        },
        option_meta,
    )
    assert coerced["dependent"] == {"types": ["scale"], "value": "contNormal"}
    assert coerced["fixedFactors"] == {
        "types": ["nominal", "ordinal"],
        "value": ["facGender", "facFive"],
    }
    # List-shaped control must NOT be wrapped into a dict.
    assert coerced["repeatedMeasuresCells"] == ["beerpos", "beerneg"]
    assert coerced["extraFlag"] is True


def test_build_everything_on_options_flips_checkboxes_and_caps_iterations() -> None:
    option_meta = {
        "dependent": {
            "kind": "variables",
            "single": True,
            "allowedTypes": ["scale"],
            "variables": {"x": "scale"},
            "shape": {"types": "list<string>", "value": "string"},
        },
        "descriptives": {"kind": "checkbox", "enabled": True},
        "disabledCb": {"kind": "checkbox", "enabled": False},
        "skippedCb": {"kind": "checkbox", "enabled": True},
        "coefficientBootstrapSamples": {"kind": "integer", "min": 100, "max": 10000},
        "bootstrapSamples": {"kind": "integer", "min": 10, "max": 5000},
    }
    opts, count = build_everything_on_options(
        {"dependent": "x"},
        option_meta,
        skip=["skippedCb"],
        overrides={"extraOverride": 42},
    )
    assert count == 1
    assert opts["dependent"] == {"types": ["scale"], "value": "x"}
    assert opts["descriptives"] is True
    assert "disabledCb" not in opts
    assert "skippedCb" not in opts
    assert opts["coefficientBootstrapSamples"] == 100
    assert opts["bootstrapSamples"] == 50
    assert opts["extraOverride"] == 42


def test_collect_nodes_summary_walks_nested_sections() -> None:
    results = {
        "nodes": [
            {
                "type": "section",
                "id": "sec1",
                "children": [
                    {"type": "table", "id": "t1", "rows": [{"a": 1}, {"a": 2}]},
                    {"type": "plot", "id": "p1", "spec": {"$schema": "https://vega.github.io/schema/vega-lite/v6.json"}},
                    {"type": "callout", "id": "hint", "level": "info", "text": "Select variables"},
                    {"type": "callout", "id": "err1", "level": "error", "text": "Boom"},
                ],
            }
        ]
    }
    tables, plots, errors, other = _collect_nodes_summary(results)
    assert tables == [("t1", 2)]
    assert len(plots) == 1 and plots[0]["id"] == "p1"
    assert len(errors) == 1 and errors[0]["id"] == "err1"
    assert other == 0


def test_coerce_option_values_injects_components_list_value_key() -> None:
    option_meta = {
        "randomEffects": {
            "kind": "array",
            "shape": [{"value": "string", "randomVariables": "list<dict>"}],
        },
        "customContrasts": {
            "kind": "array",
        },
        "summarizedGroups": {
            "kind": "array",
            "shape": [{"groupName": "string", "n": "int", "variance": "number"}],
        },
    }
    coerced = _coerce_option_values(
        {
            "randomEffects": [{"randomVariables": []}, {"randomVariables": ["x"]}],
            "customContrasts": [{"values": [1, -1]}, {"value": "keepMe", "values": [0, 1]}],
            "summarizedGroups": [{"groupName": "A", "n": 10, "variance": 2.5}],
        },
        option_meta,
    )
    assert coerced["randomEffects"] == [
        {"randomVariables": [], "value": "#"},
        {"randomVariables": ["x"], "value": "#2"},
    ]
    assert coerced["customContrasts"] == [
        {"values": [1, -1], "value": "#"},
        {"value": "keepMe", "values": [0, 1]},
    ]
    # Custom non-"value" array schema must NOT receive an injected "value" key.
    assert coerced["summarizedGroups"] == [{"groupName": "A", "n": 10, "variance": 2.5}]
