"""Unit tests for three-axis ColumnMeta, native Polars type preservation, and ColumnFormatSpec on `jasp-table-v3`."""

from __future__ import annotations

import datetime
import decimal
import json
from pathlib import Path

import polars as pl
import pytest

from jasp import (
    ColumnFormatSpec,
    ColumnMeta,
    Dataset,
    Report,
    TableColumn,
    factor_codes,
    factor_levels,
    write_table_manifest_v3,
)
from jasp.results import Column
from jasp.testing import assert_valid_document


def _d11_token(display_name: str) -> str:
    return "jasp_enc_hex_" + display_name.encode("utf-8").hex() + "_end"


def _write_all_10_types_manifest(manifest_path: Path) -> dict[str, str]:
    """Write a `jasp-table-v3` dataset manifest covering all 10 physical Arrow types + full metadata."""
    df = pl.DataFrame(
        {
            "Amount (EUR)": pl.Series(
                [decimal.Decimal("12.500000"), decimal.Decimal("99.950000"), None],
                dtype=pl.Decimal(38, 6),
            ),
            "Count": pl.Series([10, 25, 42], dtype=pl.Int64),
            "Ratio": pl.Series([0.125, 0.5, 0.875], dtype=pl.Float64),
            "Order Date": pl.Series(
                [datetime.date(2026, 1, 15), datetime.date(2026, 2, 1), datetime.date(2026, 3, 20)],
                dtype=pl.Date,
            ),
            "Event Time": pl.Series(
                [
                    datetime.datetime(2026, 1, 15, 10, 30, tzinfo=datetime.timezone.utc),
                    datetime.datetime(2026, 2, 1, 14, 0, tzinfo=datetime.timezone.utc),
                    datetime.datetime(2026, 3, 20, 9, 15, tzinfo=datetime.timezone.utc),
                ],
                dtype=pl.Datetime("us", "Europe/Amsterdam"),
            ),
            "Clock": pl.Series(
                [datetime.time(8, 15, 0), datetime.time(12, 30, 0), datetime.time(17, 45, 30)],
                dtype=pl.Time,
            ),
            "Elapsed": pl.Series(
                [
                    datetime.timedelta(hours=2, minutes=30),
                    datetime.timedelta(minutes=45),
                    datetime.timedelta(hours=1),
                ],
                dtype=pl.Duration("us"),
            ),
            "Active": pl.Series([True, False, True], dtype=pl.Boolean),
            "Tier": pl.Series(
                ["Bronze", "Gold", "Silver"],
                dtype=pl.Enum(["Gold", "Silver", "Bronze"]),
            ),
            "Notes": pl.Series(["first note", "second note", None], dtype=pl.String),
        }
    )

    _, display_to_token = write_table_manifest_v3(
        df,
        manifest_path,
        dataset_id="ds-all10",
        kind="dataset",
        encode_d11=True,
        column_types={
            "Amount (EUR)": "scale",
            "Count": "scale",
            "Ratio": "scale",
            "Order Date": "scale",
            "Event Time": "scale",
            "Clock": "scale",
            "Elapsed": "scale",
            "Active": "nominal",
            "Tier": "ordinal",
            "Notes": "nominal",
        },
        column_formats={
            "Amount (EUR)": {"semantic": "currency", "currency_code": "eur", "decimals": 2},
            "Count": {"semantic": "unit", "unit_label": "items"},
            "Ratio": {"semantic": "percent", "decimals": 1},
            "Order Date": {"date_format": "iso"},
            "Event Time": {"timezone": "Europe/Amsterdam", "date_format": "%Y-%m-%d %H:%M"},
            "Elapsed": {"duration_unit": "h"},
            "Notes": {"semantic": "general"},
        },
        descriptions={"Amount (EUR)": "Net invoice revenue"},
        labels={"Tier": {"Gold": "Gold Member"}},
        empty_values={"Notes": ["N/A"]},
    )
    return display_to_token


def test_column_meta_all_10_physical_types_and_metadata(tmp_path: Path) -> None:
    manifest_path = tmp_path / "all_types.json"
    tokens = _write_all_10_types_manifest(manifest_path)
    ds = Dataset(manifest_path)

    # Lookup works via BOTH storage token AND display name!
    m_amt_tok = ds.column_meta(tokens["Amount (EUR)"])
    m_amt_dsp = ds.column_meta("Amount (EUR)")
    assert m_amt_tok == m_amt_dsp
    assert m_amt_tok == ColumnMeta(
        name=tokens["Amount (EUR)"],
        display_name="Amount (EUR)",
        measure="scale",
        data_type="decimal",
        semantic="currency",
        currency_code="EUR",
        timezone=None,
        decimals=2,
        decimal_scale=6,
        duration_unit=None,
        unit_label=None,
        date_format=None,
        description="Net invoice revenue",
        labels=None,
        empty_values=None,
        ordered=False,
    )

    assert ds.column_meta("Count") == ColumnMeta(
        name=tokens["Count"],
        display_name="Count",
        measure="scale",
        data_type="int64",
        semantic="unit",
        unit_label="items",
    )
    assert ds.column_meta("Ratio") == ColumnMeta(
        name=tokens["Ratio"],
        display_name="Ratio",
        measure="scale",
        data_type="float64",
        semantic="percent",
        decimals=1,
    )
    assert ds.column_meta("Order Date") == ColumnMeta(
        name=tokens["Order Date"],
        display_name="Order Date",
        measure="scale",
        data_type="date",
        date_format="iso",
    )
    assert ds.column_meta("Event Time") == ColumnMeta(
        name=tokens["Event Time"],
        display_name="Event Time",
        measure="scale",
        data_type="datetime",
        timezone="Europe/Amsterdam",
        date_format="%Y-%m-%d %H:%M",
    )
    assert ds.column_meta("Clock").data_type == "time"
    assert ds.column_meta("Clock").measure == "scale"

    assert ds.column_meta("Elapsed") == ColumnMeta(
        name=tokens["Elapsed"],
        display_name="Elapsed",
        measure="scale",
        data_type="duration",
        duration_unit="h",
    )
    assert ds.column_meta("Active").data_type == "boolean"
    assert ds.column_meta("Active").measure == "nominal"

    m_tier = ds.column_meta("Tier")
    assert m_tier.data_type == "categorical"
    assert m_tier.measure == "ordinal"
    assert m_tier.ordered is True
    assert m_tier.labels == {"Gold": "Gold Member"}

    # "general" semantic normalizes to None
    m_notes = ds.column_meta("Notes")
    assert m_notes.data_type == "text"
    assert m_notes.measure == "nominal"
    assert m_notes.semantic is None
    assert m_notes.empty_values == ("N/A",)
    assert m_notes.ordered is False

    with pytest.raises(KeyError):
        ds.column_meta("DoesNotExist")


def test_dataset_select_preserves_native_polars_dtypes_and_factor_levels(tmp_path: Path) -> None:
    manifest_path = tmp_path / "native_types.json"
    tokens = _write_all_10_types_manifest(manifest_path)
    ds = Dataset(manifest_path)

    view = ds.select(
        [
            "Amount (EUR)",
            "Count",
            "Ratio",
            "Order Date",
            "Event Time",
            "Clock",
            "Elapsed",
            "Active",
            "Tier",
            "Notes",
        ]
    )
    df = view.to_polars()

    assert df.schema["Amount (EUR)"] == pl.Decimal(38, 6)
    assert df.schema["Count"] == pl.Int64
    assert df.schema["Ratio"] == pl.Float64
    assert df.schema["Order Date"] == pl.Date
    assert df.schema["Event Time"] == pl.Datetime("us", "Europe/Amsterdam")
    assert df.schema["Clock"] == pl.Time
    assert df.schema["Elapsed"] == pl.Duration("us")
    assert df.schema["Active"] == pl.Boolean
    assert isinstance(df.schema["Tier"], pl.Enum)
    assert df.schema["Tier"].categories.to_list() == ["Gold", "Silver", "Bronze"]
    assert df.schema["Notes"] == pl.String

    # Non-alphabetical dictionary order preserved in factor_levels!
    assert factor_levels(df["Tier"]) == ["Gold", "Silver", "Bronze"]
    assert factor_levels(df["Order Date"]) == ["2026-01-15", "2026-02-01", "2026-03-20"]
    assert factor_levels(df["Clock"]) == ["08:15:00", "12:30:00", "17:45:30"]
    dur_lvls = factor_levels(df["Elapsed"])
    assert len(dur_lvls) == 3
    assert dur_lvls[0] == "0:45:00"
    assert dur_lvls[1] == "1:00:00"
    assert dur_lvls[2] == "2:30:00"
    lvls_c, codes_c = factor_codes(df["Elapsed"])
    assert lvls_c == dur_lvls
    assert codes_c == [2, 0, 1]

    assert factor_levels(df["Active"]) == ["false", "true"]
    assert factor_levels(df["Amount (EUR)"]) == ["12.500000", "99.950000"]

    # DatasetView.column_meta respects projection boundaries
    sub = ds.select([tokens["Order Date"]])
    assert sub.column_meta("Order Date").data_type == "date"
    with pytest.raises(PermissionError):
        sub.column_meta("Count")


def test_column_meta_on_v3_dataset_and_view_manifests_o1(tmp_path: Path) -> None:
    # 1. `kind == "dataset"` manifest (O(1), pure Polars blob)
    cols_dir = tmp_path / "cols"
    cols_dir.mkdir(parents=True)
    blob = cols_dir / "g_base.arrow"
    pl.DataFrame(
        {
            "c0": pl.Series([decimal.Decimal("10.000000")], dtype=pl.Decimal(38, 6)),
            "c1": pl.Series(
                [datetime.datetime(2026, 5, 1, 8, 0, tzinfo=datetime.timezone.utc)],
                dtype=pl.Datetime("us", "America/New_York"),
            ),
        }
    ).write_ipc(blob, compression="lz4")

    tok_rev = _d11_token("Revenue")
    tok_ts = _d11_token("Created")
    ds_path = tmp_path / "rev_0.json"
    ds_path.write_text(
        json.dumps(
            {
                "format_version": "jasp-table-v3",
                "kind": "dataset",
                "dataset_id": "ds-1",
                "dataset_uid": "u-1",
                "revision": 0,
                "rows": 1,
                "row_rev": 0,
                "columns": [
                    {
                        "name": tok_rev,
                        "display_name": "Revenue",
                        "measure": "scale",
                        "data_type": "decimal128",
                        "nullable": True,
                        "col_hash": "h-rev",
                        "blob": "cols/g_base.arrow",
                        "blob_col": "c0",
                        "format": {
                            "decimal_scale": 6,
                            "semantic": "currency",
                            "currency_code": "USD",
                            "decimals": 2,
                        },
                    },
                    {
                        "name": tok_ts,
                        "display_name": "Created",
                        "measure": "scale",
                        "data_type": "timestamp",
                        "nullable": True,
                        "col_hash": "h-ts",
                        "blob": "cols/g_base.arrow",
                        "blob_col": "c1",
                        "format": {
                            "timezone": "America/New_York",
                            "date_format": "iso",
                        },
                    },
                ],
                "storage": {"next_rev": 1, "filters": []},
            }
        ),
        encoding="utf-8",
    )
    ds = Dataset(ds_path)
    assert ds.column_meta("Revenue") == ColumnMeta(
        name=tok_rev,
        display_name="Revenue",
        measure="scale",
        data_type="decimal",
        semantic="currency",
        currency_code="USD",
        decimals=2,
        decimal_scale=6,
    )
    assert ds.column_meta(tok_ts).timezone == "America/New_York"
    assert ds.column_meta("Created").data_type == "datetime"

    # 2. `kind == "view"` manifest referencing an absolute pure blob path with O(1) metadata
    views_dir = tmp_path / "views"
    (views_dir / "rows").mkdir(parents=True)
    row_blob = views_dir / "rows" / "r0.arrow"
    pl.DataFrame({"__base_row": pl.Series([0], dtype=pl.Int32)}).write_ipc(row_blob, compression="lz4")

    view_path = views_dir / "v_bg.json"
    view_path.write_text(
        json.dumps(
            {
                "format_version": "jasp-table-v3",
                "kind": "view",
                "dataset_id": "ds-1",
                "dataset_uid": "u-1",
                "revision": 0,
                "rows": 1,
                "row_rev": 0,
                "columns": [
                    {
                        "name": f"{tok_rev}_scale",
                        "display_name": "Revenue",
                        "measure": "scale",
                        "data_type": "decimal128",
                        "nullable": True,
                        "col_hash": "h-rev-v",
                        "blob": str(blob),
                        "blob_col": "c0",
                        "format": {
                            "decimal_scale": 6,
                            "semantic": "currency",
                            "currency_code": "EUR",
                            "decimals": 2,
                        },
                        "view": {"source_token": tok_rev, "cast": "scale"},
                    }
                ],
                "view": {
                    "view_id": "v-bg",
                    "row_mask_hash": "rmh-0",
                    "base_row": {
                        "blob": "rows/r0.arrow",
                        "blob_col": "__base_row",
                        "base_rows": 1,
                        "base_row_rev": 0,
                    },
                    "spec": {},
                },
            }
        ),
        encoding="utf-8",
    )
    vds = Dataset(view_path)
    m = vds.column_meta(tok_rev)
    assert m.data_type == "decimal"
    assert m.decimal_scale == 6
    assert m.semantic == "currency"
    assert m.currency_code == "EUR"
    assert m.decimals == 2
    fs = ColumnFormatSpec.from_column_meta(m)
    assert fs is not None
    assert fs.kind == "currency"
    assert fs.currencyCode == "EUR"
    assert fs.currencySymbol == "€"


def test_column_format_spec_from_meta_and_wire_emission(tmp_path: Path) -> None:
    manifest_path = tmp_path / "fmt_wire.json"
    _write_all_10_types_manifest(manifest_path)
    ds = Dataset(manifest_path)

    spec_eur = ColumnFormatSpec.from_column_meta(ds.column_meta("Amount (EUR)"))
    assert spec_eur is not None
    assert spec_eur.kind == "currency"
    assert spec_eur.currencyCode == "EUR"
    assert spec_eur.currencySymbol == "€"
    assert spec_eur.decimals == 2

    spec_unit = ColumnFormatSpec.from_column_meta(ds.column_meta("Count"))
    assert spec_unit == ColumnFormatSpec(kind="unit", unitLabel="items")

    spec_pct = ColumnFormatSpec.from_column_meta(ds.column_meta("Ratio"))
    assert spec_pct == ColumnFormatSpec(kind="percent", decimals=1)

    spec_date = ColumnFormatSpec.from_column_meta(ds.column_meta("Order Date"))
    assert spec_date == ColumnFormatSpec(kind="date", dateFormat="iso")

    spec_dt = ColumnFormatSpec.from_column_meta(ds.column_meta("Event Time"))
    assert spec_dt == ColumnFormatSpec(
        kind="datetime", timezone="Europe/Amsterdam", dateFormat="%Y-%m-%d %H:%M"
    )

    spec_time = ColumnFormatSpec.from_column_meta(ds.column_meta("Clock"))
    assert spec_time == ColumnFormatSpec(kind="time")

    spec_dur = ColumnFormatSpec.from_column_meta(ds.column_meta("Elapsed"))
    assert spec_dur == ColumnFormatSpec(kind="duration", durationUnit="h")

    spec_bool = ColumnFormatSpec.from_column_meta(ds.column_meta("Active"))
    assert spec_bool == ColumnFormatSpec(kind="boolean")

    # Plain unformatted column -> None
    assert ColumnFormatSpec.from_column_meta(ds.column_meta("Notes")) is None
    assert (
        ColumnFormatSpec.from_column_meta(
            ColumnMeta(name="x", display_name="X", measure="scale", data_type="float64")
        )
        is None
    )

    # TableColumn / Column accepts both ColumnFormatSpec and dict (snake_case & camelCase)
    assert Column is TableColumn
    rep = Report()
    rep.table(
        "summary",
        "Summary",
        columns=[
            TableColumn(key="rev", label="Revenue", type="number", format_spec=spec_eur),
            Column(
                key="pct",
                label="Share",
                type="percent",
                format_spec={"kind": "percent", "decimals": 1},
            ),
            {
                "key": "dt",
                "label": "Date",
                "type": "string",
                "format_spec": {"kind": "date", "date_format": "iso"},
            },
            {
                "key": "dur",
                "label": "Elapsed",
                "type": "number",
                "formatSpec": {"kind": "duration", "durationUnit": "h"},
            },
        ],
        rows=[
            {
                "rev": decimal.Decimal("1234.56"),
                "pct": 0.125,
                "dt": datetime.date(2026, 12, 24),
                "dur": datetime.timedelta(hours=2),
            }
        ],
    )
    doc = rep.to_document()
    assert_valid_document(doc)
    raw = json.loads(doc.model_dump_json())
    cols = raw["nodes"][0]["columns"]
    assert cols[0]["formatSpec"]["kind"] == "currency"
    assert cols[0]["formatSpec"]["currencyCode"] == "EUR"
    assert cols[0]["formatSpec"]["currencySymbol"] == "€"
    assert cols[0]["formatSpec"]["decimals"] == 2
    assert cols[1]["formatSpec"]["kind"] == "percent"
    assert cols[1]["formatSpec"]["decimals"] == 1
    assert cols[2]["formatSpec"]["kind"] == "date"
    assert cols[2]["formatSpec"]["dateFormat"] == "iso"
    assert cols[3]["formatSpec"]["kind"] == "duration"
    assert cols[3]["formatSpec"]["durationUnit"] == "h"

    row0 = raw["nodes"][0]["rows"][0]
    assert row0["rev"] == pytest.approx(1234.56)
    assert row0["dt"] == "2026-12-24"
    assert row0["dur"] == 7_200_000_000
