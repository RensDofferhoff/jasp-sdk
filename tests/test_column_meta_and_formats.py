"""Unit tests for three-axis ColumnMeta, native Arrow/Polars type preservation, and ColumnFormatSpec."""

from __future__ import annotations

import datetime
import decimal
import json
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pytest

import jasp
from jasp import ColumnFormatSpec, ColumnMeta, Dataset, Report, TableColumn, factor_codes, factor_levels
from jasp.results import Column
from jasp.testing import assert_valid_document


def _d11_token(display_name: str) -> str:
    return "jasp_enc_hex_" + display_name.encode("utf-8").hex() + "_end"


def _write_all_10_types_arrow(path: Path) -> dict[str, str]:
    """Write an Arrow IPC file covering all 10 physical NEO Arrow types + full jasp:* metadata."""
    tokens = {
        "Amount (EUR)": _d11_token("Amount (EUR)"),
        "Count": _d11_token("Count"),
        "Ratio": _d11_token("Ratio"),
        "Order Date": _d11_token("Order Date"),
        "Event Time": _d11_token("Event Time"),
        "Clock": _d11_token("Clock"),
        "Elapsed": _d11_token("Elapsed"),
        "Active": _d11_token("Active"),
        "Tier": _d11_token("Tier"),
        "Notes": _d11_token("Notes"),
    }

    fields = [
        pa.field(
            tokens["Amount (EUR)"],
            pa.decimal128(38, 6),
            metadata={
                "jasp:display_name": "Amount (EUR)",
                "jasp:measure": "scale",
                "jasp:semantic": "currency",
                "jasp:currency_code": "eur",
                "jasp:decimals": "2",
            },
        ),
        pa.field(
            tokens["Count"],
            pa.int64(),
            metadata={
                "jasp:display_name": "Count",
                "jasp:type": "scale",
                "jasp:semantic": "unit",
                "jasp:unit": "items",
            },
        ),
        pa.field(
            tokens["Ratio"],
            pa.float64(),
            metadata={
                "jasp:display_name": "Ratio",
                "jasp:type": "scale",
                "jasp:semantic": "percent",
                "jasp:decimals": "1",
            },
        ),
        pa.field(
            tokens["Order Date"],
            pa.date32(),
            metadata={
                "jasp:display_name": "Order Date",
                "jasp:measure": "scale",
                "jasp:date_format": "iso",
            },
        ),
        pa.field(
            tokens["Event Time"],
            pa.timestamp("us", tz="Europe/Amsterdam"),
            metadata={
                "jasp:display_name": "Event Time",
                "jasp:type": "scale",
                "jasp:timezone": "Europe/Amsterdam",
                "jasp:date_format": "%Y-%m-%d %H:%M",
            },
        ),
        pa.field(
            tokens["Clock"],
            pa.time64("us"),
            metadata={
                "jasp:display_name": "Clock",
                "jasp:type": "scale",
            },
        ),
        pa.field(
            tokens["Elapsed"],
            pa.duration("us"),
            metadata={
                "jasp:display_name": "Elapsed",
                "jasp:type": "scale",
                "jasp:duration_unit": "h",
            },
        ),
        pa.field(
            tokens["Active"],
            pa.bool_(),
            metadata={
                "jasp:display_name": "Active",
                "jasp:type": "nominal",
            },
        ),
        pa.field(
            tokens["Tier"],
            pa.dictionary(pa.int32(), pa.utf8(), ordered=True),
            metadata={
                "jasp:display_name": "Tier",
                "jasp:type": "ordinal",
            },
        ),
        pa.field(
            tokens["Notes"],
            pa.utf8(),
            metadata={
                "jasp:display_name": "Notes",
                "jasp:type": "nominal",
                "jasp:semantic": "general",
            },
        ),
    ]
    schema = pa.schema(fields)
    arrays = [
        pa.array(
            [decimal.Decimal("12.500000"), decimal.Decimal("99.950000"), None],
            type=pa.decimal128(38, 6),
        ),
        pa.array([10, 25, 42], type=pa.int64()),
        pa.array([0.125, 0.5, 0.875], type=pa.float64()),
        pa.array(
            [datetime.date(2026, 1, 15), datetime.date(2026, 2, 1), datetime.date(2026, 3, 20)],
            type=pa.date32(),
        ),
        pa.array(
            [
                datetime.datetime(2026, 1, 15, 10, 30, tzinfo=datetime.timezone.utc),
                datetime.datetime(2026, 2, 1, 14, 0, tzinfo=datetime.timezone.utc),
                datetime.datetime(2026, 3, 20, 9, 15, tzinfo=datetime.timezone.utc),
            ],
            type=pa.timestamp("us", tz="Europe/Amsterdam"),
        ),
        pa.array(
            [datetime.time(8, 15, 0), datetime.time(12, 30, 0), datetime.time(17, 45, 30)],
            type=pa.time64("us"),
        ),
        pa.array(
            [
                datetime.timedelta(hours=2, minutes=30),
                datetime.timedelta(minutes=45),
                datetime.timedelta(hours=1),
            ],
            type=pa.duration("us"),
        ),
        pa.array([True, False, True], type=pa.bool_()),
        pa.DictionaryArray.from_arrays(
            pa.array([2, 0, 1], type=pa.int32()),
            pa.array(["Gold", "Silver", "Bronze"], type=pa.utf8()),
            ordered=True,
        ),
        pa.array(["first note", "second note", None], type=pa.utf8()),
    ]
    tbl = pa.Table.from_arrays(arrays, schema=schema)
    with pa.OSFile(str(path), "wb") as sink:
        with pa_ipc.new_file(sink, schema) as writer:
            writer.write_table(tbl)
    return tokens


def test_column_meta_all_10_physical_types_and_metadata(tmp_path: Path) -> None:
    arrow_path = tmp_path / "all_types.arrow"
    tokens = _write_all_10_types_arrow(arrow_path)
    ds = Dataset(arrow_path)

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

    assert ds.column_meta("Tier").data_type == "categorical"
    assert ds.column_meta("Tier").measure == "ordinal"

    # "general" semantic normalizes to None
    assert ds.column_meta("Notes").data_type == "text"
    assert ds.column_meta("Notes").measure == "nominal"
    assert ds.column_meta("Notes").semantic is None

    with pytest.raises(KeyError):
        ds.column_meta("DoesNotExist")


def test_dataset_select_preserves_native_polars_dtypes_and_factor_levels(tmp_path: Path) -> None:
    arrow_path = tmp_path / "native_types.arrow"
    tokens = _write_all_10_types_arrow(arrow_path)
    ds = Dataset(arrow_path)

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
    # Native temporal / duration / decimal / boolean columns never crash factor_levels or factor_codes!
    assert factor_levels(df["Order Date"]) == ["2026-01-15", "2026-02-01", "2026-03-20"]
    assert factor_levels(df["Clock"]) == ["08:15:00", "12:30:00", "17:45:30"]
    dur_lvls = factor_levels(df["Elapsed"])
    assert len(dur_lvls) == 3
    # Sorted chronologically: 45 min < 1 hour < 2h 30m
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


def test_column_meta_on_ds2_and_av2_manifests(tmp_path: Path) -> None:
    # 1. ds2 manifest (O(1), no blob open needed for column_meta)
    blob = tmp_path / "c0.arrow"
    pa_tbl = pa.table(
        {
            "c0": pa.array([decimal.Decimal("10.000000")], type=pa.decimal128(38, 6)),
            "c1": pa.array(
                [datetime.datetime(2026, 5, 1, 8, 0, tzinfo=datetime.timezone.utc)],
                type=pa.timestamp("us", tz="America/New_York"),
            ),
        }
    )
    with pa.OSFile(str(blob), "wb") as sink:
        with pa_ipc.new_file(sink, pa_tbl.schema) as w:
            w.write_table(pa_tbl)

    tok_rev = _d11_token("Revenue")
    tok_ts = _d11_token("Created")
    ds2_path = tmp_path / "rev_0.json"
    ds2_path.write_text(
        json.dumps(
            {
                "format_version": "ds2",
                "dataset_uid": "u-1",
                "row_rev": 0,
                "rows": 1,
                "columns": [
                    {
                        "name": tok_rev,
                        "display_name": "Revenue",
                        "level": "scale",
                        "arrow_type": "decimal128",
                        "decimal_scale": 6,
                        "semantic": "currency",
                        "currency_code": "USD",
                        "decimals": 2,
                        "col_rev": 1,
                        "blob": "c0.arrow",
                        "blob_col": "c0",
                    },
                    {
                        "name": tok_ts,
                        "display_name": "Created",
                        "level": "scale",
                        "arrow_type": "timestamp",
                        "timezone": "America/New_York",
                        "date_format": "iso",
                        "col_rev": 1,
                        "blob": "c0.arrow",
                        "blob_col": "c1",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    ds2 = Dataset(ds2_path)
    assert ds2.column_meta("Revenue") == ColumnMeta(
        name=tok_rev,
        display_name="Revenue",
        measure="scale",
        data_type="decimal",
        semantic="currency",
        currency_code="USD",
        decimals=2,
        decimal_scale=6,
    )
    assert ds2.column_meta(tok_ts).timezone == "America/New_York"
    assert ds2.column_meta("Created").data_type == "datetime"

    # 2. av2 manifest (lazy footer-only Arrow field inspection)
    meta_blob = tmp_path / "av2_blob.arrow"
    av_schema = pa.schema(
        [
            pa.field(
                "c0",
                pa.date32(),
                metadata={"jasp:measure": "ordinal", "jasp:date_format": "iso"},
            )
        ]
    )
    av_tbl = pa.Table.from_arrays(
        [pa.array([datetime.date(2026, 1, 1)], type=pa.date32())], schema=av_schema
    )
    with pa.OSFile(str(meta_blob), "wb") as sink:
        with pa_ipc.new_file(sink, av_schema) as w:
            w.write_table(av_tbl)

    tok_d = _d11_token("Wave Date")
    av2_path = tmp_path / "view.json"
    av2_path.write_text(
        json.dumps(
            {
                "format_version": "av2",
                "rows": 1,
                "row_mask_hash": "rmh",
                "token_map": {tok_d: "Wave Date"},
                "col_hashes": {tok_d: "h1"},
                "columns": [
                    {
                        "field": tok_d,
                        "token": tok_d,
                        "as": "ordinal",
                        "path": str(meta_blob),
                        "blob_col": "c0",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    av_ds = Dataset(av2_path)
    m_av = av_ds.column_meta("Wave Date")
    assert m_av.name == tok_d
    assert m_av.display_name == "Wave Date"
    assert m_av.data_type == "date"
    assert m_av.measure == "ordinal"
    assert m_av.date_format == "iso"


def test_column_format_spec_from_meta_and_wire_emission(tmp_path: Path) -> None:
    arrow_path = tmp_path / "fmt_wire.arrow"
    _write_all_10_types_arrow(arrow_path)
    ds = Dataset(arrow_path)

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
    assert ColumnFormatSpec.from_column_meta(
        ColumnMeta(name="x", display_name="X", measure="scale", data_type="float64")
    ) is None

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


def test_av2_hardlinked_base_blob_reads_entry_metadata(tmp_path: Path) -> None:
    """Zero-copy hardlinked `bg_*.arrow` blobs have empty Arrow field metadata; `av2` carries
    authoritative `jasp:*` metadata in `entry["metadata"]` (must win over empty/stale blob meta)."""
    blob = tmp_path / "bg_base.arrow"
    pa_tbl = pa.Table.from_arrays(
        [pa.array([decimal.Decimal("12.345600")], type=pa.decimal128(38, 6))],
        schema=pa.schema([pa.field("c0", pa.decimal128(38, 6))]),
    )
    with pa.OSFile(str(blob), "wb") as sink:
        with pa_ipc.new_file(sink, pa_tbl.schema) as w:
            w.write_table(pa_tbl)

    tok = _d11_token("Amount EUR")
    av2_path = tmp_path / "view.json"
    av2_path.write_text(
        json.dumps(
            {
                "format_version": "av2",
                "view_id": "v-bg",
                "base_revision": 0,
                "dataset_id": "ds-1",
                "rows": 1,
                "token_map": {tok: "Amount EUR"},
                "columns": [
                    {
                        "field": f"{tok}_scale",
                        "token": tok,
                        "as": "scale",
                        "path": str(blob),
                        "blob_col": "c0",
                        "metadata": {
                            "jasp:display_name": "Amount EUR",
                            "jasp:type": "scale",
                            "jasp:semantic": "currency",
                            "jasp:currency_code": "EUR",
                            "jasp:decimals": "2",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ds = Dataset(av2_path)
    m = ds.column_meta(tok)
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
