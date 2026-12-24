"""Boundary, security, pure-Polars, and zero-pyarrow contract tests for `jasp-table-v3`."""

from __future__ import annotations

import datetime
import decimal
import json
import sys
from pathlib import Path
from typing import Any

import blake3
import polars as pl
import pytest

import jasp
from jasp.data import (
    INLINE_LEVELS_THRESHOLD,
    TABLE_FORMAT_VERSION,
    levels_blob_hash,
    resolve_column_levels,
    write_levels_blob,
    write_table_manifest_v3,
)
from jasp.results import _write_arrow_sidecar


def _make_levels(n: int) -> list[str]:
    # Deliberately non-alphabetical order (descending + Unicode) to prove exact order & UTF-8 parity.
    return [f"Lvl_{n - i:04d}_€" for i in range(n)]


@pytest.mark.parametrize("n_levels", [0, 1, 256])
def test_levels_inline_boundary_zero_meta_dir_created(tmp_path: Path, n_levels: int) -> None:
    """`levels` = 0, 1, 256 are stored inline in JSON with ZERO `meta/` directory created."""
    lvls = _make_levels(n_levels)
    if n_levels == 0:
        df = pl.DataFrame({"cat": pl.Series([], dtype=pl.Enum([])), "x": pl.Series([], dtype=pl.Float64)})
    else:
        df = pl.DataFrame(
            {
                "cat": pl.Series([lvls[-1], lvls[0], None], dtype=pl.Enum(lvls)),
                "x": [1.0, 2.0, 3.0],
            }
        )

    for kind in ("dataset", "view"):
        sub_dir = tmp_path / f"k_{kind}_{n_levels}"
        mpath, _ = write_table_manifest_v3(df, sub_dir / "manifest.json", kind=kind)
        raw = json.loads(mpath.read_text(encoding="utf-8"))
        assert raw["format_version"] == TABLE_FORMAT_VERSION
        assert raw["kind"] == kind
        cat_col = next(c for c in raw["columns"] if c["display_name"] == "cat")
        assert cat_col["data_type"] == "dictionary"
        assert cat_col["levels"] == lvls
        assert "levels_blob" not in cat_col
        assert not (sub_dir / "meta").exists(), "meta/ directory must NOT be created for <= 256 levels"

        # Round-trip through Dataset -> Polars preserves exact non-alphabetical pl.Enum order!
        ds = jasp.Dataset(mpath)
        loaded = ds.to_polars()
        if n_levels > 0:
            assert isinstance(loaded.schema["cat"], pl.Enum)
            assert loaded.schema["cat"].categories.to_list() == lvls
            assert loaded["cat"].to_list() == [lvls[-1], lvls[0], None]
        else:
            assert loaded.height == 0


@pytest.mark.parametrize("n_levels", [257, 500])
def test_levels_spill_boundary_dataset_view_and_caching(
    tmp_path: Path, n_levels: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`levels` = 257 and 500 spill to `meta/levels_<blake3_24>.json`, preserve exact `pl.Enum` order
    on both `dataset` and `view` (including absolute `levels_blob` on `view`), and cache reads."""
    lvls = _make_levels(n_levels)
    expected_compact = json.dumps(lvls, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    expected_hash = blake3.blake3(b"jasp-levels-v1\x00" + expected_compact).hexdigest()[:24]
    assert levels_blob_hash(lvls) == expected_hash

    sample_vals = [lvls[-1], lvls[0], lvls[128], None]
    df = pl.DataFrame(
        {
            "sku": pl.Series(sample_vals, dtype=pl.Enum(lvls)),
            "qty": [10, 20, 30, 40],
        }
    )

    # 1. kind == "dataset"
    ds_dir = tmp_path / f"ds_{n_levels}"
    ds_mpath, _ = write_table_manifest_v3(df, ds_dir / "rev_0.json", kind="dataset")
    ds_raw = json.loads(ds_mpath.read_text(encoding="utf-8"))
    sku_col = next(c for c in ds_raw["columns"] if c["display_name"] == "sku")
    assert "levels" not in sku_col
    assert sku_col["levels_blob"] == f"meta/levels_{expected_hash}.json"
    levels_file = ds_dir / sku_col["levels_blob"]
    assert levels_file.is_file()
    assert levels_file.read_bytes() == expected_compact

    # Verify lazy loading (0 reads on open) + cached reads (1 read across multiple scans)!
    read_hits: list[Path] = []
    real_read_bytes = Path.read_bytes

    def _counting_read_bytes(self: Path) -> bytes:
        if self.name.startswith("levels_"):
            read_hits.append(self)
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _counting_read_bytes)

    ds = jasp.Dataset(ds_mpath)
    assert read_hits == [], "Opening Dataset must not read levels_blob eagerly"

    df1 = ds.to_polars()
    assert len(read_hits) == 1
    assert isinstance(df1.schema["sku"], pl.Enum)
    assert df1.schema["sku"].categories.to_list() == lvls
    assert df1["sku"].to_list() == sample_vals

    # Repeated scans of the same column MUST reuse the in-memory cache (still 1 read total)!
    df2 = ds.select(["sku"]).to_polars()
    df3 = ds.scan_polars().collect()
    assert len(read_hits) == 1
    assert df2.schema["sku"].categories.to_list() == lvls
    assert df3.schema["sku"].categories.to_list() == lvls
    monkeypatch.undo()

    # 2. kind == "view" referencing the dataset's immutable `levels_blob` via an ABSOLUTE path!
    views_dir = tmp_path / f"views_{n_levels}"
    (views_dir / "rows").mkdir(parents=True)
    row_blob = views_dir / "rows" / "r0.arrow"
    pl.DataFrame({"__base_row": pl.Series([0, 1, 2, 3], dtype=pl.Int32)}).write_ipc(
        row_blob, compression="lz4"
    )
    view_mpath = views_dir / "v_shared.json"
    view_mpath.write_text(
        json.dumps(
            {
                "format_version": TABLE_FORMAT_VERSION,
                "kind": "view",
                "dataset_id": "ds-1",
                "dataset_uid": ds_raw["dataset_uid"],
                "revision": 0,
                "rows": 4,
                "row_rev": 0,
                "columns": [
                    {
                        "name": "sku",
                        "display_name": "sku",
                        "measure": "nominal",
                        "data_type": "dictionary",
                        "nullable": True,
                        "col_hash": "ch-sku",
                        "blob": str((ds_dir / sku_col["blob"]).resolve()),
                        "blob_col": sku_col["blob_col"],
                        "levels_blob": str(levels_file.resolve()),
                        "view": {"source_token": "sku", "cast": "nominal"},
                    }
                ],
                "view": {
                    "view_id": "v-shared",
                    "row_mask_hash": "rmh-shared",
                    "base_row": {
                        "blob": "rows/r0.arrow",
                        "blob_col": "__base_row",
                        "base_rows": 4,
                        "base_row_rev": 0,
                    },
                    "spec": {},
                },
            }
        ),
        encoding="utf-8",
    )
    vds = jasp.Dataset(view_mpath)
    vdf = vds.to_polars()
    assert isinstance(vdf.schema["sku"], pl.Enum)
    assert vdf.schema["sku"].categories.to_list() == lvls
    assert vdf["sku"].to_list() == sample_vals


def test_manifest_validation_mutual_exclusion_path_traversal_and_kind_invariants(tmp_path: Path) -> None:
    """Reject mutual-exclusion violations, path traversal (`..`), absolute paths on `dataset`,
    wrong format_version, and kind-inconsistent blocks."""
    (tmp_path / "cols").mkdir()
    blob = tmp_path / "cols" / "g_0.arrow"
    pl.DataFrame({"c0": ["A", "B"]}).write_ipc(blob, compression="lz4")
    lvls_rel = write_levels_blob(tmp_path, ["A", "B"])

    def _base_manifest(**overrides: Any) -> dict[str, Any]:
        m: dict[str, Any] = {
            "format_version": TABLE_FORMAT_VERSION,
            "kind": "dataset",
            "dataset_id": "ds-1",
            "dataset_uid": "u1",
            "revision": 0,
            "rows": 2,
            "row_rev": 0,
            "columns": [
                {
                    "name": "g",
                    "display_name": "g",
                    "measure": "nominal",
                    "data_type": "dictionary",
                    "nullable": True,
                    "col_hash": "h0",
                    "blob": "cols/g_0.arrow",
                    "blob_col": "c0",
                    "levels": ["A", "B"],
                }
            ],
        }
        m.update(overrides)
        return m

    def _expect_reject(manifest: dict[str, Any], name: str, match: str) -> None:
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            jasp.Dataset(p)

    # 1. Both `levels` and `levels_blob` set -> rejected!
    m_both = _base_manifest()
    m_both["columns"][0]["levels_blob"] = lvls_rel
    _expect_reject(m_both, "both_levels", "both 'levels' and 'levels_blob'")

    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_column_levels({"name": "g", "levels": ["A"], "levels_blob": lvls_rel}, tmp_path)

    # 2. Path traversal in `blob` and `levels_blob` -> rejected!
    for bad_blob in ("../escape.arrow", "cols/../../escape.arrow", "cols\\bad.arrow", "/etc/passwd.arrow"):
        m_bad_b = _base_manifest()
        m_bad_b["columns"][0]["blob"] = bad_blob
        _expect_reject(m_bad_b, f"bad_blob_{abs(hash(bad_blob))}", "Unsafe|Absolute|traversal")

    for bad_lb in ("../evil.json", "meta/../../evil.json", "/etc/passwd.json", "meta/bad.txt"):
        m_bad_lb = _base_manifest()
        m_bad_lb["columns"][0].pop("levels")
        m_bad_lb["columns"][0]["levels_blob"] = bad_lb
        _expect_reject(m_bad_lb, f"bad_lb_{abs(hash(bad_lb))}", "Unsafe|Absolute|traversal")

    # Even on `kind == "view"`, `..` inside an absolute path is rejected!
    m_view_dotdot = _base_manifest(kind="view")
    m_view_dotdot["columns"][0]["blob"] = f"{tmp_path}/../evil.arrow"
    _expect_reject(m_view_dotdot, "view_abs_dotdot", "traversal|Unsafe")

    # 3. Wrong format_version (`av2`, `ds2`) -> rejected cleanly!
    _expect_reject(_base_manifest(format_version="av2"), "legacy_av2", "Unsupported manifest format_version")
    _expect_reject(_base_manifest(format_version="ds2"), "legacy_ds2", "Unsupported manifest format_version")

    # 4. Kind consistency (T2 & T4): view must not carry `storage`, `labels`, or `empty_values`.
    m_view_labels = _base_manifest(kind="view")
    m_view_labels["columns"][0]["labels"] = {"A": "Alpha"}
    _expect_reject(m_view_labels, "view_labels", "must not carry 'labels'")

    m_view_empty = _base_manifest(kind="view")
    m_view_empty["columns"][0]["empty_values"] = ["-999"]
    _expect_reject(m_view_empty, "view_empty", "must not carry 'empty_values'")

    m_ds_view = _base_manifest(kind="dataset")
    m_ds_view["columns"][0]["view"] = {"source_token": "g", "cast": "nominal"}
    _expect_reject(m_ds_view, "ds_col_view", "must not carry 'view'")


def test_outputs_decimal_datetime_duration_and_levels_256_vs_257(tmp_path: Path) -> None:
    """`output_column()` and `output_dataset()` write pure Polars `.arrow` IPC (zero `jasp:*` headers)
    and emit exact `jasp-table-v3` `ColumnDescriptor` metadata with 256 inline vs 257 spilled levels."""
    lvls_256 = _make_levels(INLINE_LEVELS_THRESHOLD)
    lvls_257 = _make_levels(INLINE_LEVELS_THRESHOLD + 1)

    @jasp.analysis("RichOutputsV3")
    def _rich_outputs(data: jasp.Dataset, _opts: dict[str, Any]) -> jasp.Report:
        rep = jasp.Report()
        # 1. Decimal(38, 6) + EUR currency via structured `format=`
        rep.output_column(
            "profit_eur",
            name="Net Profit (€)",
            values=[decimal.Decimal("12.50"), decimal.Decimal("99.950000"), None],
            column_type="scale",
            format={"semantic": "currency", "currency_code": "eur", "decimals": 2},
            description="Revenue minus cost",
        )
        # 2. Legacy `metadata=` kwargs mapped cleanly into structured `format`
        rep.output_column(
            "legacy_eur",
            name="Legacy EUR",
            values=pl.Series([decimal.Decimal("1.000000"), decimal.Decimal("2.000000"), decimal.Decimal("3.000000")], dtype=pl.Decimal(38, 6)),
            column_type="scale",
            metadata={"jasp:semantic": "currency", "jasp:currency_code": "EUR", "jasp:decimals": "2"},
        )
        # 3. 256-level pl.Enum -> inline `levels`, NO `levels_blob`
        rep.output_column(
            "cat_256",
            name="Cat 256",
            values=pl.Series([lvls_256[-1], lvls_256[0], None], dtype=pl.Enum(lvls_256)),
            column_type="ordinal",
        )
        # 4. 257-level pl.Enum -> spilled `levels_blob`, NO inline `levels`
        rep.output_column(
            "cat_257",
            name="Cat 257",
            values=pl.Series([lvls_257[-1], lvls_257[0], lvls_257[100]], dtype=pl.Enum(lvls_257)),
            column_type="nominal",
        )

        # 5. Full typed `output_dataset()` covering Decimal, Datetime(tz), Duration, 256 & 257 Enums, free text
        out_df = pl.DataFrame(
            {
                "amount": pl.Series(
                    [decimal.Decimal("10.100000"), decimal.Decimal("20.200000")],
                    dtype=pl.Decimal(38, 6),
                ),
                "ts": pl.Series(
                    [
                        datetime.datetime(2026, 3, 1, 9, 0, tzinfo=datetime.timezone.utc),
                        datetime.datetime(2026, 3, 2, 14, 30, tzinfo=datetime.timezone.utc),
                    ],
                    dtype=pl.Datetime("us", "Europe/Amsterdam"),
                ),
                "elapsed": pl.Series(
                    [datetime.timedelta(minutes=15), datetime.timedelta(hours=2)],
                    dtype=pl.Duration("us"),
                ),
                "enum_256": pl.Series([lvls_256[0], lvls_256[-1]], dtype=pl.Enum(lvls_256)),
                "enum_257": pl.Series([lvls_257[0], lvls_257[-1]], dtype=pl.Enum(lvls_257)),
                "notes": pl.Series(["free text 1", "free text 2"], dtype=pl.String),
            }
        )
        rep.output_dataset(
            "typed_out",
            title="Typed Output",
            data=out_df,
            column_types={
                "amount": "scale",
                "ts": "scale",
                "elapsed": "scale",
                "enum_256": "ordinal",
                "enum_257": "nominal",
                "notes": "nominal",
            },
            column_formats={
                "amount": {"semantic": "currency", "currency_code": "EUR", "decimals": 2},
                "elapsed": {"duration_unit": "min"},
            },
            column_metadata={
                "ts": {"jasp:timezone": "Europe/Amsterdam"},
                "notes": {"jasp:data_type": "utf8"},
            },
        )
        return rep

    res = jasp.testing.run(_rich_outputs, {"x": [1.0, 2.0, 3.0]}, {}, tmp_path=tmp_path)
    results_dir = tmp_path / "results"
    assert res.data_outputs is not None

    # Verify column descriptors & pure `.arrow` files!
    d_eur = res.output_column_descriptor("profit_eur")
    assert d_eur == {
        "display_name": "Net Profit (€)",
        "measure": "scale",
        "data_type": "decimal128",
        "format": {"decimal_scale": 6, "semantic": "currency", "currency_code": "EUR", "decimals": 2},
        "description": "Revenue minus cost",
    }
    assert res.output_column("profit_eur").dtype == pl.Decimal(38, 6)

    d_leg = res.output_column_descriptor("legacy_eur")
    assert d_leg["format"] == {"decimal_scale": 6, "semantic": "currency", "currency_code": "EUR", "decimals": 2}

    d_256 = res.output_column_descriptor("cat_256")
    assert d_256["measure"] == "ordinal"
    assert d_256["data_type"] == "dictionary"
    assert d_256["levels"] == lvls_256
    assert "levels_blob" not in d_256
    assert isinstance(res.output_column("cat_256").dtype, pl.Enum)
    assert res.output_column("cat_256").dtype.categories.to_list() == lvls_256

    d_257 = res.output_column_descriptor("cat_257")
    assert d_257["measure"] == "nominal"
    assert d_257["data_type"] == "dictionary"
    assert "levels" not in d_257
    assert d_257["levels_blob"] == f"meta/levels_{levels_blob_hash(lvls_257)}.json"
    assert (results_dir / d_257["levels_blob"]).is_file()
    assert isinstance(res.output_column("cat_257").dtype, pl.Enum)
    assert res.output_column("cat_257").dtype.categories.to_list() == lvls_257

    # Verify dataset descriptors & exact types!
    ds_descs = res.output_dataset_descriptor_map("typed_out")
    assert ds_descs["amount"]["data_type"] == "decimal128"
    assert ds_descs["amount"]["format"] == {"decimal_scale": 6, "semantic": "currency", "currency_code": "EUR", "decimals": 2}
    assert ds_descs["ts"]["data_type"] == "timestamp"
    assert ds_descs["ts"]["format"] == {"timezone": "Europe/Amsterdam"}
    assert ds_descs["elapsed"]["data_type"] == "duration"
    assert ds_descs["elapsed"]["format"] == {"duration_unit": "min"}
    assert ds_descs["enum_256"]["levels"] == lvls_256 and "levels_blob" not in ds_descs["enum_256"]
    assert "levels" not in ds_descs["enum_257"]
    assert ds_descs["enum_257"]["levels_blob"] == f"meta/levels_{levels_blob_hash(lvls_257)}.json"
    assert ds_descs["notes"]["data_type"] == "utf8"
    assert "levels" not in ds_descs["notes"] and "levels_blob" not in ds_descs["notes"]

    staged_ds = res.output_dataset("typed_out")
    assert staged_ds.schema["amount"] == pl.Decimal(38, 6)
    assert staged_ds.schema["ts"] == pl.Datetime("us", "Europe/Amsterdam")
    assert staged_ds.schema["elapsed"] == pl.Duration("us")
    assert isinstance(staged_ds.schema["enum_256"], pl.Enum)
    assert staged_ds.schema["enum_256"].categories.to_list() == lvls_256
    assert isinstance(staged_ds.schema["enum_257"], pl.Enum)
    assert staged_ds.schema["enum_257"].categories.to_list() == lvls_257
    assert staged_ds.schema["notes"] == pl.String

    # Every emitted `.arrow` file under `_outputs/` must be 100% pure (zero `jasp:*` headers!).
    arrow_files = list((results_dir / "_outputs").glob("*.arrow"))
    assert len(arrow_files) == 5
    for af in arrow_files:
        raw = af.read_bytes()
        assert b"jasp:" not in raw, f"Found legacy jasp:* header inside pure Arrow blob {af}"
        assert b"_PL_ENUM_VALUES2" not in raw, f"Found private Polars enum metadata in {af}"


def test_content_hash_changes_when_descriptor_metadata_changes(tmp_path: Path) -> None:
    """`content_hash` covers both staging `.arrow` bytes AND canonical `ColumnDescriptor` JSON."""
    r1 = jasp.Report()
    r1.output_column(
        "m",
        name="Price",
        values=[decimal.Decimal("10.000000")],
        target="ds-1",
        format={"semantic": "currency", "currency_code": "EUR"},
        output_dir=tmp_path / "r1",
    )
    r2 = jasp.Report()
    r2.output_column(
        "m",
        name="Price",
        values=[decimal.Decimal("10.000000")],
        target="ds-1",
        format={"semantic": "currency", "currency_code": "USD"},
        output_dir=tmp_path / "r2",
    )
    h1 = r1.data_outputs()["columns"][0]["content_hash"]  # type: ignore[index]
    h2 = r2.data_outputs()["columns"][0]["content_hash"]  # type: ignore[index]
    assert h1 != h2


def test_flechette_plot_sidecar_casts_enum_and_categorical_to_string(tmp_path: Path) -> None:
    """`_write_arrow_sidecar` casts `pl.Enum` and `pl.Categorical` columns to `pl.String`
    so `@uwdata/flechette 2.8` never hits Polars `uint8` dictionary index failures."""
    df = pl.DataFrame(
        {
            "grp_enum": pl.Series(["Zebra", "Alpha", "Zebra"], dtype=pl.Enum(["Zebra", "Alpha"])),
            "grp_cat": pl.Series(["Low", "High", "Low"], dtype=pl.Categorical),
            "plain_str": pl.Series(["s1", "s2", "s3"], dtype=pl.String),
            "x": [1.0, 2.0, 3.0],
        }
    )
    fname = _write_arrow_sidecar(df, output_dir=tmp_path, prefix="flechette_test")
    loaded = pl.read_ipc(tmp_path / fname)
    assert loaded.schema["grp_enum"] == pl.String
    assert loaded.schema["grp_cat"] == pl.String
    assert loaded.schema["plain_str"] == pl.String
    assert loaded.schema["x"] == pl.Float64
    assert loaded["grp_enum"].to_list() == ["Zebra", "Alpha", "Zebra"]
    assert loaded["grp_cat"].to_list() == ["Low", "High", "Low"]


def test_emitted_manifests_conform_to_table_manifest_schema(tmp_path: Path) -> None:
    """Verify manifests written by `write_table_manifest_v3` match `orchestrator/table-manifest.schema.json`."""
    repo_root = Path(__file__).resolve().parents[4]
    schema_path = repo_root / "orchestrator" / "table-manifest.schema.json"
    if not schema_path.is_file():
        pytest.skip("table-manifest.schema.json not present")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    lvls_300 = _make_levels(300)
    df = pl.DataFrame(
        {
            "amount": pl.Series([decimal.Decimal("12.340000"), decimal.Decimal("56.780000")], dtype=pl.Decimal(38, 6)),
            "sku": pl.Series([lvls_300[0], lvls_300[-1]], dtype=pl.Enum(lvls_300)),
            "tier": pl.Series(["Gold", "Silver"], dtype=pl.Enum(["Gold", "Silver", "Bronze"])),
        }
    )
    for kind in ("dataset", "view"):
        mpath, _ = write_table_manifest_v3(
            df,
            tmp_path / f"schema_{kind}" / "manifest.json",
            kind=kind,
            encode_d11=True,
            column_types={"amount": "scale", "sku": "nominal", "tier": "ordinal"},
            column_formats={"amount": {"semantic": "currency", "currency_code": "EUR", "decimals": 2}},
            labels={"tier": {"Gold": "Gold Tier"}} if kind == "dataset" else None,
        )
        m = json.loads(mpath.read_text(encoding="utf-8"))
        for req_key in schema["required"]:
            assert req_key in m, f"Missing required top-level key {req_key!r} on kind={kind}"
        assert m["format_version"] == "jasp-table-v3"
        assert m["kind"] == kind
        col_req = schema["definitions"]["TableColumn"]["required"]
        valid_dts = set(schema["definitions"]["ColumnArrowType"]["enum"])
        valid_measures = set(schema["definitions"]["Level"]["enum"])
        for col in m["columns"]:
            for rk in col_req:
                assert rk in col, f"Missing required TableColumn key {rk!r}"
            assert col["data_type"] in valid_dts
            assert col["measure"] in valid_measures
            assert not ("levels" in col and "levels_blob" in col)
        if kind == "view":
            assert "storage" not in m
            for rk in schema["definitions"]["TableViewMeta"]["required"]:
                assert rk in m["view"]
            for rk in schema["definitions"]["BaseRowRef"]["required"]:
                assert rk in m["view"]["base_row"]
        else:
            assert "view" not in m
            assert "next_rev" in m["storage"]


def test_zero_pyarrow_imported_anywhere_in_jasp_sdk_or_jasp_graphs(tmp_path: Path) -> None:
    """In an isolated Python process where `import pyarrow` is strictly blocked via `sys.meta_path`,
    all `jasp-sdk` and `jasp-graphs` modules import and execute full v3 read/write/output/plot
    workflows with zero `pyarrow` usage."""
    import subprocess

    script = r"""
import datetime
import decimal
import sys
from pathlib import Path

class _BlockPyArrow:
    def find_spec(self, fullname, path, target=None):
        if fullname == "pyarrow" or fullname.startswith("pyarrow."):
            raise ModuleNotFoundError("pyarrow is strictly blocked in zero-pyarrow test")
        return None

sys.meta_path.insert(0, _BlockPyArrow())

import polars as pl
import jasp
import jasp.cache
import jasp.custom_plots
import jasp.data
import jasp.dev
import jasp.formula
import jasp.headless
import jasp.module
import jasp.results
import jasp.runtime
import jasp.testing
import jasp.worker
import jasp_graphs as jg

work = Path(sys.argv[1])
lvls_257 = [f"L{257 - i:03d}" for i in range(257)]
df = pl.DataFrame({
    "amount": pl.Series([decimal.Decimal("12.340000"), decimal.Decimal("56.780000")], dtype=pl.Decimal(38, 6)),
    "when": pl.Series([datetime.date(2026, 1, 1), datetime.date(2026, 1, 2)], dtype=pl.Date),
    "cat": pl.Series([lvls_257[-1], lvls_257[0]], dtype=pl.Enum(lvls_257)),
})
ds = jasp.Dataset.from_polars(
    df,
    work / "ds.json",
    column_formats={"amount": {"semantic": "currency", "currency_code": "EUR"}},
)
loaded = ds.to_polars()
assert loaded.schema["amount"] == pl.Decimal(38, 6)
assert isinstance(loaded.schema["cat"], pl.Enum)
assert loaded.schema["cat"].categories.to_list() == lvls_257

@jasp.analysis("ZeroPyArrowCheck")
def _check(data: jasp.Dataset, _opts: dict) -> jasp.Report:
    rep = jasp.Report()
    sub = data.to_polars()
    rep.output_column(
        "out_cat",
        name="Out Cat",
        values=sub["cat"],
        column_type="ordinal",
    )
    rep.output_dataset("out_ds", title="Out DS", data=sub)
    chart = jg.temporal_line(
        pl.DataFrame({"d": [datetime.date(2026, 1, 1), datetime.date(2026, 1, 2)], "v": [1.0, 2.0]}),
        "d",
        "v",
        x_meta=data.column_meta("when"),
        y_meta=data.column_meta("amount"),
    )
    rep.plot("p1", "Trend", chart)
    return rep

res = jasp.testing.run(_check, ds, {}, tmp_path=work / "run")
assert res.output_column("out_cat").dtype.categories.to_list() == lvls_257
assert res.output_dataset("out_ds").height == 2
assert jasp.results._write_arrow_sidecar(df, output_dir=work, prefix="sc").endswith(".arrow")

blob, codec = jasp.encode_value(df)
assert codec == "polars_arrow_lz4"
assert jasp.decode_value(blob).height == 2

assert "pyarrow" not in sys.modules
try:
    import pyarrow  # noqa: F401
    raise AssertionError("pyarrow import should have been blocked")
except ModuleNotFoundError:
    pass
print("ZERO_PYARROW_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-pyarrow subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_PYARROW_OK" in proc.stdout
