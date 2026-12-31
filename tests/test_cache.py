"""Unit tests for CAS serialization codecs and deterministic BLAKE3 hashing."""

from __future__ import annotations

import dataclasses
import datetime
import enum
import math
import time
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from pydantic import BaseModel

from jasp.cache import decode_value, encode_value, hash_step_key
from jasp.data import Dataset


class _SampleModel(BaseModel):
    label: str
    value: float
    amount: Decimal | None = None


@dataclasses.dataclass(frozen=True)
class _SpecA:
    x: int


@dataclasses.dataclass(frozen=True)
class _SpecB:
    x: int


class _Color(enum.Enum):
    RED = "red"


def _key(arg: Any, value_keys: dict[int, tuple[Any, str]] | None = None) -> str:
    return hash_step_key("m", "f", 1, (arg,), {}, value_keys or {})


def test_heterogeneous_and_nested_lists_roundtrip_and_hash(tmp_path: Path) -> None:
    ds = Dataset.from_polars(pl.DataFrame({"x": [1.0, 2.0, 3.0]}), tmp_path / "ds1.arrow", dataset_id="ds1")
    arr_a = np.array([1.0, 2.0], dtype=np.float64)
    arr_b = np.array([1.0, 3.0], dtype=np.float64)
    model_a = _SampleModel(label="a", value=1.5)
    model_b = _SampleModel(label="a", value=2.5)

    hetero = [1, "two", 3.0, True, None, {"k": [b"raw", Decimal("4.50")]}]
    blob, codec = encode_value(hetero)
    assert codec == "msgpack"
    assert decode_value(blob) == hetero

    # Buried non-msgpack objects must fall back safely for both encode_value and hashing.
    nested_a = {"outer": [[arr_a, model_a, ds.select(["x"])]]}
    nested_b = {"outer": [[arr_b, model_a, ds.select(["x"])]]}
    nested_c = {"outer": [[arr_a, model_b, ds.select(["x"])]]}
    assert _key(nested_a) != _key(nested_b)
    assert _key(nested_a) != _key(nested_c)
    assert _key(nested_a) == _key({"outer": [[arr_a.copy(), model_a, ds.select(["x"])]]})

    blob_arr, codec_arr = encode_value({"arr": [arr_a]})
    assert codec_arr == "pickle5_zstd"
    decoded_arr = decode_value(blob_arr)
    assert np.array_equal(decoded_arr["arr"][0], arr_a)


def test_type_distinctions_dict_order_and_nan() -> None:
    assert _key(1) != _key(True)
    assert _key(1) != _key(1.0)
    assert _key([1]) != _key([True])
    assert _key([1]) != _key([1.0])
    assert _key((1, 2)) != _key([1, 2])

    assert _key({"b": 1, "a": 2}) == _key({"a": 2, "b": 1})
    assert _key({"b": 1, "a": [2, {"y": 4, "x": 3}]}) == _key({"a": [2, {"x": 3, "y": 4}], "b": 1})
    assert _key({"x": 1}) != _key([{"x": 1}])

    k_nan_1 = _key({"v": float("nan")})
    k_nan_2 = _key({"v": math.nan})
    assert k_nan_1 == k_nan_2
    assert k_nan_1 != _key({"v": 0.0})

    # Non-string dict keys fall back cleanly from deterministic msgpack sort.
    assert _key({1: "a"}) != _key({"1": "a"})


def test_decimal128_precision_scale_and_roundtrip() -> None:
    d_38 = Decimal("123456789012345678901234567890123456.78")
    blob, codec = encode_value(d_38)
    assert codec == "msgpack"
    decoded = decode_value(blob)
    assert isinstance(decoded, Decimal)
    assert decoded == d_38
    assert str(decoded) == str(d_38)

    # Preserve decimal scale distinction in both hashing and msgpack round-trip.
    assert _key(Decimal("1.00")) != _key(Decimal("1.0"))
    assert _key([Decimal("1.00")]) != _key([Decimal("1.0")])
    assert _key([Decimal("1.0")]) != _key(["1.0"])

    # Pydantic model containing Decimal preserves exact Decimal across encode/decode.
    m = _SampleModel(label="amt", value=1.0, amount=d_38)
    m_blob, m_codec = encode_value(m)
    assert m_codec == "pydantic_msgpack_zstd"
    m_dec = decode_value(m_blob)
    assert m_dec == m
    assert isinstance(m_dec.amount, Decimal)
    assert m_dec.amount == d_38

    # 10k list[Decimal] round-trips and hashes identically.
    dec_list = [Decimal(f"{i}.05") for i in range(10_000)]
    dl_blob, dl_codec = encode_value(dec_list)
    assert dl_codec == "msgpack"
    assert decode_value(dl_blob) == dec_list
    assert _key(dec_list) == _key(list(dec_list))

    # Polars DataFrame and Series with Decimal(38, 2).
    s = pl.Series("price", [d_38, Decimal("-0.01"), None], dtype=pl.Decimal(38, 2))
    s_blob, s_codec = encode_value(s)
    assert s_codec == "polars_series_arrow_lz4"
    s_dec = decode_value(s_blob)
    assert isinstance(s_dec, pl.Series)
    assert s_dec.dtype == pl.Decimal(38, 2)
    assert s_dec.name == "price"
    assert s_dec.equals(s, null_equal=True)
    assert _key(s) == _key(s.clone())
    assert _key(s) != _key(pl.Series("price", [d_38, Decimal("-0.02"), None], dtype=pl.Decimal(38, 2)))

    df = pl.DataFrame({"price": s})
    df_blob, df_codec = encode_value(df)
    assert df_codec == "polars_arrow_lz4"
    assert decode_value(df_blob).equals(df, null_equal=True)
    assert _key(df) == _key(df.clone())


def test_int128_scalar_and_list_safety() -> None:
    big_pos = (1 << 100) + 12345
    big_neg = -(1 << 100) - 99
    assert _key(big_pos) != _key(big_pos + 1)
    assert _key(big_neg) != _key(big_pos)
    assert _key(1 << 64) != _key((1 << 64) - 1)
    assert _key(-(1 << 63) - 1) != _key(-(1 << 63))

    # encode_value falls back cleanly to pickle5_zstd on OverflowError.
    blob, codec = encode_value(big_pos)
    assert codec == "pickle5_zstd"
    assert decode_value(blob) == big_pos

    big_list = [(1 << 100) + i for i in range(10_000)]
    bl_blob, bl_codec = encode_value(big_list)
    assert bl_codec == "pickle5_zstd"
    assert decode_value(bl_blob) == big_list
    assert _key(big_list) == _key(list(big_list))
    assert _key(big_list) != _key(big_list[:-1] + [big_list[-1] + 1])

    # Mixed int128 + non-int list falls through to recursive walk safely.
    mixed = [big_pos, "x", Decimal("1.00")]
    assert _key(mixed) != _key([big_pos, "x", Decimal("1.0")])


def test_step_ref_shortcut_in_small_containers() -> None:
    child = {"heavy": [1, 2, 3]}
    value_keys = {id(child): (child, "deadbeef" * 8)}

    # Wrapping a tracked child inside a small list or dict must hit STEP_REF
    # rather than hashing the child's contents.
    child_copy = {"heavy": [1, 2, 3]}
    assert _key({"fit": child}, value_keys) != _key({"fit": child_copy}, value_keys)
    assert _key([child], value_keys) != _key([child_copy], value_keys)

    # Different tracked key produces a different hash even with equal contents.
    vk2 = {id(child): (child, "cafebabe" * 8)}
    assert _key({"fit": child}, value_keys) != _key({"fit": child}, vk2)


def test_hash_speed_large_nested_floats_and_strings() -> None:
    nested_floats = [[float(i + j) * 0.125 for j in range(300)] for i in range(3_000)]
    t0 = time.perf_counter()
    k1 = _key(nested_floats)
    dt_floats_ms = (time.perf_counter() - t0) * 1000.0
    assert k1
    assert dt_floats_ms < 50.0, f"900k nested floats hashing took {dt_floats_ms:.1f} ms"

    str_dict = {f"c{c}": [f"val_{i}" for i in range(10_000)] for c in range(3)}
    t1 = time.perf_counter()
    k2 = _key(str_dict)
    dt_strs_ms = (time.perf_counter() - t1) * 1000.0
    assert k2
    assert dt_strs_ms < 50.0, f"3x10k string dict hashing took {dt_strs_ms:.1f} ms"


def test_non_msgpack_exact_types_lossless_roundtrip_and_no_hash_collision() -> None:
    uid = uuid.UUID("12345678-1234-5678-1234-567812345678")
    d = datetime.date(2025, 1, 1)
    dt = datetime.datetime(2025, 1, 1, 12, 30, 0)
    tm = datetime.time(12, 30, 0)

    cases: list[tuple[Any, Any]] = [
        ({"s": {1, 2}}, {"s": [1, 2]}),
        ({"fs": frozenset({1, 2})}, {"fs": [1, 2]}),
        ({"d": d}, {"d": d.isoformat()}),
        ({"dt": dt}, {"dt": dt.isoformat()}),
        ({"tm": tm}, {"tm": tm.isoformat()}),
        ([_SpecA(x=1)], [_SpecB(x=1)]),
        ({"spec": _SpecA(x=1)}, {"spec": {"x": 1}}),
        ({"e": _Color.RED}, {"e": "red"}),
        ({"u": uid}, {"u": str(uid)}),
        ([(1, 2)], [[1, 2]]),
        ({"pair": (1, 2)}, {"pair": [1, 2]}),
    ]
    for obj, rival in cases:
        blob, codec = encode_value(obj)
        assert codec == "pickle5_zstd", f"Expected pickle5_zstd for {obj!r}, got {codec}"
        decoded = decode_value(blob)
        assert decoded == obj
        assert type(decoded) is type(obj)
        if isinstance(obj, dict):
            k = next(iter(obj))
            assert type(decoded[k]) is type(obj[k])
        elif isinstance(obj, list):
            assert type(decoded[0]) is type(obj[0])
        assert _key(obj) != _key(rival), f"Hash collision between {obj!r} and {rival!r}"

    # Verify set vs frozenset also remain distinct
    assert _key({"s": {1, 2}}) != _key({"s": frozenset({1, 2})})


def test_default_cas_caps_and_numpy_fast_zstd_roundtrip() -> None:
    from jasp.cache import DEFAULT_MAX_CAS_BYTES
    from jasp.runtime import DEFAULT_MAX_CACHE_BYTES

    assert DEFAULT_MAX_CAS_BYTES == 512 * 1024 * 1024
    assert DEFAULT_MAX_CACHE_BYTES == 128 * 1024 * 1024

    rng = np.random.default_rng(7)
    base = rng.standard_normal((200, 100))
    zeros = base.copy()
    zeros[rng.random(zeros.shape) < 0.7] = 0.0
    nans = base.copy()
    nans[rng.random(nans.shape) < 0.5] = np.nan

    for arr in (base, zeros, nans):
        blob, codec = encode_value(arr)
        assert codec == "numpy_npy"
        decoded = decode_value(blob)
        assert decoded.dtype == arr.dtype
        assert decoded.shape == arr.shape
        assert np.array_equal(decoded, arr, equal_nan=True)


def test_disk_only_skip_tombstones_across_fresh_cas_instances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jasp
    import jasp.runtime as jasp_runtime
    from jasp.cache import LocalDiskCas, make_skip_tombstone, skip_tombstone_reason

    cas_dir = tmp_path / "cas_tomb"

    # Direct tombstone helpers + decode guard + atomic replacement by real blob
    tomb_e = make_skip_tombstone("E")
    assert tomb_e == b"JCAS1\x00E"
    assert skip_tombstone_reason(tomb_e) == "E"
    with pytest.raises(ValueError, match="tombstone"):
        decode_value(tomb_e)

    cas_rep = LocalDiskCas(tmp_path / "cas_rep")
    key_rep = "a" * 64
    cas_rep.put(key_rep, tomb_e)
    assert skip_tombstone_reason(cas_rep.get(key_rep) or b"") == "E"
    real_blob, _ = encode_value({"ok": 123})
    cas_rep.put(key_rep, real_blob)
    assert decode_value(cas_rep.get(key_rep) or b"") == {"ok": 123}

    # 1. Slow-encode post-gate persists JCAS1\x00E and fresh LocalDiskCas skips re-encoding
    enc_calls = 0
    real_encode = jasp_runtime.encode_value

    def slow_encode(val: Any) -> tuple[bytes, str]:
        nonlocal enc_calls
        enc_calls += 1
        time.sleep(0.03)
        return real_encode(val)

    monkeypatch.setattr(jasp_runtime, "encode_value", slow_encode)

    @jasp.step(cache="auto")
    def slow_enc_step(x: int) -> dict[str, int]:
        time.sleep(0.02)
        return {"x": x}

    @jasp.analysis("SlowEncDemo")
    def slow_enc_analysis(data: jasp.Dataset, opts: dict[str, Any]) -> jasp.Report:
        _ = slow_enc_step(opts["x"])
        return jasp.Report()

    ds = Dataset.from_polars(pl.DataFrame({"a": [1.0]}), tmp_path / "d1.arrow")

    out1 = jasp.run_analysis(slow_enc_analysis, ds, {"x": 1}, cache=LocalDiskCas(cas_dir), cas_threshold_ms=15.0)
    assert out1.stats.misses_skipped_slow_encode == 1
    assert out1.stats.misses_persisted == 0
    assert enc_calls == 1
    tomb_files = list(cas_dir.iterdir())
    assert len(tomb_files) == 1
    assert tomb_files[0].read_bytes() == b"JCAS1\x00E"

    # Simulate a brand-new worker process with a fresh LocalDiskCas pointing at the same directory
    out2 = jasp.run_analysis(slow_enc_analysis, ds, {"x": 1}, cache=LocalDiskCas(cas_dir), cas_threshold_ms=15.0)
    assert out2.stats.misses_skipped_slow_encode == 1
    assert out2.stats.hits == 0
    assert enc_calls == 1

    # 2. Too-large post-gate persists JCAS1\x00L and fresh LocalDiskCas skips re-encoding
    enc_calls_large = 0

    def counting_encode(val: Any) -> tuple[bytes, str]:
        nonlocal enc_calls_large
        enc_calls_large += 1
        return real_encode(val)

    monkeypatch.setattr(jasp_runtime, "encode_value", counting_encode)

    @jasp.step(cache="auto", max_cache_bytes=256)
    def large_step(x: int) -> np.ndarray:
        time.sleep(0.02)
        return np.arange(500, dtype=np.float64) + x

    @jasp.analysis("LargeDemo")
    def large_analysis(data: jasp.Dataset, opts: dict[str, Any]) -> jasp.Report:
        _ = large_step(opts["x"])
        return jasp.Report()

    cas_large_dir = tmp_path / "cas_large"
    l1 = jasp.run_analysis(large_analysis, ds, {"x": 2}, cache=LocalDiskCas(cas_large_dir), cas_threshold_ms=15.0)
    assert l1.stats.misses_skipped_large == 1
    assert enc_calls_large == 1
    l_files = list(cas_large_dir.iterdir())
    assert len(l_files) == 1
    assert l_files[0].read_bytes() == b"JCAS1\x00L"

    l2 = jasp.run_analysis(large_analysis, ds, {"x": 2}, cache=LocalDiskCas(cas_large_dir), cas_threshold_ms=15.0)
    assert l2.stats.misses_skipped_large == 1
    assert enc_calls_large == 1
