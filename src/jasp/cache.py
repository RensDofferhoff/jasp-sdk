"""Content-Addressed Storage (CAS) and transparent tiered serialization codecs for @jasp.step."""

from __future__ import annotations

import importlib
import io
import os
import pickle
import sys
import tempfile
import threading
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import blake3
import msgspec
import numpy as np
import polars as pl
import zstandard as zstd
from pydantic import BaseModel

from .data import Dataset, DatasetView

# Wire format magic + codec tags for CAS blobs.
_MAGIC = b"JCAS1"
_TAG_SKIP_TOMBSTONE = 0
_TAG_POLARS_ARROW = 1
_TAG_LEGACY_PYARROW_ARROW = 2  # retired when pyarrow was removed
_TAG_NUMPY_NPY = 3
_TAG_PYDANTIC_MSGPACK = 4
_TAG_MSGPACK = 5
_TAG_PICKLE5_ZSTD = 6
_TAG_POLARS_SERIES = 7

_SKIP_TOMBSTONE_PREFIX = _MAGIC + bytes([_TAG_SKIP_TOMBSTONE])
_EXT_DECIMAL = 1

_ZSTD_COMPRESSOR = zstd.ZstdCompressor(level=3)
_ZSTD_BULK_COMPRESSOR = zstd.ZstdCompressor(level=1)
_ZSTD_FAST_COMPRESSOR = zstd.ZstdCompressor(level=-3)
_ZSTD_DECOMPRESSOR = zstd.ZstdDecompressor()


def make_skip_tombstone(reason: str) -> bytes:
    """Create a tiny disk-only CAS skip marker (`reason`: `'E'` slow encode, `'L'` too large)."""
    return _SKIP_TOMBSTONE_PREFIX + reason.encode("ascii")


def skip_tombstone_reason(blob: bytes) -> str | None:
    """Return skip reason (`'E'` / `'L'`) if `blob` is a CAS skip tombstone, else `None`."""
    if blob.startswith(_SKIP_TOMBSTONE_PREFIX):
        return blob[len(_SKIP_TOMBSTONE_PREFIX) :].decode("ascii", errors="replace") or "E"
    return None

_PRIMITIVE_TYPES = (type(None), bool, int, float, str, bytes)
_MSGPACK_EXACT_SCALARS = frozenset({type(None), bool, int, float, str, bytes, Decimal})
_MSGPACK_EXACT_SCALARS_AND_CONTAINERS = _MSGPACK_EXACT_SCALARS | frozenset({list, dict})
_STR_ONLY = frozenset({str})


def _is_msgpack_pure(obj: Any, _depth: int = 0) -> bool:
    """C-speed exact-type purity check for lossless/collision-free msgpack fast paths."""
    t = type(obj)
    if t in _MSGPACK_EXACT_SCALARS:
        return True
    if _depth >= 4:
        return False
    if t is list:
        elem_types = set(map(type, obj))
        if elem_types <= _MSGPACK_EXACT_SCALARS:
            return True
        if not (elem_types <= _MSGPACK_EXACT_SCALARS_AND_CONTAINERS):
            return False
        next_depth = _depth + 1
        return all(
            _is_msgpack_pure(x, next_depth)
            for x in obj
            if type(x) is list or type(x) is dict
        )
    if t is dict:
        if not (set(map(type, obj.keys())) <= _STR_ONLY):
            return False
        val_types = set(map(type, obj.values()))
        if val_types <= _MSGPACK_EXACT_SCALARS:
            return True
        if not (val_types <= _MSGPACK_EXACT_SCALARS_AND_CONTAINERS):
            return False
        next_depth = _depth + 1
        return all(
            _is_msgpack_pure(v, next_depth)
            for v in obj.values()
            if type(v) is list or type(v) is dict
        )
    return False


def _decimal_to_ext(obj: Decimal) -> msgspec.msgpack.Ext:
    return msgspec.msgpack.Ext(_EXT_DECIMAL, str(obj).encode("ascii"))


def _msgpack_dec_hook(code: int, data: memoryview) -> Any:
    if code == _EXT_DECIMAL:
        return Decimal(bytes(data).decode("ascii"))
    raise NotImplementedError(f"Unsupported msgpack ext code: {code}")


# Thread-local Encoder/Decoder instances preserve exact Decimal scale/type via Ext(1)
# (msgspec's default encodes Decimal as a plain str without calling enc_hook).
_MSGPACK_TLS = threading.local()


def _get_msgpack_codecs() -> tuple[
    msgspec.msgpack.Encoder,
    msgspec.msgpack.Encoder,
    msgspec.msgpack.Decoder[Any],
]:
    codecs = getattr(_MSGPACK_TLS, "codecs", None)
    if codecs is None:
        codecs = (
            msgspec.msgpack.Encoder(decimal_format=_decimal_to_ext),
            msgspec.msgpack.Encoder(decimal_format=_decimal_to_ext, order="deterministic"),
            msgspec.msgpack.Decoder(ext_hook=_msgpack_dec_hook),
        )
        _MSGPACK_TLS.codecs = codecs
    return codecs


@runtime_checkable
class StepCache(Protocol):
    """Pluggable content-addressed store for @jasp.step blobs."""

    def has(self, key: str) -> bool: ...
    def get(self, key: str) -> bytes | None: ...
    def put(self, key: str, blob: bytes) -> None: ...


DEFAULT_MAX_CAS_BYTES: int = 512 * 1024 * 1024  # 512 MiB per-analysis LRU cap


class LocalDiskCas:
    """Per-analysis local disk CAS (`<root>/<key>`) with atomic writes, OS page-cache reads,
    and mtime-based LRU eviction bounded by `max_total_bytes`."""

    def __init__(
        self,
        root: str | Path,
        *,
        max_total_bytes: int | None = DEFAULT_MAX_CAS_BYTES,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_total_bytes = max_total_bytes

    def _path_for(self, key: str) -> Path:
        # Flat hex key; keep simple and fast on all OSes (including Windows MAX_PATH).
        return self.root / key

    def has(self, key: str) -> bool:
        return self._path_for(key).is_file()

    def get(self, key: str) -> bytes | None:
        p = self._path_for(key)
        if not p.is_file():
            return None
        data = p.read_bytes()
        # Mark entry as recently used for LRU eviction (best-effort; read-only FS safe).
        try:
            os.utime(p, None)
        except OSError:
            pass
        return data

    def put(self, key: str, blob: bytes) -> None:
        target = self._path_for(key)
        if target.exists():
            allow_overwrite = False
            if skip_tombstone_reason(blob) is None:
                try:
                    st = target.stat()
                    if st.st_size <= 8:
                        existing = target.read_bytes()
                        if skip_tombstone_reason(existing) is not None:
                            allow_overwrite = True
                except OSError:
                    pass
            if not allow_overwrite:
                try:
                    os.utime(target, None)
                except OSError:
                    pass
                return  # Content-addressed: immutable once written (except upgrading skip tombstones).
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(self.root))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(blob)
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        self._evict_if_needed(keep=target.name)

    def _evict_if_needed(self, *, keep: str) -> None:
        limit = self.max_total_bytes
        if limit is None or limit <= 0:
            return
        entries: list[tuple[int, str, int, Path]] = []
        total = 0
        try:
            with os.scandir(self.root) as it:
                for entry in it:
                    if entry.name.startswith(".tmp-") or not entry.is_file():
                        continue
                    try:
                        st = entry.stat()
                    except OSError:
                        continue
                    total += st.st_size
                    if entry.name != keep:
                        entries.append((st.st_mtime_ns, entry.name, st.st_size, Path(entry.path)))
        except OSError:
            return
        if total <= limit:
            return
        # Evict oldest-accessed entries first until back under budget.
        entries.sort(key=lambda item: (item[0], item[1]))
        for _mtime, _name, size, path in entries:
            if total <= limit:
                break
            try:
                path.unlink()
                total -= size
            except OSError:
                pass


def _encode_pydantic_payload(model: BaseModel) -> bytes:
    """Serialize a Pydantic model to MessagePack, preserving IEEE NaN/Inf via python mode."""
    cls = type(model)
    enc, _, _ = _get_msgpack_codecs()
    try:
        return enc.encode(
            [cls.__module__, cls.__qualname__, model.model_dump(mode="python")]
        )
    except TypeError:
        # Fallback for rich Python types (e.g. Path, UUID, Enum) that need JSON-mode coercion.
        return enc.encode(
            [cls.__module__, cls.__qualname__, model.model_dump(mode="json")]
        )


def encode_value(value: Any) -> tuple[bytes, str]:
    """Encode a step output using the fastest safe codec. Returns `(blob, codec_name)`."""
    if isinstance(value, pl.DataFrame):
        buf = io.BytesIO()
        value.write_ipc(buf, compression="lz4")
        return _MAGIC + bytes([_TAG_POLARS_ARROW]) + buf.getvalue(), "polars_arrow_lz4"

    if isinstance(value, pl.Series) and value.dtype != pl.Object:
        buf = io.BytesIO()
        pl.DataFrame({value.name: value}).write_ipc(buf, compression="lz4")
        return _MAGIC + bytes([_TAG_POLARS_SERIES]) + buf.getvalue(), "polars_series_arrow_lz4"

    if isinstance(value, np.ndarray) and value.dtype != object:
        buf = io.BytesIO()
        np.save(buf, value, allow_pickle=False)
        raw = buf.getvalue()
        payload = _ZSTD_FAST_COMPRESSOR.compress(raw) if len(raw) > 4096 else raw
        flag = b"\x01" if len(raw) > 4096 else b"\x00"
        return _MAGIC + bytes([_TAG_NUMPY_NPY]) + flag + payload, "numpy_npy"

    if isinstance(value, BaseModel):
        try:
            header = _encode_pydantic_payload(value)
            compressed = _ZSTD_COMPRESSOR.compress(header)
            return _MAGIC + bytes([_TAG_PYDANTIC_MSGPACK]) + compressed, "pydantic_msgpack_zstd"
        except OverflowError:
            pass

    if _is_msgpack_pure(value):
        enc, _, _ = _get_msgpack_codecs()
        try:
            raw = enc.encode(value)
            if len(raw) > 512:
                comp = _ZSTD_BULK_COMPRESSOR if len(raw) > 65536 else _ZSTD_COMPRESSOR
                compressed = comp.compress(raw)
                flag = b"\x01"
            else:
                compressed = raw
                flag = b"\x00"
            return _MAGIC + bytes([_TAG_MSGPACK]) + flag + compressed, "msgpack"
        except (TypeError, OverflowError):
            pass

    # Fallback: pickle protocol 5 + zstd (Python's equivalent of R's qs2).
    raw = pickle.dumps(value, protocol=5)
    comp = _ZSTD_BULK_COMPRESSOR if len(raw) > 65536 else _ZSTD_COMPRESSOR
    compressed = comp.compress(raw)
    return _MAGIC + bytes([_TAG_PICKLE5_ZSTD]) + compressed, "pickle5_zstd"


def decode_value(blob: bytes) -> Any:
    """Decode a CAS blob produced by `encode_value`."""
    if len(blob) < len(_MAGIC) + 1 or not blob.startswith(_MAGIC):
        raise ValueError("Invalid JASP CAS blob header")

    tag = blob[len(_MAGIC)]
    body = blob[len(_MAGIC) + 1 :]

    if tag == _TAG_SKIP_TOMBSTONE:
        raise ValueError("Cannot decode CAS skip tombstone")

    if tag == _TAG_POLARS_ARROW:
        return pl.read_ipc(io.BytesIO(body))

    if tag == _TAG_POLARS_SERIES:
        return pl.read_ipc(io.BytesIO(body)).to_series(0)

    if tag == _TAG_LEGACY_PYARROW_ARROW:
        raise ValueError("Legacy PyArrow CAS blob codec is no longer supported (pyarrow was removed)")

    if tag == _TAG_NUMPY_NPY:
        compressed = body[0] == 1
        raw = _ZSTD_DECOMPRESSOR.decompress(body[1:]) if compressed else body[1:]
        return np.load(io.BytesIO(raw), allow_pickle=False)

    if tag == _TAG_PYDANTIC_MSGPACK:
        raw = _ZSTD_DECOMPRESSOR.decompress(body)
        _, _, dec = _get_msgpack_codecs()
        mod_name, qualname, data = dec.decode(raw)
        mod = importlib.import_module(mod_name)
        cls: Any = mod
        for attr in qualname.split("."):
            cls = getattr(cls, attr)
        return cls.model_validate(data)

    if tag == _TAG_MSGPACK:
        compressed = body[0] == 1
        raw = _ZSTD_DECOMPRESSOR.decompress(body[1:]) if compressed else body[1:]
        _, _, dec = _get_msgpack_codecs()
        return dec.decode(raw)

    if tag == _TAG_PICKLE5_ZSTD:
        raw = _ZSTD_DECOMPRESSOR.decompress(body)
        return pickle.loads(raw)

    raise ValueError(f"Unknown JASP CAS codec tag: {tag}")


def _update_arg_hash(
    h: blake3.blake3,
    obj: Any,
    value_keys: dict[int, tuple[Any, str]],
) -> None:
    """Deterministically feed an argument into a BLAKE3 hasher."""
    # Upstream @jasp.step output propagation: O(1) DAG edge!
    tracked = value_keys.get(id(obj))
    if tracked is not None and tracked[0] is obj:
        h.update(b"STEP_REF:")
        h.update(tracked[1].encode("ascii"))
        h.update(b"\x00")
        return

    if isinstance(obj, (Dataset, DatasetView)):
        h.update(b"DATA:")
        h.update(obj.fingerprint.encode("ascii"))
        h.update(b"\x00")
        return

    if isinstance(obj, BaseModel):
        h.update(b"MODEL:")
        h.update(_encode_pydantic_payload(obj))
        h.update(b"\x00")
        return

    if isinstance(obj, Decimal):
        h.update(b"DEC:")
        h.update(str(obj).encode("ascii"))
        h.update(b"\x00")
        return

    if isinstance(obj, _PRIMITIVE_TYPES):
        h.update(f"PRIM:{type(obj).__name__}:".encode("ascii"))
        try:
            h.update(msgspec.msgpack.encode(obj))
        except OverflowError:
            # Handle arbitrary-width integers (e.g. int128) outside msgpack's 64-bit range.
            byte_len = (obj.bit_length() + 8) // 8
            h.update(b"BIGINT:")
            h.update(obj.to_bytes(byte_len, "little", signed=True))
        h.update(b"\x00")
        return

    if isinstance(obj, (list, dict)):
        is_list = isinstance(obj, list)
        children = obj if is_list else obj.values()
        has_direct_step_ref = (
            bool(value_keys)
            and len(obj) <= 64
            and any(
                (t := value_keys.get(id(c))) is not None and t[0] is c
                for c in children
            )
        )
        if not has_direct_step_ref and _is_msgpack_pure(obj):
            _, det_enc, _ = _get_msgpack_codecs()
            try:
                raw_mp = det_enc.encode(obj)
                h.update(b"MP_LIST:" if is_list else b"MP_DICT:")
                h.update(raw_mp)
                h.update(b"\x00")
                return
            except OverflowError:
                if is_list and all(type(x) is int for x in obj):
                    h.update(b"BIGINT_LIST:")
                    h.update(pickle.dumps(obj, protocol=5))
                    h.update(b"\x00")
                    return
            except TypeError:
                pass

    if isinstance(obj, (list, tuple)):
        h.update(f"SEQ:{type(obj).__name__}:{len(obj)}[".encode("ascii"))
        for item in obj:
            _update_arg_hash(h, item, value_keys)
        h.update(b"]")
        return

    if isinstance(obj, dict):
        h.update(f"DICT:{len(obj)}{{".encode("ascii"))
        for k in sorted(obj.keys(), key=str):
            _update_arg_hash(h, k, value_keys)
            h.update(b"=")
            _update_arg_hash(h, obj[k], value_keys)
        h.update(b"}")
        return

    if isinstance(obj, np.ndarray) and obj.dtype != object:
        h.update(f"NP:{obj.dtype.str}:{obj.shape}:".encode("ascii"))
        h.update(np.ascontiguousarray(obj).view(np.uint8).data)
        h.update(b"\x00")
        return

    if isinstance(obj, pl.DataFrame):
        buf = io.BytesIO()
        obj.write_ipc(buf, compression="uncompressed")
        h.update(b"PL:")
        h.update(buf.getvalue())
        h.update(b"\x00")
        return

    if isinstance(obj, pl.Series) and obj.dtype != pl.Object:
        buf = io.BytesIO()
        pl.DataFrame({obj.name: obj}).write_ipc(buf, compression="uncompressed")
        h.update(b"PLS:")
        h.update(buf.getvalue())
        h.update(b"\x00")
        return

    # Opaque fallback
    h.update(b"PKL:")
    h.update(pickle.dumps(obj, protocol=5))
    h.update(b"\x00")


def hash_step_key(
    module: str,
    qualname: str,
    version: int,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    value_keys: dict[int, tuple[Any, str]],
) -> str:
    """Compute a deterministic BLAKE3 hex key for a @jasp.step invocation."""
    h = blake3.blake3()
    py_minor = f"{sys.version_info.major}.{sys.version_info.minor}"
    h.update(f"jasp-step-v1\x00{py_minor}\x00{module}.{qualname}\x00v{version}\x00".encode("utf-8"))
    h.update(b"ARGS[")
    for a in args:
        _update_arg_hash(h, a, value_keys)
    h.update(b"]KWARGS{")
    for k in sorted(kwargs.keys()):
        h.update(k.encode("utf-8"))
        h.update(b"=")
        _update_arg_hash(h, kwargs[k], value_keys)
    h.update(b"}")
    return h.hexdigest()
