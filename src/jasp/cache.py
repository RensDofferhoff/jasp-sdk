"""Content-Addressed Storage (CAS) and transparent tiered serialization codecs for @jasp.step."""

from __future__ import annotations

import importlib
import io
import os
import pickle
import sys
import tempfile
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import blake3
import msgspec
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import zstandard as zstd
from pydantic import BaseModel

from .data import Dataset, DatasetView

# Wire format magic + codec tags for CAS blobs.
_MAGIC = b"JCAS1"
_TAG_POLARS_ARROW = 1
_TAG_PYARROW_ARROW = 2
_TAG_NUMPY_NPY = 3
_TAG_PYDANTIC_MSGPACK = 4
_TAG_MSGPACK = 5
_TAG_PICKLE5_ZSTD = 6

_ZSTD_COMPRESSOR = zstd.ZstdCompressor(level=3)
_ZSTD_DECOMPRESSOR = zstd.ZstdDecompressor()

_PRIMITIVE_TYPES = (type(None), bool, int, float, str, bytes)


@runtime_checkable
class StepCache(Protocol):
    """Pluggable content-addressed store for @jasp.step blobs."""

    def has(self, key: str) -> bool: ...
    def get(self, key: str) -> bytes | None: ...
    def put(self, key: str, blob: bytes) -> None: ...


DEFAULT_MAX_CAS_BYTES: int = 256 * 1024 * 1024  # 256 MiB per-analysis LRU cap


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
            try:
                os.utime(target, None)
            except OSError:
                pass
            return  # Content-addressed: immutable once written.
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


def _is_msgpack_native(obj: Any) -> bool:
    if isinstance(obj, _PRIMITIVE_TYPES):
        return True
    if isinstance(obj, (list, tuple)):
        return all(_is_msgpack_native(x) for x in obj)
    if isinstance(obj, dict):
        return all(isinstance(k, str) and _is_msgpack_native(v) for k, v in obj.items())
    return False


def _encode_pydantic_payload(model: BaseModel) -> bytes:
    """Serialize a Pydantic model to MessagePack, preserving IEEE NaN/Inf via python mode."""
    cls = type(model)
    try:
        return msgspec.msgpack.encode(
            [cls.__module__, cls.__qualname__, model.model_dump(mode="python")]
        )
    except TypeError:
        # Fallback for rich Python types (e.g. Path, UUID, Enum) that need JSON-mode coercion.
        return msgspec.msgpack.encode(
            [cls.__module__, cls.__qualname__, model.model_dump(mode="json")]
        )


def encode_value(value: Any) -> tuple[bytes, str]:
    """Encode a step output using the fastest safe codec. Returns `(blob, codec_name)`."""
    if isinstance(value, pl.DataFrame):
        buf = io.BytesIO()
        value.write_ipc(buf, compression="lz4")
        return _MAGIC + bytes([_TAG_POLARS_ARROW]) + buf.getvalue(), "polars_arrow_lz4"

    if isinstance(value, pa.Table):
        buf = io.BytesIO()
        opts = pa_ipc.IpcWriteOptions(compression="lz4")
        with pa_ipc.new_file(buf, value.schema, options=opts) as writer:
            writer.write_table(value)
        return _MAGIC + bytes([_TAG_PYARROW_ARROW]) + buf.getvalue(), "pyarrow_arrow_lz4"

    if isinstance(value, np.ndarray) and value.dtype != object:
        buf = io.BytesIO()
        np.save(buf, value, allow_pickle=False)
        raw = buf.getvalue()
        payload = _ZSTD_COMPRESSOR.compress(raw) if len(raw) > 4096 else raw
        flag = b"\x01" if len(raw) > 4096 else b"\x00"
        return _MAGIC + bytes([_TAG_NUMPY_NPY]) + flag + payload, "numpy_npy"

    if isinstance(value, BaseModel):
        header = _encode_pydantic_payload(value)
        compressed = _ZSTD_COMPRESSOR.compress(header)
        return _MAGIC + bytes([_TAG_PYDANTIC_MSGPACK]) + compressed, "pydantic_msgpack_zstd"

    if _is_msgpack_native(value) and not isinstance(value, tuple):
        raw = msgspec.msgpack.encode(value)
        compressed = _ZSTD_COMPRESSOR.compress(raw) if len(raw) > 512 else raw
        flag = b"\x01" if len(raw) > 512 else b"\x00"
        return _MAGIC + bytes([_TAG_MSGPACK]) + flag + compressed, "msgpack"

    # Fallback: pickle protocol 5 + zstd (Python's equivalent of R's qs2).
    raw = pickle.dumps(value, protocol=5)
    compressed = _ZSTD_COMPRESSOR.compress(raw)
    return _MAGIC + bytes([_TAG_PICKLE5_ZSTD]) + compressed, "pickle5_zstd"


def decode_value(blob: bytes) -> Any:
    """Decode a CAS blob produced by `encode_value`."""
    if len(blob) < len(_MAGIC) + 1 or not blob.startswith(_MAGIC):
        raise ValueError("Invalid JASP CAS blob header")

    tag = blob[len(_MAGIC)]
    body = blob[len(_MAGIC) + 1 :]

    if tag == _TAG_POLARS_ARROW:
        return pl.read_ipc(io.BytesIO(body))

    if tag == _TAG_PYARROW_ARROW:
        with pa_ipc.open_file(pa.py_buffer(body)) as reader:
            return reader.read_all()

    if tag == _TAG_NUMPY_NPY:
        compressed = body[0] == 1
        raw = _ZSTD_DECOMPRESSOR.decompress(body[1:]) if compressed else body[1:]
        return np.load(io.BytesIO(raw), allow_pickle=False)

    if tag == _TAG_PYDANTIC_MSGPACK:
        raw = _ZSTD_DECOMPRESSOR.decompress(body)
        mod_name, qualname, data = msgspec.msgpack.decode(raw)
        mod = importlib.import_module(mod_name)
        cls: Any = mod
        for attr in qualname.split("."):
            cls = getattr(cls, attr)
        return cls.model_validate(data)

    if tag == _TAG_MSGPACK:
        compressed = body[0] == 1
        raw = _ZSTD_DECOMPRESSOR.decompress(body[1:]) if compressed else body[1:]
        return msgspec.msgpack.decode(raw)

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

    if isinstance(obj, _PRIMITIVE_TYPES):
        h.update(f"PRIM:{type(obj).__name__}:".encode("ascii"))
        h.update(msgspec.msgpack.encode(obj))
        h.update(b"\x00")
        return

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
