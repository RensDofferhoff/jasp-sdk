"""Execution runtime: @jasp.analysis, @jasp.step, declarative step limits, progress bars, streaming, and cancellation."""

from __future__ import annotations

import contextvars
import functools
import inspect
import os
import sys
import threading
import time
from collections.abc import Mapping as AbcMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence, TypeVar, get_origin, get_type_hints

import polars as pl
from pydantic import BaseModel, ConfigDict, ModelWrapValidatorHandler, PrivateAttr, model_validator
from pydantic.alias_generators import to_camel

from .cache import (
    StepCache,
    decode_value,
    encode_value,
    hash_step_key,
    make_skip_tombstone,
    skip_tombstone_reason,
)
from .data import Dataset, DatasetView, _RESULT_STRUCTURAL_KEYS, _TOKEN_PREFIX, _compile_token_regex
from .options import (
    ColumnConstraints,
    OptionError,
    OptionValidationError,
    Var,
    Vars,
    validate_column_constraints,
)
from .qml import normalize_qml_options_input
from .results import LimitExceededInfo, Report, ResultDocument

CachePolicy = Literal["auto", "always", "never"]
InputMode = Literal["none", "single", "multi"]
F = TypeVar("F", bound=Callable[..., Any])

# Default size cap for `cache="auto"` blobs (128 MiB). Protects against accidentally caching raw
# dataset slices while comfortably caching typical computed intermediates and MCMC draws.
# `cache="always"` bypasses this cap unless `max_cache_bytes` is explicitly provided.
DEFAULT_MAX_CACHE_BYTES: int = 128 * 1024 * 1024
_UNSET: Any = object()
_PRIMITIVE_TYPES = (type(None), bool, int, float, str, bytes)


class OptionsModel(BaseModel):
    """Base Pydantic model for JASP analysis options.

    Automatically provides:
      - Bidirectional ``snake_case`` <-> QML ``camelCase`` field aliasing,
      - Recursive ``{"$jaspFloat": ...}`` decoding and QML ``{"value": ..., "types": ...}`` unwrapping,
      - Lossless capture of declared QML measurement types via ``.qml_type(field)`` /
        ``.qml_types_for(field)`` (and auto-population of any declared ``<field>_types`` field),
      - Per-field default fallback for cleared ``Qml*`` widget fields,
      - Unknown QML key ignoring (``extra="ignore"``).
    """

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        extra="ignore",
    )

    _qml_types: dict[str, list[Any]] = PrivateAttr(default_factory=dict)

    @model_validator(mode="wrap")
    @classmethod
    def _normalize_qml_wire_input(
        cls,
        data: Any,
        handler: ModelWrapValidatorHandler[Any],
    ) -> Any:
        if not isinstance(data, AbcMapping):
            return handler(data)
        cleaned, qml_types = normalize_qml_options_input(cls, data)
        instance = handler(cleaned)
        if qml_types:
            instance._qml_types = qml_types
        return instance

    def qml_types_for(self, field_name: str) -> list[str]:
        """Return declared QML measurement levels (e.g. `['scale', 'ordinal']`) captured for `field_name`."""
        raw = self._qml_types.get(field_name)
        if raw is None:
            raw = self._qml_types.get(to_camel(field_name))
        if not raw:
            return []
        return [str(x) for x in raw]

    def qml_type(self, field_name: str, default: str | None = None) -> str | None:
        """Return the first declared QML measurement level captured for `field_name`, or `default`."""
        types = self.qml_types_for(field_name)
        return types[0] if types else default

    def qml_type_map(self, field_name: str) -> dict[str, str]:
        """Return `{col_name: qml_type}` pairing a variable/variables field's values with its QML `types`."""
        types = self.qml_types_for(field_name)
        if not types:
            return {}
        val = getattr(self, field_name, None)
        if isinstance(val, str):
            return {val: types[0]} if val and types[0] else {}
        if isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
            return {
                str(v): str(t)
                for v, t in zip(val, types)
                if isinstance(v, str) and v and t
            }
        return {}


class CancelledError(Exception):
    """Raised cooperatively when the orchestrator cancels an in-flight analysis."""


class StepLimitExceeded(Exception):
    """Raised when a `@jasp.step` or `jasp.check_limit` exceeds its configured limit.

    Caught automatically by `with report.optional(node_id):` (rendering an inline warning card
    with a "Run anyway" button in that slot while the rest of the analysis finishes), or at the
    top level by `run_analysis(...)` for required core steps.
    """

    def __init__(
        self,
        *,
        step_id: str,
        title: str,
        metric: str,
        actual: int,
        limit: int,
        overridable: bool = True,
        message: str | None = None,
    ) -> None:
        self.step_id = step_id
        self.title = title
        self.metric = metric
        self.actual = int(actual)
        self.limit = int(limit)
        self.overridable = bool(overridable)
        if message is None:
            self.message = (
                f"{title} was skipped because {self.actual:,} {metric} exceeds "
                f"the recommended limit of {self.limit:,}."
            )
        else:
            self.message = message
        super().__init__(self.message)

    def to_limit_info(self) -> LimitExceededInfo:
        return LimitExceededInfo(
            stepId=self.step_id,
            metric=self.metric,
            actual=self.actual,
            limit=self.limit,
            overridable=self.overridable,
        )


@dataclass
class StepStats:
    hits: int = 0
    misses_persisted: int = 0
    misses_skipped_fast: int = 0
    misses_skipped_large: int = 0
    misses_skipped_slow_encode: int = 0
    misses_never: int = 0
    codecs_used: dict[str, str] = field(default_factory=dict)


@dataclass
class ProgressEvent:
    message: str
    current: float | None = None
    total: float | None = None
    fraction: float | None = None


@dataclass
class RunContext:
    dataset: Dataset | None = None
    datasets: dict[str, Dataset] = field(default_factory=dict)
    cache: StepCache | None = None
    cas_threshold_ms: float = 15.0
    used_keys: list[str] = field(default_factory=list)
    # Keeps references to step outputs during the run so id(val) stays unique for DAG propagation.
    value_keys: dict[int, tuple[Any, str]] = field(default_factory=dict)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    on_progress: Callable[[ProgressEvent], None] | None = None
    on_partial_results: Callable[[ResultDocument], None] | None = None
    partial_min_interval_s: float = 0.25
    _last_partial_emit: float = 0.0
    stats: StepStats = field(default_factory=StepStats)
    limit_overrides: set[str] = field(default_factory=set)
    active_step_id: str | None = None
    active_step_title: str | None = None
    output_dir: Path | None = None

    def record_used_key(self, key: str) -> None:
        if key not in self.used_keys:
            self.used_keys.append(key)


_current_ctx: contextvars.ContextVar[RunContext | None] = contextvars.ContextVar(
    "jasp_run_ctx", default=None
)


def current_context() -> RunContext | None:
    return _current_ctx.get()


def max_threads() -> int:
    """Return the effective maximum worker thread count for parallel kernels.

    Reads ``JASP_MAX_THREADS`` from the environment; if set to a positive integer ``n``,
    returns ``min(n, os.cpu_count() or 1)``. Otherwise returns ``os.cpu_count() or 1``.
    """
    logical = os.cpu_count() or 1
    raw = os.environ.get("JASP_MAX_THREADS", "").strip()
    if raw:
        try:
            n = int(raw)
        except ValueError:
            return logical
        if n >= 1:
            return min(n, logical)
    return logical


def _register_value_keys(
    value_keys: dict[int, tuple[Any, str]], value: Any, key: str
) -> None:
    """Record O(1) DAG provenance keys for a step output and any non-primitive tuple elements.

    Skipping primitive singletons (`int`, `bool`, `None`, `str`, `bytes`, `float`) avoids
    Python interning/small-int aliasing while giving unpacked containers (e.g. `(draws, stats)`)
    instant O(1) cache-key lookup in downstream steps without re-hashing large arrays.
    """
    if not isinstance(value, _PRIMITIVE_TYPES):
        value_keys[id(value)] = (value, key)
    if isinstance(value, tuple):
        for i, elem in enumerate(value):
            if not isinstance(elem, _PRIMITIVE_TYPES):
                value_keys[id(elem)] = (elem, f"{key}[{i}]")


def _merge_token_maps(datasets: Sequence[Dataset]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for ds in datasets:
        if ds.fingerprints.token_to_display:
            for tok, disp in ds.fingerprints.token_to_display.items():
                merged.setdefault(tok, disp)
    return merged


def _decode_text_with_map(text: str, token_map: dict[str, str]) -> str:
    if not text or not token_map or _TOKEN_PREFIX not in text:
        return text
    exact = token_map.get(text)
    if exact is not None:
        return exact
    pattern = _compile_token_regex(token_map)
    if pattern is None:
        return text
    return pattern.sub(lambda m: token_map[m.group(0)], text)


def _decode_tree_with_map(obj: Any, token_map: dict[str, str]) -> Any:
    if not token_map:
        return obj
    pattern = _compile_token_regex(token_map)
    skip_keys = _RESULT_STRUCTURAL_KEYS

    def _walk(val: Any) -> Any:
        t = type(val)
        if t is str:
            if _TOKEN_PREFIX not in val:
                return val
            exact = token_map.get(val)
            if exact is not None:
                return exact
            return pattern.sub(lambda m: token_map[m.group(0)], val) if pattern is not None else val
        if t is dict:
            for k, v in val.items():
                if k in skip_keys:
                    continue
                tv = type(v)
                if tv is int or tv is float or tv is bool or v is None:
                    continue
                nv = _walk(v)
                if nv is not v:
                    val[k] = nv
            return val
        if t is list:
            for i, item in enumerate(val):
                ti = type(item)
                if ti is int or ti is float or ti is bool or item is None:
                    continue
                ni = _walk(item)
                if ni is not item:
                    val[i] = ni
            return val
        if isinstance(val, str):
            return _decode_text_with_map(val, token_map)
        return val

    return _walk(obj)


def decode(text: str) -> str:
    """Decode JASP D11 column tokens in `text` using the active analysis dataset(s)' `token_map`.

    Designed for custom/matplotlib plots or formatted labels inside `@jasp.analysis` / `@jasp.step`.
    Standard tables, Vega-Lite plots, callouts, footnotes, and progress messages are decoded
    automatically at the result boundary. Outside a JASP run context (or for unencoded plain
    datasets), returns `text` unchanged.
    """
    ctx = _current_ctx.get()
    if ctx is None:
        return text
    if ctx.datasets:
        tmap = _merge_token_maps(list(ctx.datasets.values()))
        return _decode_text_with_map(text, tmap)
    if ctx.dataset is None:
        return text
    return ctx.dataset.decode_text(text)


def _decode_document(datasets: Dataset | Sequence[Dataset], doc: ResultDocument) -> ResultDocument:
    """Apply schema-gated D11 token decoding across one or more input datasets."""
    ds_list = [datasets] if isinstance(datasets, Dataset) else list(datasets)
    if len(ds_list) == 1:
        ds = ds_list[0]
        if not ds.fingerprints.token_to_display:
            return doc
        raw = doc.model_dump(mode="python")
        decoded = ds.decode_result_tree(raw, in_place=True)
        return ResultDocument.model_validate(decoded)
    tmap = _merge_token_maps(ds_list)
    if not tmap:
        return doc
    raw = doc.model_dump(mode="python")
    decoded = _decode_tree_with_map(raw, tmap)
    return ResultDocument.model_validate(decoded)


def check_cancelled() -> None:
    """Cooperative cancellation checkpoint (nanosecond atomic flag read in Python)."""
    ctx = _current_ctx.get()
    if ctx is not None and ctx.cancel_event.is_set():
        raise CancelledError("Analysis cancelled by orchestrator")


def check_limit(
    metric: str,
    actual: int,
    limit: int,
    *,
    step_id: str | None = None,
    title: str | None = None,
    overridable: bool = True,
    message: str | None = None,
) -> None:
    """Enforce a soft or hard step complexity limit (e.g. models, comparisons, factor levels).

    If `actual <= limit`, returns immediately. If `overridable=True` and the active `RunContext`
    contains `step_id` (or `"*"`) in `limit_overrides`, returns immediately. Otherwise raises
    `StepLimitExceeded`, which `with report.optional(...)` or `run_analysis(...)` turns into a
    warning card with an optional "Run anyway" button.
    """
    if actual <= limit:
        return
    ctx = _current_ctx.get()
    eff_step_id = step_id or (ctx.active_step_id if ctx is not None else None) or metric
    eff_title = (
        title
        or (ctx.active_step_title if ctx is not None else None)
        or eff_step_id.replace("_", " ").title()
    )
    if overridable and ctx is not None and (
        eff_step_id in ctx.limit_overrides or "*" in ctx.limit_overrides
    ):
        return
    raise StepLimitExceeded(
        step_id=eff_step_id,
        title=eff_title,
        metric=metric,
        actual=actual,
        limit=limit,
        overridable=overridable,
        message=message,
    )


def _inspect_step_shape(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    ctx: RunContext | None,
) -> tuple[int | None, int | None]:
    """Extract `(n_rows, n_cols)` in O(1) from step arguments or the active RunContext dataset."""
    values = (*args, *kwargs.values())
    for val in values:
        if isinstance(val, (DatasetView, Dataset)):
            return val.num_rows, val.num_cols
    for val in values:
        if isinstance(val, pl.DataFrame):
            return val.height, val.width
    if ctx is not None and ctx.dataset is not None:
        return ctx.dataset.num_rows, ctx.dataset.num_cols
    return None, None


def emit_partial_document(doc: ResultDocument, *, force: bool = False) -> None:
    ctx = _current_ctx.get()
    if ctx is None or ctx.on_partial_results is None:
        return
    now = time.monotonic()
    if force or (now - ctx._last_partial_emit) >= ctx.partial_min_interval_s:
        ctx._last_partial_emit = now
        ctx.on_partial_results(doc)


class ProgressBar:
    """Throttled progress reporter that also acts as a cooperative cancellation checkpoint."""

    def __init__(
        self,
        message: str,
        *,
        total: float | None = None,
        min_interval_s: float = 0.2,
    ) -> None:
        self._message = message
        self._total = total
        self._current: float = 0.0
        self._min_interval_s = min_interval_s
        self._last_emit: float = 0.0

    def _emit(self, *, force: bool = False) -> None:
        check_cancelled()
        ctx = _current_ctx.get()
        if ctx is None or ctx.on_progress is None:
            return
        now = time.monotonic()
        if force or (now - self._last_emit) >= self._min_interval_s:
            self._last_emit = now
            frac = (
                min(1.0, max(0.0, self._current / self._total))
                if (self._total is not None and self._total > 0)
                else None
            )
            ctx.on_progress(
                ProgressEvent(
                    message=self._message,
                    current=self._current,
                    total=self._total,
                    fraction=frac,
                )
            )

    def advance(self, delta: float = 1.0, *, message: str | None = None) -> None:
        if message is not None:
            self._message = message
        self._current += delta
        self._emit(force=False)

    def set(self, current: float, *, message: str | None = None) -> None:
        if message is not None:
            self._message = message
        self._current = current
        self._emit(force=False)

    def __enter__(self) -> "ProgressBar":
        self._emit(force=True)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None:
            if self._total is not None:
                self._current = self._total
            self._emit(force=True)


def progress(
    message: str,
    *,
    total: float | None = None,
    min_interval_s: float = 0.2,
) -> ProgressBar:
    return ProgressBar(message, total=total, min_interval_s=min_interval_s)


def step(
    fn: F | None = None,
    *,
    cache: CachePolicy = "auto",
    version: int = 1,
    max_cache_bytes: int | None = _UNSET,
    max_rows: int | None = None,
    max_cols: int | None = None,
    max_cells: int | None = None,
    limit_id: str | None = None,
    title: str | None = None,
    overridable: bool = True,
) -> Any:
    """Decorate a compute step for implicit-DAG CAS caching, opt-in size limits, and cancellation.

    Authoring guidelines
    --------------------
    - Focus `@jasp.step` on **computed results** (statistics, summaries, curves) and
      **long-running intermediates** (e.g. MCMC posterior draws, model fits). Do **not**
      decorate cheap raw data extraction/splitting helpers — raw columns already live in
      the orchestrator's Arrow IPC file, so copying them into CAS duplicates data on disk.
    - Prefer passing a column-projected `jasp.DatasetView` (`data.select([...])`) into
      steps rather than raw NumPy/Polars arrays extracted from the dataset. `DatasetView`
      carries an O(1) column-granular fingerprint and O(1) row/column counts, so cache hits
      and step limits read zero rows from disk.

    Parameters
    ----------
    cache:
        - `"auto"` (default): persist to CAS if execution takes >= `cas_threshold_ms` (15 ms),
          the serialized blob does not exceed `max_cache_bytes` (128 MiB default), and encoding
          takes < execution time (otherwise writes a disk-only skip tombstone).
        - `"always"`: always persist to CAS regardless of runtime or default size cap
          (e.g. seeded stochastic steps / expensive MCMC draws).
        - `"never"`: never serialize/cache; always run inline (e.g. non-serializable handles).
    version:
        Explicit integer bump to invalidate cached outputs when math changes with identical signature.
    max_cache_bytes:
        Optional cap on serialized blob size in bytes. Defaults to `128 MiB` for `cache="auto"`
        and unlimited (`None`) for `cache="always"`. Pass an explicit integer to customize or
        `None` to disable the cap on a `cache="auto"` step.
    max_rows / max_cols / max_cells:
        Opt-in data size limits (default `None` = unlimited). Checked in O(1) against any
        `DatasetView` / `Dataset` / `pl.DataFrame` passed to the step (or the active
        `RunContext.dataset`). When exceeded and not overridden, raises `StepLimitExceeded`.
    limit_id:
        Stable identifier used in `limitOverrides` / `overrideLimits` (defaults to `func.__name__`).
    title:
        Human-friendly step title shown on the warning card when a limit is exceeded.
    overridable:
        Whether the user may bypass this step's limit via "Run anyway" (default `True`).
    """
    if cache not in ("auto", "always", "never"):
        raise ValueError(f"Invalid cache policy '{cache}'; expected 'auto', 'always', or 'never'")

    effective_max_bytes: int | None
    if max_cache_bytes is _UNSET:
        effective_max_bytes = DEFAULT_MAX_CACHE_BYTES if cache == "auto" else None
    else:
        if max_cache_bytes is not None and max_cache_bytes <= 0:
            raise ValueError(f"max_cache_bytes must be positive or None (got {max_cache_bytes!r})")
        effective_max_bytes = max_cache_bytes

    for name, val in (("max_rows", max_rows), ("max_cols", max_cols), ("max_cells", max_cells)):
        if val is not None and val <= 0:
            raise ValueError(f"{name} must be positive or None (got {val!r})")

    has_declarative_limits = (
        max_rows is not None or max_cols is not None or max_cells is not None
    )

    def decorator(func: F) -> F:
        mod_name = func.__module__
        qualname = func.__qualname__
        step_limit_id = limit_id or func.__name__
        step_title = title or func.__name__.replace("_", " ").strip().title()

        def _check_declarative_limits(
            args: tuple[Any, ...], kwargs: dict[str, Any], ctx: RunContext | None
        ) -> None:
            if not has_declarative_limits:
                return
            n_rows, n_cols = _inspect_step_shape(args, kwargs, ctx)
            if max_rows is not None and n_rows is not None:
                check_limit(
                    "rows",
                    n_rows,
                    max_rows,
                    step_id=step_limit_id,
                    title=step_title,
                    overridable=overridable,
                )
            if max_cols is not None and n_cols is not None:
                check_limit(
                    "columns",
                    n_cols,
                    max_cols,
                    step_id=step_limit_id,
                    title=step_title,
                    overridable=overridable,
                )
            if max_cells is not None and n_rows is not None and n_cols is not None:
                check_limit(
                    "cells",
                    n_rows * n_cols,
                    max_cells,
                    step_id=step_limit_id,
                    title=step_title,
                    overridable=overridable,
                )

        def _invoke_with_step_scope(
            ctx: RunContext | None, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> Any:
            if ctx is None:
                return func(*args, **kwargs)
            prev_id = ctx.active_step_id
            prev_title = ctx.active_step_title
            ctx.active_step_id = step_limit_id
            ctx.active_step_title = step_title
            try:
                return func(*args, **kwargs)
            finally:
                ctx.active_step_id = prev_id
                ctx.active_step_title = prev_title

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            check_cancelled()
            ctx = _current_ctx.get()

            _check_declarative_limits(args, kwargs, ctx)

            # Outside a runner context (e.g. bare pytest unit test) or cache="never": run directly.
            if ctx is None or ctx.cache is None or cache == "never":
                if ctx is not None and cache == "never":
                    ctx.stats.misses_never += 1
                result = _invoke_with_step_scope(ctx, args, kwargs)
                check_cancelled()
                return result

            key = hash_step_key(mod_name, qualname, version, args, kwargs, ctx.value_keys)

            blob = ctx.cache.get(key)
            if blob is not None:
                skip_reason = skip_tombstone_reason(blob)
                if skip_reason is None:
                    value = decode_value(blob)
                    ctx.stats.hits += 1
                    ctx.record_used_key(key)
                    _register_value_keys(ctx.value_keys, value, key)
                    check_cancelled()
                    return value
                if cache == "auto":
                    if skip_reason == "L":
                        ctx.stats.misses_skipped_large += 1
                    else:
                        ctx.stats.misses_skipped_slow_encode += 1
                    value = _invoke_with_step_scope(ctx, args, kwargs)
                    check_cancelled()
                    _register_value_keys(ctx.value_keys, value, key)
                    return value
                # cache == "always": ignore tombstone and recompute to overwrite it on disk.

            t0 = time.perf_counter()
            value = _invoke_with_step_scope(ctx, args, kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            check_cancelled()

            should_persist = cache == "always" or (
                cache == "auto" and elapsed_ms >= ctx.cas_threshold_ms
            )
            if should_persist:
                t_enc = time.perf_counter()
                encoded, codec_name = encode_value(value)
                encode_ms = (time.perf_counter() - t_enc) * 1000.0
                if effective_max_bytes is not None and len(encoded) > effective_max_bytes:
                    ctx.stats.misses_skipped_large += 1
                    size_mb = len(encoded) / (1024 * 1024)
                    cap_mb = effective_max_bytes / (1024 * 1024)
                    print(
                        f"[jasp.step] WARN: '{mod_name}.{qualname}' produced a {size_mb:.1f} MiB "
                        f"blob exceeding max_cache_bytes={cap_mb:.1f} MiB; skipping CAS write. "
                        f"Prefer caching results/summaries and passing jasp.DatasetView instead "
                        f"of raw arrays, or use cache='always' / max_cache_bytes=... for large "
                        f"expensive intermediates.",
                        file=sys.stderr,
                        flush=True,
                    )
                    ctx.cache.put(key, make_skip_tombstone("L"))
                elif (
                    cache == "auto"
                    and ctx.cas_threshold_ms > 0
                    and encode_ms >= elapsed_ms
                ):
                    ctx.stats.misses_skipped_slow_encode += 1
                    ctx.cache.put(key, make_skip_tombstone("E"))
                else:
                    ctx.cache.put(key, encoded)
                    ctx.stats.misses_persisted += 1
                    ctx.stats.codecs_used[key] = codec_name
                    ctx.record_used_key(key)
            else:
                ctx.stats.misses_skipped_fast += 1

            # Tag output (and tuple elements) with deterministic keys regardless of persistence
            # so downstream steps still get O(1) DAG provenance keys!
            _register_value_keys(ctx.value_keys, value, key)
            return value

        wrapper.__jasp_step__ = True  # type: ignore[attr-defined]
        wrapper.__jasp_step_policy__ = cache  # type: ignore[attr-defined]
        wrapper.__jasp_step_version__ = version  # type: ignore[attr-defined]
        wrapper.__jasp_step_max_cache_bytes__ = effective_max_bytes  # type: ignore[attr-defined]
        wrapper.__jasp_step_limits__ = {  # type: ignore[attr-defined]
            "limit_id": step_limit_id,
            "title": step_title,
            "max_rows": max_rows,
            "max_cols": max_cols,
            "max_cells": max_cells,
            "overridable": overridable,
        }
        return wrapper  # type: ignore[return-value]

    if fn is not None:
        return decorator(fn)
    return decorator


@dataclass
class AnalysisSpec:
    name: str
    fn: Callable[..., Report]
    options_model: type[BaseModel] | None = None
    input_mode: InputMode = "single"

    @property
    def takes_data(self) -> bool:
        return self.input_mode != "none"


def _is_multi_dataset_annotation(ann: Any, param_name: str) -> bool:
    if ann is dict:
        return True
    origin = get_origin(ann)
    if origin in (dict, Mapping, AbcMapping):
        return True
    if isinstance(ann, str):
        norm = ann.replace(" ", "")
        if norm.startswith(("dict[", "Mapping[", "collections.abc.Mapping[", "typing.Mapping[")):
            return True
    return param_name == "datasets"


def _inspect_analysis_signature(
    fn: Callable[..., Report],
    *,
    caller_locals: dict[str, Any] | None = None,
) -> tuple[InputMode, type[BaseModel] | None]:
    """Infer `(input_mode, options_model)` from `(opts,)`, `(data, opts)`, or `(datasets: dict[str, Dataset], opts)`."""
    sig = inspect.signature(fn)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]

    hints: dict[str, Any] = {}
    try:
        hints = get_type_hints(fn, localns=caller_locals)
    except Exception:
        hints = {}

    if len(params) == 1:
        input_mode: InputMode = "none"
        opt_param = params[0]
    else:
        first_param = params[0] if params else None
        first_ann = hints.get(first_param.name, first_param.annotation) if first_param is not None else None
        if first_param is not None and _is_multi_dataset_annotation(first_ann, first_param.name):
            input_mode = "multi"
        else:
            input_mode = "single"
        opt_param = params[1] if len(params) >= 2 else None

    inferred_model: type[BaseModel] | None = None
    if opt_param is not None:
        ann = hints.get(opt_param.name, opt_param.annotation)
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            inferred_model = ann
    return input_mode, inferred_model


def analysis(
    name: str,
    *,
    options_model: type[BaseModel] | None = None,
) -> Callable[[Callable[..., Report]], Callable[..., Report]]:
    """Mark a pure function as a JASP analysis entrypoint.

    Supports three clean signatures:
    - 0-input generator/simulation: `(opts: MyOptions) -> jasp.Report`
    - 1-input standard analysis:    `(data: jasp.Dataset, opts: MyOptions) -> jasp.Report`
    - N-input named-slot analysis:  `(datasets: dict[str, jasp.Dataset], opts: MyOptions) -> jasp.Report`
    """

    def decorator(fn: Callable[..., Report]) -> Callable[..., Report]:
        frame = inspect.currentframe()
        caller_locals = frame.f_back.f_locals if (frame and frame.f_back) else None
        input_mode, inferred_model = _inspect_analysis_signature(fn, caller_locals=caller_locals)
        if options_model is not None:
            inferred_model = options_model

        spec = AnalysisSpec(
            name=name,
            fn=fn,
            options_model=inferred_model,
            input_mode=input_mode,
        )
        fn.__jasp_analysis__ = spec  # type: ignore[attr-defined]
        return fn

    return decorator


@dataclass
class RunOutput:
    document: ResultDocument
    used_keys: list[str]
    stats: StepStats
    data_outputs: dict[str, Any] | None = None
    output_dir: Path | None = None


def _extract_option_limit_overrides(options: Any) -> set[str]:
    raw: Any = None
    if isinstance(options, dict):
        raw = options.get("overrideLimits") or options.get("limitOverrides")
    else:
        raw = getattr(options, "overrideLimits", None) or getattr(options, "limitOverrides", None)
    if isinstance(raw, (list, tuple, set, frozenset)):
        return {str(x) for x in raw if x}
    return set()


_VALID_VIEW_CASTS = frozenset({"scale", "nominal", "ordinal", "unstructured"})


def _extract_view_cast(type_entry: Any, component_idx: int = 0) -> str:
    """Extract a valid view cast string (`scale` / `nominal` / `ordinal`) from a QML `types` entry."""
    if isinstance(type_entry, str):
        return type_entry if type_entry in _VALID_VIEW_CASTS else ""
    if isinstance(type_entry, list) and 0 <= component_idx < len(type_entry):
        item = type_entry[component_idx]
        if isinstance(item, str) and item in _VALID_VIEW_CASTS:
            return item
    return ""


def _resolve_view_casts_in_options(
    options: Mapping[str, Any],
    datasets: Sequence[Dataset],
) -> dict[str, Any]:
    """Disambiguate QML `{value, types}` variable wrappers against materialized `jasp-table-v3` view cast columns.

    Mirrors `Desktop/analysis/analysis.cpp` (`ViewStapleCollector`) and `jaspRunner/R/runner.R`
    (`convert_variable_node`) without mutating the caller's dict: when a `jasp-table-v3` view
    materializes multiple casts for the same column (e.g. `<tok>_ordinal` and `<tok>_scale`), a
    `{value, types}` slot requesting `scale` resolves directly to `<tok>_scale` (`Float64` from
    `data_runner`). Single-cast columns stay bare so cross-option bare references (`modelTerms`,
    etc.) stay aligned.
    """
    if not datasets or not any(ds._fingerprints.cast_aliases for ds in datasets):
        return dict(options)

    def _resolve_name(name: str, type_entry: Any, comp_idx: int) -> str:
        if not name:
            return name
        cast = _extract_view_cast(type_entry, comp_idx)
        if not cast:
            return name
        for ds in datasets:
            resolved = ds.resolve_cast(name, cast)
            if resolved != name:
                return resolved
        return name

    def _rewrite_elem(elem: Any, type_entry: Any) -> Any:
        if isinstance(elem, str):
            return _resolve_name(elem, type_entry, 0)
        if isinstance(elem, list) and elem and all(isinstance(x, str) for x in elem):
            return [_resolve_name(c, type_entry, j) for j, c in enumerate(elem)]
        return _walk(elem)

    def _rewrite_variable_node(node: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(node)
        raw_opt_key = node.get("optionKey")
        option_key = raw_opt_key if isinstance(raw_opt_key, str) and raw_opt_key else ""
        keep_original = bool(option_key) and len(node) > 3  # SEM model-node shape

        values = node.get("value")
        types = node.get("types")

        if isinstance(values, str):
            t_entry = types[0] if (isinstance(types, list) and types) else types
            out["value"] = _resolve_name(values, t_entry, 0)
        elif isinstance(values, list):
            new_vals: list[Any] = []
            for i, elem in enumerate(values):
                if isinstance(types, list):
                    t_entry = types[i] if i < len(types) else None
                elif isinstance(types, str):
                    t_entry = types
                else:
                    t_entry = None

                if option_key and not keep_original and isinstance(elem, Mapping) and option_key in elem:
                    new_elem = {
                        k: (_rewrite_elem(v, t_entry) if k == option_key else _walk(v))
                        for k, v in elem.items()
                    }
                    new_vals.append(new_elem)
                else:
                    new_vals.append(_rewrite_elem(elem, t_entry))
            out["value"] = new_vals

        if keep_original and isinstance(out.get("columns"), list):
            cols_val = out["columns"]
            out["columns"] = [
                _resolve_name(
                    cn,
                    types[k] if (isinstance(types, list) and k < len(types)) else (types if isinstance(types, str) else None),
                    0,
                )
                if isinstance(cn, str)
                else cn
                for k, cn in enumerate(cols_val)
            ]
        return out

    def _walk(obj: Any) -> Any:
        if isinstance(obj, Mapping):
            if "value" in obj and "types" in obj:
                return _rewrite_variable_node(obj)
            return {k: _walk(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_walk(x) for x in obj]
        return obj

    return {k: _walk(v) for k, v in options.items()}


def run_analysis(
    analysis_fn: Callable[..., Report],
    data: Dataset | Mapping[str, Dataset] | None,
    options: BaseModel | dict[str, Any],
    *,
    cache: StepCache | None = None,
    cas_threshold_ms: float = 15.0,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[ProgressEvent], None] | None = None,
    on_partial_results: Callable[[ResultDocument], None] | None = None,
    partial_min_interval_s: float = 0.25,
    limit_overrides: Iterable[str] | None = None,
    output_dir: str | Path | None = None,
) -> RunOutput:
    """Execute a @jasp.analysis function inside a managed RunContext.

    Supports 0-input `(opts,)`, 1-input `(data, opts)`, and N-input `(datasets, opts)` analyses.
    Compute runs in canonical D11 token space so column identifiers are always valid across
    formulas, SQL, Vega-Lite fields, and node IDs. Outgoing results, streamed partials, and
    progress labels are decoded once at the output boundary across all input datasets' `token_map`s.
    """
    overrides = _extract_option_limit_overrides(options)
    if limit_overrides is not None:
        overrides.update(str(x) for x in limit_overrides if x)

    spec: AnalysisSpec | None = getattr(analysis_fn, "__jasp_analysis__", None)
    if spec is not None:
        input_mode = spec.input_mode
        opt_model = spec.options_model
    else:
        input_mode, opt_model = _inspect_analysis_signature(analysis_fn)

    primary_dataset: Dataset | None = None
    slot_datasets: dict[str, Dataset] = {}
    if input_mode == "none":
        pass
    elif input_mode == "multi":
        if not isinstance(data, Mapping):
            raise ValueError(
                f"Multi-dataset analysis requires a dict[str, Dataset], got {type(data).__name__}"
            )
        slot_datasets = {str(k): v for k, v in data.items()}
        for k, v in slot_datasets.items():
            if not isinstance(v, Dataset):
                raise TypeError(f"Slot '{k}' must be a jasp.Dataset, got {type(v).__name__}")
        primary_dataset = next(iter(slot_datasets.values()), None)
    else:
        if data is None:
            raise ValueError("Analysis requires a Dataset input, but data=None was provided")
        if not isinstance(data, Dataset):
            raise TypeError(f"Single-dataset analysis requires a jasp.Dataset, got {type(data).__name__}")
        primary_dataset = data
        slot_datasets = {data.dataset_id: data}

    all_datasets = list(slot_datasets.values())
    merged_tokens = _merge_token_maps(all_datasets)

    raw_options: Any = (
        _resolve_view_casts_in_options(options, all_datasets)
        if isinstance(options, Mapping) and all_datasets
        else options
    )
    opts_obj: Any = raw_options
    if isinstance(raw_options, dict) and opt_model is not None:
        opts_obj = opt_model.model_validate(raw_options)

    if isinstance(opts_obj, BaseModel) and all_datasets:
        validate_column_constraints(
            opts_obj,
            primary_dataset=primary_dataset,
            slot_datasets=slot_datasets,
        )

    decoded_on_progress: Callable[[ProgressEvent], None] | None = on_progress
    if on_progress is not None and merged_tokens:
        tmap_ref = merged_tokens

        def _wrapped_progress(ev: ProgressEvent) -> None:
            on_progress(
                ProgressEvent(
                    message=_decode_text_with_map(ev.message, tmap_ref),
                    current=ev.current,
                    total=ev.total,
                    fraction=ev.fraction,
                )
            )
        decoded_on_progress = _wrapped_progress

    decoded_on_partial: Callable[[ResultDocument], None] | None = on_partial_results
    if on_partial_results is not None and merged_tokens:
        ds_refs = list(all_datasets)

        def _wrapped_partial(doc: ResultDocument) -> None:
            on_partial_results(_decode_document(ds_refs, doc))
        decoded_on_partial = _wrapped_partial

    ctx = RunContext(
        dataset=primary_dataset,
        datasets=slot_datasets,
        cache=cache,
        cas_threshold_ms=cas_threshold_ms,
        cancel_event=cancel_event if cancel_event is not None else threading.Event(),
        on_progress=decoded_on_progress,
        on_partial_results=decoded_on_partial,
        partial_min_interval_s=partial_min_interval_s,
        limit_overrides=overrides,
        output_dir=Path(output_dir) if output_dir else None,
    )
    token = _current_ctx.set(ctx)
    try:
        try:
            if input_mode == "none":
                report = analysis_fn(opts_obj)
            elif input_mode == "multi":
                report = analysis_fn(slot_datasets, opts_obj)
            else:
                report = analysis_fn(primary_dataset, opts_obj)
        except StepLimitExceeded as exc:
            report = Report()
            report.callout(
                f"limit/{exc.step_id}",
                exc.message,
                level="warning",
                title=exc.title,
                limit_info=exc.to_limit_info(),
            )
        raw_doc = report.to_document(status="complete")
        doc = _decode_document(all_datasets, raw_doc) if merged_tokens else raw_doc
        return RunOutput(
            document=doc,
            used_keys=list(ctx.used_keys),
            stats=ctx.stats,
            data_outputs=report.data_outputs(),
            output_dir=ctx.output_dir,
        )
    finally:
        _current_ctx.reset(token)
