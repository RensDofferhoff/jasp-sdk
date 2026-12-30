"""Shared Time / Date / Duration / ColumnMeta Polars helpers (`jasp.time`).

Consolidates the canonical UTC timestamp parsing, calendar stepping, strict Time-column
interpretation, Duration/Time/Decimal numeric coercion, and CAS-safe `ColumnMeta`
serialization previously duplicated across `jasp-descriptives`, `jasp-time-series`,
`jasp-bsts`, `jasp-predictive-analytics`, and `jasp-prophet`.
"""

from __future__ import annotations

import calendar
import datetime as dt
import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

from .data import ColumnMeta

_UTC_EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
_LOWER_EPOCH = (dt.datetime(1, 1, 1, tzinfo=dt.timezone.utc) - _UTC_EPOCH).total_seconds()
_UPPER_EPOCH = (dt.datetime(9999, 12, 31, tzinfo=dt.timezone.utc) - _UTC_EPOCH).total_seconds() + 86400.0

_DURATION_TIME_UNIT_TO_US: dict[str, float] = {"ns": 1e-3, "us": 1.0, "ms": 1e3}
_DURATION_UNIT_DIVISORS: dict[str, float] = {
    "ms": 1_000.0,
    "s": 1_000_000.0,
    "min": 60_000_000.0,
    "h": 3_600_000_000.0,
    "d": 86_400_000_000.0,
}

UNIT_TO_SECONDS: dict[str, float] = {
    "secs": 1.0,
    "seconds": 1.0,
    "mins": 60.0,
    "minutes": 60.0,
    "hours": 3600.0,
    "days": 86400.0,
    "weeks": 7.0 * 86400.0,
}

_NUMBER_RE = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_YEAR_MONTH_RE = re.compile(r"^[0-9]{4}\.[0-9]{1,2}$")
_SHORT_DATE_RE = re.compile(r"^([0-9]{1,2})[-/.]([0-9]{1,2})(?:[-/.]([0-9]{1,2}))?\.?$")
_DATE_RE = re.compile(
    r"^([0-9]{4}[-/.][0-9]{1,2}[-/.][0-9]{1,2}|[0-9]{1,2}[-/.][0-9]{1,2}[-/.][0-9]{4})"
    r"(?:[T ]([0-9]{2}):([0-9]{2})(?::([0-9]{2})(\.[0-9]+)?)?(Z|[+-][0-9]{2}:?[0-9]{2})?)?$"
)
_ISO_DATETIME_RE = re.compile(
    r"^([0-9]{4})[-/.]([0-9]{1,2})[-/.]([0-9]{1,2})"
    r"(?:[T ]([0-9]{2}):([0-9]{2})(?::([0-9]{2})(?:\.([0-9]+))?)?(Z|[+-][0-9]{2}:?[0-9]{2})?)?$"
)
_NONFINITE_STRS = frozenset({"Inf", "+Inf", "-Inf", "Infinity", "+Infinity", "-Infinity", "NaN", "NA"})


# ── ColumnMeta & Polars Series Numeric / Temporal Coercion ───────────────────


def column_meta_to_dict(meta: ColumnMeta | None) -> dict[str, Any] | None:
    """Serialize rich `ColumnMeta` to a plain dict for CAS-safe step boundaries, or `None` if plain."""
    if meta is None:
        return None
    has_rich = bool(
        meta.semantic
        or meta.currency_code
        or meta.timezone
        or meta.decimals is not None
        or meta.duration_unit
        or meta.unit_label
        or meta.date_format
        or meta.data_type in ("date", "datetime", "time", "duration", "decimal", "boolean")
    )
    if not has_rich:
        return None
    return {
        "name": meta.name,
        "display_name": meta.display_name,
        "measure": meta.measure,
        "data_type": meta.data_type,
        "semantic": meta.semantic,
        "currency_code": meta.currency_code,
        "timezone": meta.timezone,
        "decimals": meta.decimals,
        "decimal_scale": meta.decimal_scale,
        "duration_unit": meta.duration_unit,
        "unit_label": meta.unit_label,
        "date_format": meta.date_format,
    }


def is_temporal_column(
    series: pl.Series,
    meta: ColumnMeta | None = None,
    declared_type: str = "",
) -> bool:
    """Return True when a column is a native Date or Datetime (and not forced nominal/ordinal)."""
    dt_decl = declared_type.strip().lower()
    if dt_decl in ("nominal", "ordinal"):
        return False
    if meta is not None and meta.data_type in ("date", "datetime"):
        return True
    return bool(series.dtype == pl.Date or isinstance(series.dtype, pl.Datetime))


def is_numeric_column(series: pl.Series, declared_type: str = "") -> bool:
    """Determine whether a column should be treated as continuous/numeric vs categorical."""
    dt_decl = declared_type.strip().lower()
    if dt_decl in ("nominal", "ordinal"):
        return False
    if series.dtype == pl.Date or isinstance(series.dtype, pl.Datetime):
        return False
    if dt_decl == "scale":
        return True
    return bool(
        series.dtype.is_numeric()
        or isinstance(series.dtype, pl.Duration)
        or series.dtype == pl.Time
    )


def series_to_numeric_float(
    series: pl.Series,
    meta: ColumnMeta | None = None,
    *,
    name: str | None = None,
) -> pl.Series:
    """Convert numeric, `Decimal`, `Duration` (scaled to `duration_unit` or seconds), or `Time` to `Float64`."""
    out_name = name if name is not None else series.name
    if isinstance(series.dtype, pl.Duration):
        tu = getattr(series.dtype, "time_unit", "us") or "us"
        to_us = _DURATION_TIME_UNIT_TO_US.get(tu, 1.0)
        du = meta.duration_unit if (meta is not None and meta.duration_unit in _DURATION_UNIT_DIVISORS) else "s"
        divisor = _DURATION_UNIT_DIVISORS[du]
        return (series.cast(pl.Int64).cast(pl.Float64) * (to_us / divisor)).alias(out_name)
    if series.dtype == pl.Time:
        return (series.cast(pl.Int64).cast(pl.Float64) / 1_000_000_000.0).alias(out_name)
    return series.cast(pl.Float64, strict=False).alias(out_name)


def series_to_str_list(series: pl.Series) -> list[str]:
    """Safely convert any Polars Series (including `Duration`, `Date`, `Datetime`, `Boolean`) to strings."""
    if isinstance(series.dtype, pl.Duration):
        return ["" if v is None else str(v) for v in series.to_list()]
    if series.dtype == pl.Date:
        return ["" if v is None else v.isoformat() for v in series.to_list()]
    if isinstance(series.dtype, pl.Datetime):
        out: list[str] = []
        for v in series.to_list():
            if v is None:
                out.append("")
            elif isinstance(v, dt.datetime):
                out.append(v.strftime("%Y-%m-%d %H:%M:%S") if v.second else v.strftime("%Y-%m-%d %H:%M"))
            else:
                out.append(str(v))
        return out
    return ["" if v is None else str(v) for v in series.cast(pl.String).to_list()]


def series_to_epoch_seconds(series: pl.Series) -> list[float]:
    """Convert a native `pl.Date` or `pl.Datetime` Series to UTC epoch seconds (`nan` on nulls)."""
    out: list[float] = []
    for v in series.to_list():
        if v is None:
            out.append(math.nan)
        elif isinstance(v, dt.datetime):
            v_utc = v.astimezone(dt.timezone.utc) if v.tzinfo else v.replace(tzinfo=dt.timezone.utc)
            out.append((v_utc - _UTC_EPOCH).total_seconds())
        elif isinstance(v, dt.date):
            out.append((dt.datetime(v.year, v.month, v.day, tzinfo=dt.timezone.utc) - _UTC_EPOCH).total_seconds())
        else:
            out.append(math.nan)
    return out


# ── UTC Formatting & Calendar Stepping ───────────────────────────────────────


def epoch_to_datetime_utc(epoch_sec: float) -> dt.datetime:
    """Convert UTC epoch seconds to a timezone-aware UTC `datetime`."""
    return _UTC_EPOCH + dt.timedelta(seconds=float(epoch_sec))


def epoch_to_iso_utc(epoch_sec: float) -> str:
    """Format UTC epoch seconds as an unambiguous RFC 3339 / ISO 8601 string for Vega-Lite temporal axes."""
    d = epoch_to_datetime_utc(epoch_sec)
    if d.microsecond:
        return d.strftime("%Y-%m-%dT%H:%M:%S.") + f"{d.microsecond:06d}".rstrip("0") + "Z"
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


epoch_seconds_to_iso_utc = epoch_to_iso_utc


def epoch_to_display_utc(epoch_sec: float) -> str:
    """Format UTC epoch seconds as `'YYYY-MM-DD'` (when midnight) or `'YYYY-MM-DD HH:MM:SS'`."""
    d = epoch_to_datetime_utc(epoch_sec)
    if d.hour == 0 and d.minute == 0 and d.second == 0 and d.microsecond == 0:
        return d.strftime("%Y-%m-%d")
    return d.strftime("%Y-%m-%d %H:%M:%S")


def format_timestamps_iso_utc(epochs: Sequence[float] | np.ndarray) -> list[str]:
    """Vectorized RFC 3339 UTC formatting for an array/sequence of epoch seconds."""
    return [epoch_to_iso_utc(float(s)) for s in epochs]


def format_timestamps_display(epochs: Sequence[float] | np.ndarray) -> list[str]:
    """Vectorized human-readable UTC formatting (uniform date vs datetime format across the sequence)."""
    arr = np.asarray(epochs, dtype=np.float64)
    if arr.size == 0:
        return []
    dts = [epoch_to_datetime_utc(float(s)) for s in arr]
    all_midnight = all(d.hour == 0 and d.minute == 0 and d.second == 0 and d.microsecond == 0 for d in dts)
    fmt = "%Y-%m-%d" if all_midnight else "%Y-%m-%d %H:%M:%S"
    return [d.strftime(fmt) for d in dts]


def _add_calendar_months(base_dt: dt.datetime, n_months: int) -> dt.datetime:
    total_months = (base_dt.year * 12 + (base_dt.month - 1)) + n_months
    year, month0 = divmod(total_months, 12)
    month = month0 + 1
    max_day = calendar.monthrange(year, month)[1]
    return base_dt.replace(year=year, month=month, day=min(base_dt.day, max_day))


def _add_calendar_years(base_dt: dt.datetime, n_years: int) -> dt.datetime:
    target_year = base_dt.year + n_years
    try:
        return base_dt.replace(year=target_year)
    except ValueError:
        return base_dt.replace(year=target_year, day=28)


def make_period_steps(
    start_epoch: float,
    n_periods: int,
    unit: str,
    *,
    include_start: bool = False,
) -> np.ndarray:
    """Generate `n_periods` future UTC epoch seconds after `start_epoch` matching R `seq.POSIXt`."""
    if n_periods <= 0:
        return np.array([float(start_epoch)], dtype=np.float64) if include_start else np.empty(0, dtype=np.float64)
    if unit == "months":
        base_dt = epoch_to_datetime_utc(start_epoch)
        steps = np.array(
            [(_add_calendar_months(base_dt, k) - _UTC_EPOCH).total_seconds() for k in range(1, n_periods + 1)],
            dtype=np.float64,
        )
    elif unit == "years":
        base_dt = epoch_to_datetime_utc(start_epoch)
        steps = np.array(
            [(_add_calendar_years(base_dt, k) - _UTC_EPOCH).total_seconds() for k in range(1, n_periods + 1)],
            dtype=np.float64,
        )
    else:
        step = UNIT_TO_SECONDS.get(unit)
        if step is None:
            raise ValueError(f"Unsupported periodical prediction unit '{unit}'.")
        steps = start_epoch + np.arange(1, n_periods + 1, dtype=np.float64) * step
    if include_start:
        return np.concatenate(([float(start_epoch)], steps))
    return steps


# ── Strict Date / Timestamp Parsing & Time-Column Interpreter ────────────────


_TIMESTAMP_ERR = "'Time' must be in a date-like format (e.g., yyyy-mm-dd hh:mm:ss or yyyy-mm-dd)"


def parse_single_timestamp(val: Any) -> float:
    """Strictly parse a single date/datetime value into UTC epoch seconds (raises `ValueError` if non-date)."""
    if val is None or isinstance(val, (bool, int, float, np.integer, np.floating)):
        raise ValueError(_TIMESTAMP_ERR)
    if isinstance(val, dt.datetime):
        v_utc = val.astimezone(dt.timezone.utc) if val.tzinfo else val.replace(tzinfo=dt.timezone.utc)
        return (v_utc - _UTC_EPOCH).total_seconds()
    if isinstance(val, dt.date):
        v_utc = dt.datetime(val.year, val.month, val.day, tzinfo=dt.timezone.utc)
        return (v_utc - _UTC_EPOCH).total_seconds()

    s = str(val).strip()
    if not s:
        raise ValueError(_TIMESTAMP_ERR)
    m = _ISO_DATETIME_RE.match(s)
    if not m:
        raise ValueError(_TIMESTAMP_ERR)

    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    hour = int(m.group(4)) if m.group(4) is not None else 0
    minute = int(m.group(5)) if m.group(5) is not None else 0
    second = int(m.group(6)) if m.group(6) is not None else 0
    micro = int((m.group(7) + "000000")[:6]) if m.group(7) is not None else 0
    zone = m.group(8)
    tz_offset = dt.timedelta(0)
    if zone and zone != "Z":
        zc = zone.replace(":", "")
        sign = -1 if zc[0] == "-" else 1
        tz_offset = dt.timedelta(hours=int(zc[1:3]), minutes=int(zc[3:5])) * sign

    try:
        parsed = dt.datetime(year, month, day, hour, minute, second, micro, tzinfo=dt.timezone.utc)
    except ValueError as exc:
        raise ValueError(_TIMESTAMP_ERR) from exc

    return ((parsed - tz_offset) - _UTC_EPOCH).total_seconds()


def parse_timestamp_series(series: pl.Series) -> np.ndarray:
    """Strictly parse a Polars Series (`Date`, `Datetime`, `String`, `Enum`, `Categorical`) to UTC epoch seconds."""
    dtype = series.dtype
    if dtype == pl.Date:
        if series.null_count() > 0:
            raise ValueError(_TIMESTAMP_ERR)
        return series.cast(pl.Int64).to_numpy().astype(np.float64) * 86400.0
    if isinstance(dtype, pl.Datetime):
        if series.null_count() > 0:
            raise ValueError(_TIMESTAMP_ERR)
        tu = getattr(dtype, "time_unit", "us") or "us"
        div = {"ns": 1e9, "us": 1e6, "ms": 1e3}.get(tu, 1e6)
        s_utc = series.dt.convert_time_zone("UTC") if getattr(dtype, "time_zone", None) else series
        return s_utc.cast(pl.Int64).to_numpy().astype(np.float64) / div
    if dtype.is_numeric() or dtype == pl.Boolean:
        raise ValueError(_TIMESTAMP_ERR)

    raw = series.cast(pl.String).to_list()
    out = np.empty(len(raw), dtype=np.float64)
    for i, val in enumerate(raw):
        out[i] = parse_single_timestamp(val)
    return out


def _valid_gregorian_date(year: int, month: int, day: int) -> bool:
    if year < 1 or year > 9999 or month < 1 or month > 12 or day < 1:
        return False
    leap = (year % 4 == 0) and (year % 100 != 0 or year % 400 == 0)
    days = (31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    return day <= days[month - 1]


def _is_short_date(text: str) -> bool:
    m = _SHORT_DATE_RE.match(text)
    if not m:
        return False
    a, b = int(m.group(1)), int(m.group(2))
    return 1 <= a <= 31 and 1 <= b <= 31 and min(a, b) <= 12


def _utc_epoch_seconds(
    year: int,
    month: int,
    day: int,
    hour: int,
    minute: int,
    second: float,
    offset_sec: int,
) -> float:
    base = dt.datetime(year, month, day, tzinfo=dt.timezone.utc)
    return (base - _UTC_EPOCH).total_seconds() + hour * 3600.0 + minute * 60.0 + second - float(offset_sec)


def interpret_time_values(values: list[Any], dtype: pl.DataType | None = None) -> dict[str, Any]:
    """Strict Time column interpreter supporting native Date/Datetime, numeric, ISO, and unambiguous DMY/MDY."""
    n = len(values)
    if n == 0:
        return {"t": [], "status": "invalid", "affected_rows": [], "reason": "unsupported", "date_conventions": []}

    def _fallback(status: str, rows: list[int], reason: str = "unsupported") -> dict[str, Any]:
        return {
            "t": [float(i + 1) for i in range(n)],
            "status": status,
            "affected_rows": rows,
            "reason": reason,
            "date_conventions": [],
        }

    # Native Date / Datetime columns
    if dtype is not None and (dtype == pl.Date or isinstance(dtype, pl.Datetime)):
        epochs: list[float] = []
        bad: list[int] = []
        for idx, v in enumerate(values):
            if v is None:
                bad.append(idx)
                epochs.append(math.nan)
            elif isinstance(v, dt.datetime):
                v_utc = v.astimezone(dt.timezone.utc) if v.tzinfo else v.replace(tzinfo=dt.timezone.utc)
                epochs.append((v_utc - _UTC_EPOCH).total_seconds())
            elif isinstance(v, dt.date):
                v_utc = dt.datetime(v.year, v.month, v.day, tzinfo=dt.timezone.utc)
                epochs.append((v_utc - _UTC_EPOCH).total_seconds())
            else:
                bad.append(idx)
                epochs.append(math.nan)
        if bad:
            return _fallback("invalid", bad, "missing")
        return {"t": epochs, "status": "date", "affected_rows": [], "reason": None, "date_conventions": []}

    # Native numeric columns (including Decimal)
    if dtype is not None and (dtype.is_float() or dtype.is_integer() or isinstance(dtype, pl.Decimal)):
        nums: list[float] = []
        bad = []
        for idx, v in enumerate(values):
            if v is None:
                bad.append(idx)
                nums.append(math.nan)
            else:
                f = float(v)
                if not math.isfinite(f):
                    bad.append(idx)
                nums.append(f)
        if bad:
            return _fallback("invalid", bad, "missing")
        return {"t": nums, "status": "numeric", "affected_rows": [], "reason": None, "date_conventions": []}

    # Text / Categorical / Enum values
    texts: list[str | None] = [None if v is None else str(v).strip() for v in values]
    bad_missing = [idx for idx, t in enumerate(texts) if t is None or t == "" or t in _NONFINITE_STRS]
    if bad_missing:
        return _fallback("invalid", bad_missing, "missing")

    non_null_texts = [t for t in texts if t is not None]
    if all(_NUMBER_RE.match(t) is not None for t in non_null_texts):
        nums_s: list[float] = []
        bad_nf: list[int] = []
        for idx, t in enumerate(non_null_texts):
            try:
                f = float(t)
            except ValueError:
                f = math.nan
            if not math.isfinite(f):
                bad_nf.append(idx)
            nums_s.append(f)
        if bad_nf:
            return _fallback("invalid", bad_nf, "missing")

        if all(_YEAR_MONTH_RE.match(t) is not None for t in non_null_texts):
            years_ym = [int(t.split(".")[0]) for t in non_null_texts]
            months_ym = [int(t.split(".")[1]) for t in non_null_texts]
            if all(y >= 1 and 1 <= m <= 12 for y, m in zip(years_ym, months_ym)):
                order_idx = sorted(range(n), key=lambda k: (nums_s[k], k))
                periods = [years_ym[k] * 12 + months_ym[k] for k in order_idx]
                ordered_vals = [nums_s[k] for k in order_idx]
                conflicts: set[int] = set()
                for j in range(n - 1):
                    pdiff = periods[j + 1] - periods[j]
                    vdiff = ordered_vals[j + 1] - ordered_vals[j]
                    if pdiff < 0 or (vdiff == 0.0 and pdiff != 0):
                        conflicts.add(order_idx[j])
                        conflicts.add(order_idx[j + 1])
                if conflicts:
                    return _fallback("ambiguous", sorted(conflicts), "yearMonth")
        return {"t": nums_s, "status": "numeric", "affected_rows": [], "reason": None, "date_conventions": []}

    # Strict date / datetime string parsing
    kinds = ["invalid"] * n
    years = [0] * n
    months = [0] * n
    days = [0] * n
    hours = [0] * n
    minutes = [0] * n
    seconds = [0.0] * n
    offsets = [0] * n
    has_zone = [False] * n
    dmy_ok = [False] * n
    mdy_ok = [False] * n
    local_first = [0] * n
    local_second = [0] * n

    for idx, t in enumerate(non_null_texts):
        m = _DATE_RE.match(t)
        if not m:
            if _is_short_date(t):
                kinds[idx] = "ambiguous"
            continue
        date_txt = m.group(1)
        seps = re.sub(r"[0-9]", "", date_txt)
        if len(seps) != 2 or seps[0] != seps[1]:
            continue
        parts = re.split(r"[-/.]", date_txt)
        hr = int(m.group(2)) if m.group(2) else 0
        mn = int(m.group(3)) if m.group(3) else 0
        sec = float((m.group(4) or "0") + (m.group(5) or "")) if m.group(4) else 0.0
        if hr > 23 or mn > 59 or (not math.isfinite(sec)) or sec >= 60.0:
            continue
        zone = m.group(6) or ""
        off_s = 0
        if zone:
            has_zone[idx] = True
            if zone != "Z":
                z_clean = zone.replace(":", "")
                zh = int(z_clean[1:3])
                zm = int(z_clean[3:5])
                if zh > 23 or zm > 59:
                    continue
                off_s = (zh * 3600 + zm * 60) * (-1 if z_clean[0] == "-" else 1)
        hours[idx], minutes[idx], seconds[idx], offsets[idx] = hr, mn, sec, off_s

        if len(parts[0]) == 4:
            yr, mo, dy = int(parts[0]), int(parts[1]), int(parts[2])
            if _valid_gregorian_date(yr, mo, dy):
                years[idx], months[idx], days[idx] = yr, mo, dy
                kinds[idx] = "ymd"
        else:
            yr, p1, p2 = int(parts[2]), int(parts[0]), int(parts[1])
            years[idx] = yr
            local_first[idx], local_second[idx] = p1, p2
            dmy_ok[idx] = _valid_gregorian_date(yr, p2, p1)
            mdy_ok[idx] = _valid_gregorian_date(yr, p1, p2)
            if dmy_ok[idx] or mdy_ok[idx]:
                kinds[idx] = "local"

    inconsistent: list[int] = []
    local_indices = [i for i, k in enumerate(kinds) if k == "local"]
    all_dmy = False
    if local_indices:
        all_dmy = all(dmy_ok[i] for i in local_indices)
        all_mdy = all(mdy_ok[i] for i in local_indices)
        if all_dmy ^ all_mdy:
            for i in local_indices:
                if all_dmy:
                    days[i], months[i] = local_first[i], local_second[i]
                else:
                    months[i], days[i] = local_first[i], local_second[i]
        else:
            for i in local_indices:
                kinds[i] = "ambiguous" if (all_dmy and all_mdy) else "invalid"
            if not all_dmy and not all_mdy:
                inconsistent = list(local_indices)

    date_rows = [i for i, k in enumerate(kinds) if k in ("ymd", "local")]
    if date_rows and any(has_zone[i] for i in date_rows) and not all(has_zone[i] for i in date_rows):
        for i in date_rows:
            kinds[i] = "ambiguous"

    if inconsistent:
        return _fallback("invalid", inconsistent, "inconsistent")
    if any(k == "invalid" for k in kinds):
        return _fallback("invalid", [i for i, k in enumerate(kinds) if k == "invalid"])
    if any(k == "ambiguous" for k in kinds):
        return _fallback("ambiguous", [i for i, k in enumerate(kinds) if k == "ambiguous"])

    epochs_out: list[float] = []
    bad_range: list[int] = []
    for i in range(n):
        ep = _utc_epoch_seconds(years[i], months[i], days[i], hours[i], minutes[i], seconds[i], offsets[i])
        if (not math.isfinite(ep)) or ep < _LOWER_EPOCH or ep >= _UPPER_EPOCH:
            bad_range.append(i)
        epochs_out.append(ep)
    if bad_range:
        return _fallback("invalid", bad_range)

    conventions: list[str] = []
    if any(k == "ymd" for k in kinds):
        conventions.append("ymd")
    if local_indices:
        conventions.append("dmy" if all_dmy else "mdy")

    return {
        "t": epochs_out,
        "status": "date",
        "affected_rows": [],
        "reason": None,
        "date_conventions": conventions,
    }


def interpret_time_column(series: pl.Series) -> dict[str, Any]:
    """Convenience wrapper running `interpret_time_values` directly on a Polars `Series`."""
    return interpret_time_values(series.to_list(), series.dtype)


__all__ = [
    "UNIT_TO_SECONDS",
    "column_meta_to_dict",
    "epoch_seconds_to_iso_utc",
    "epoch_to_datetime_utc",
    "epoch_to_display_utc",
    "epoch_to_iso_utc",
    "format_timestamps_display",
    "format_timestamps_iso_utc",
    "interpret_time_column",
    "interpret_time_values",
    "is_numeric_column",
    "is_temporal_column",
    "make_period_steps",
    "parse_single_timestamp",
    "parse_timestamp_series",
    "series_to_epoch_seconds",
    "series_to_numeric_float",
    "series_to_str_list",
]
