"""Declarative backend-owned column constraints and structured option validation errors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, overload

import polars as pl
from pydantic import BaseModel, Field
from pydantic.fields import FieldInfo

from .data import Dataset, factor_levels

_COL_CONSTRAINTS_KEY = "jasp_col_constraints"


@dataclass(frozen=True)
class ColumnConstraints:
    """Declarative column validation rules evaluated lazily against projected filtered data."""

    min_levels: int | None = None
    max_levels: int | None = None
    min_numeric_levels: int | None = None
    max_numeric_levels: int | None = None
    min_non_missing: int | None = None
    non_negative: bool = False
    positive: bool = False
    dataset_slot: str | None = None

    @property
    def has_constraints(self) -> bool:
        return (
            self.min_levels is not None
            or self.max_levels is not None
            or self.min_numeric_levels is not None
            or self.max_numeric_levels is not None
            or self.min_non_missing is not None
            or self.non_negative
            or self.positive
        )


def _merge_constraints_extra(
    field_kwargs: dict[str, Any],
    constraints: ColumnConstraints,
) -> dict[str, Any]:
    user_extra = field_kwargs.pop("json_schema_extra", None)
    if user_extra is None:
        return {_COL_CONSTRAINTS_KEY: constraints}
    if isinstance(user_extra, Mapping):
        merged = dict(user_extra)
        merged[_COL_CONSTRAINTS_KEY] = constraints
        return merged
    raise TypeError(
        "json_schema_extra must be a dict/mapping when used with jasp.Var or jasp.Vars"
    )


def Var(
    default: str = "",
    *,
    alias: str | None = None,
    min_levels: int | None = None,
    max_levels: int | None = None,
    min_numeric_levels: int | None = None,
    max_numeric_levels: int | None = None,
    min_non_missing: int | None = None,
    non_negative: bool = False,
    positive: bool = False,
    dataset_slot: str | None = None,
    **field_kwargs: Any,
) -> Any:
    """Declare a single-variable Pydantic option field with optional backend column constraints."""
    constraints = ColumnConstraints(
        min_levels=min_levels,
        max_levels=max_levels,
        min_numeric_levels=min_numeric_levels,
        max_numeric_levels=max_numeric_levels,
        min_non_missing=min_non_missing,
        non_negative=non_negative,
        positive=positive,
        dataset_slot=dataset_slot,
    )
    extra = _merge_constraints_extra(field_kwargs, constraints)
    return Field(default=default, alias=alias, json_schema_extra=extra, **field_kwargs)


def Vars(
    default: Sequence[str] | None = None,
    *,
    alias: str | None = None,
    min_levels: int | None = None,
    max_levels: int | None = None,
    min_numeric_levels: int | None = None,
    max_numeric_levels: int | None = None,
    min_non_missing: int | None = None,
    non_negative: bool = False,
    positive: bool = False,
    dataset_slot: str | None = None,
    **field_kwargs: Any,
) -> Any:
    """Declare a multi-variable Pydantic option field with optional backend column constraints."""
    constraints = ColumnConstraints(
        min_levels=min_levels,
        max_levels=max_levels,
        min_numeric_levels=min_numeric_levels,
        max_numeric_levels=max_numeric_levels,
        min_non_missing=min_non_missing,
        non_negative=non_negative,
        positive=positive,
        dataset_slot=dataset_slot,
    )
    extra = _merge_constraints_extra(field_kwargs, constraints)
    if default is None:
        factory: Any = list
    elif isinstance(default, str):
        default_tuple = (default,)
        factory = lambda _d=default_tuple: list(_d)  # noqa: E731
    else:
        default_tuple = tuple(default)
        factory = lambda _d=default_tuple: list(_d)  # noqa: E731
    return Field(default_factory=factory, alias=alias, json_schema_extra=extra, **field_kwargs)


@dataclass(frozen=True)
class OptionError:
    """Structured option-level validation error emitted on wire `validationError` payloads."""

    option: str
    message: str
    variable: str | None = None
    code: str | None = None

    def to_wire_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "option": self.option,
            "message": self.message,
        }
        if self.variable is not None:
            out["variable"] = self.variable
        if self.code is not None:
            out["code"] = self.code
        return out


class OptionValidationError(ValueError):
    """Structured validation error carrying one or more option-targeted `OptionError` entries."""

    errors: list[OptionError]

    @overload
    def __init__(self, errors: Sequence[OptionError]) -> None: ...

    @overload
    def __init__(
        self,
        message: str,
        *,
        option: str | None = None,
        variable: str | None = None,
        code: str | None = None,
    ) -> None: ...

    def __init__(
        self,
        errors_or_message: Sequence[OptionError] | OptionError | str,
        *,
        option: str | None = None,
        variable: str | None = None,
        code: str | None = None,
    ) -> None:
        if isinstance(errors_or_message, str):
            self.errors = [
                OptionError(
                    option=option or "",
                    message=errors_or_message,
                    variable=variable,
                    code=code,
                )
            ]
            super().__init__(errors_or_message)
        elif isinstance(errors_or_message, OptionError):
            self.errors = [errors_or_message]
            super().__init__(errors_or_message.message)
        else:
            err_list = list(errors_or_message)
            for item in err_list:
                if not isinstance(item, OptionError):
                    raise TypeError(
                        f"OptionValidationError expects OptionError items, got {type(item).__name__}"
                    )
            self.errors = err_list
            super().__init__("\n".join(e.message for e in self.errors))


def _field_qml_option_name(field_name: str, field_info: FieldInfo) -> str:
    if isinstance(field_info.alias, str) and field_info.alias:
        return field_info.alias
    if isinstance(field_info.validation_alias, str) and field_info.validation_alias:
        return field_info.validation_alias
    return field_name


def _extract_assigned_columns(raw_val: Any) -> list[str]:
    if raw_val is None:
        return []
    if isinstance(raw_val, Mapping) and "value" in raw_val and "types" in raw_val:
        raw_val = raw_val["value"]
    if isinstance(raw_val, str):
        return [raw_val] if raw_val else []
    if isinstance(raw_val, Sequence) and not isinstance(raw_val, (bytes, bytearray)):
        return [item for item in raw_val if isinstance(item, str) and item]
    return []


def _count_levels(series: pl.Series) -> int:
    dtype = series.dtype
    if isinstance(dtype, (pl.Enum, pl.Categorical)):
        return len(factor_levels(series, observed_only=True))
    if dtype.is_float():
        return int(series.drop_nulls().drop_nans().n_unique())
    return int(series.drop_nulls().n_unique())


def _extract_finite_numeric(series: pl.Series) -> pl.Series:
    dtype = series.dtype
    if dtype.is_numeric():
        f = series.cast(pl.Float64).drop_nulls()
    elif isinstance(dtype, (pl.Enum, pl.Categorical)) or dtype == pl.String:
        f = (
            series.cast(pl.String)
            .str.strip_chars()
            .cast(pl.Float64, strict=False)
            .drop_nulls()
        )
    else:
        return pl.Series(series.name, [], dtype=pl.Float64)
    if f.len() == 0:
        return f
    return f.filter(f.is_finite())


def _count_non_missing(series: pl.Series) -> int:
    if series.dtype.is_float():
        non_null = series.drop_nulls()
        if non_null.len() == 0:
            return 0
        return int(non_null.filter(non_null.is_finite()).len())
    return int(series.len() - series.null_count())


def _check_series_constraints(
    series: pl.Series,
    *,
    opt_name: str,
    display: str,
    constraints: ColumnConstraints,
) -> list[OptionError]:
    errors: list[OptionError] = []

    if constraints.min_levels is not None or constraints.max_levels is not None:
        actual = _count_levels(series)
        if constraints.min_levels is not None and actual < constraints.min_levels:
            errors.append(
                OptionError(
                    option=opt_name,
                    message=(
                        f"Minimum number of levels is {constraints.min_levels}. "
                        f"Variable {display} has only {actual} "
                        f"{'level' if actual == 1 else 'levels'}."
                    ),
                    variable=display,
                    code="min_levels",
                )
            )
        if constraints.max_levels is not None and actual > constraints.max_levels:
            errors.append(
                OptionError(
                    option=opt_name,
                    message=(
                        f"Maximum number of levels is {constraints.max_levels}. "
                        f"Variable {display} has {actual} levels."
                    ),
                    variable=display,
                    code="max_levels",
                )
            )

    need_numeric = (
        constraints.min_numeric_levels is not None
        or constraints.max_numeric_levels is not None
        or constraints.non_negative
        or constraints.positive
    )
    finite_num: pl.Series | None = _extract_finite_numeric(series) if need_numeric else None

    if constraints.min_numeric_levels is not None or constraints.max_numeric_levels is not None:
        assert finite_num is not None
        actual_num = int(finite_num.n_unique())
        if (
            constraints.min_numeric_levels is not None
            and actual_num < constraints.min_numeric_levels
        ):
            errors.append(
                OptionError(
                    option=opt_name,
                    message=(
                        f"Minimum number of numeric values is {constraints.min_numeric_levels}. "
                        f"Variable {display} has only {actual_num} different numeric values."
                    ),
                    variable=display,
                    code="min_numeric_levels",
                )
            )
        if (
            constraints.max_numeric_levels is not None
            and actual_num > constraints.max_numeric_levels
        ):
            errors.append(
                OptionError(
                    option=opt_name,
                    message=(
                        f"Maximum number of numeric values is {constraints.max_numeric_levels}. "
                        f"Variable {display} has {actual_num} different numeric values."
                    ),
                    variable=display,
                    code="max_numeric_levels",
                )
            )

    if constraints.min_non_missing is not None:
        actual_obs = _count_non_missing(series)
        if actual_obs < constraints.min_non_missing:
            errors.append(
                OptionError(
                    option=opt_name,
                    message=(
                        f"Minimum number of non-missing observations is "
                        f"{constraints.min_non_missing}. Variable {display} has only "
                        f"{actual_obs} non-missing "
                        f"{'observation' if actual_obs == 1 else 'observations'}."
                    ),
                    variable=display,
                    code="min_non_missing",
                )
            )

    if constraints.non_negative or constraints.positive:
        assert finite_num is not None
        if finite_num.len() > 0:
            raw_min = finite_num.min()
            if raw_min is not None:
                min_val = float(raw_min)  # type: ignore[arg-type]
                if min_val == 0.0:
                    min_val = 0.0
                if constraints.positive and min_val <= 0.0:
                    errors.append(
                        OptionError(
                            option=opt_name,
                            message=(
                                f"Variable {display} must contain only positive values "
                                f"(minimum is {min_val:g})."
                            ),
                            variable=display,
                            code="positive",
                        )
                    )
                elif constraints.non_negative and min_val < 0.0:
                    errors.append(
                        OptionError(
                            option=opt_name,
                            message=(
                                f"Variable {display} must contain only non-negative values "
                                f"(minimum is {min_val:g})."
                            ),
                            variable=display,
                            code="non_negative",
                        )
                    )

    return errors


def validate_column_constraints(
    opts_obj: BaseModel,
    *,
    primary_dataset: Dataset | None,
    slot_datasets: Mapping[str, Dataset],
) -> None:
    """Validate declarative `ColumnConstraints` declared via `jasp.Var` / `jasp.Vars`.

    Reads only assigned constrained columns lazily via `Dataset.select(...)`, collects all
    violations across fields, and raises `OptionValidationError` if any constraint fails.
    Empty slots (`""` or `[]`) and columns absent from the target dataset never fail.
    """
    checks: list[tuple[str, ColumnConstraints, Dataset, str, str]] = []
    ds_by_id: dict[int, Dataset] = {}
    phys_cols_by_ds: dict[int, list[str]] = {}
    phys_seen_by_ds: dict[int, set[str]] = {}
    available_cols_cache: dict[int, set[str]] = {}

    for field_name, field_info in type(opts_obj).model_fields.items():
        extra = field_info.json_schema_extra
        if not isinstance(extra, Mapping):
            continue
        constraints = extra.get(_COL_CONSTRAINTS_KEY)
        if not isinstance(constraints, ColumnConstraints) or not constraints.has_constraints:
            continue

        target_ds = (
            slot_datasets[constraints.dataset_slot]
            if (constraints.dataset_slot and constraints.dataset_slot in slot_datasets)
            else primary_dataset
        )
        if target_ds is None:
            continue

        cols = _extract_assigned_columns(getattr(opts_obj, field_name, None))
        if not cols:
            continue

        ds_key = id(target_ds)
        avail = available_cols_cache.get(ds_key)
        if avail is None:
            avail = set(target_ds.columns)
            available_cols_cache[ds_key] = avail

        opt_name = _field_qml_option_name(field_name, field_info)
        seen_in_field: set[str] = set()
        for col in cols:
            if not col or col not in avail:
                continue
            phys = target_ds.fingerprints.resolve_physical(col)
            if phys in seen_in_field:
                continue
            seen_in_field.add(phys)
            checks.append((opt_name, constraints, target_ds, col, phys))
            if ds_key not in ds_by_id:
                ds_by_id[ds_key] = target_ds
                phys_cols_by_ds[ds_key] = []
                phys_seen_by_ds[ds_key] = set()
            if phys not in phys_seen_by_ds[ds_key]:
                phys_seen_by_ds[ds_key].add(phys)
                phys_cols_by_ds[ds_key].append(phys)

    if not checks:
        return

    frames_by_ds: dict[int, pl.DataFrame] = {}
    for ds_key, ds in ds_by_id.items():
        frames_by_ds[ds_key] = ds.select(phys_cols_by_ds[ds_key]).to_polars()

    errors: list[OptionError] = []
    for opt_name, constraints, target_ds, col, phys in checks:
        series = frames_by_ds[id(target_ds)].get_column(phys)
        display = target_ds.display_name(col)
        errors.extend(
            _check_series_constraints(
                series,
                opt_name=opt_name,
                display=display,
                constraints=constraints,
            )
        )

    if errors:
        raise OptionValidationError(errors)
