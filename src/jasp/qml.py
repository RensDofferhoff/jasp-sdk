"""Unified QML wire-envelope unwrapping and declarative QML-component option types (`jasp.qml`).

JASP Desktop (`Desktop/jaspclient/jaspclient.cpp`, `QMLComponents/boundcontrols/`,
`Common/columnencoder.cpp`) serializes QML widget values using several wire conventions:
  - Variable/term wrappers: ``{"value": ..., "types": ...[, "optionKey": ...]}``
  - Sibling type arrays: ``"<field>.types": [...]``
  - Non-finite float sentinels: ``{"$jaspFloat": "Inf" | "-Inf" | "NaN"}``
  - ``ComponentsList`` 1-element scalar wrappers: ``["0.5"]``, ``[2]``, ``[]``
  - ``CIField`` / ``PercentField`` values arriving as ``95``, ``"95%"``, or ``0.95``
  - ``FormulaField`` expressions: ``"1/sqrt(2)"``, ``"pi/2"``, ``"-Inf"``, or ``{"value": ..., "raw": ...}``
  - Blank ``""`` / ``None`` / ``[]`` payloads when a user clears a QML numeric/bool control

This module centralizes all wire normalization in two layers:
  1. **Automatic Layer 1** (`normalize_qml_options_input`, invoked by `jasp.OptionsModel`):
     recursively decodes ``$jaspFloat``, unwraps QML envelopes while preserving SEM multi-key
     nodes and capturing declared QML ``types`` onto ``opts.qml_type(...)`` /
     ``opts.qml_types_for(...)``, and applies field-default fallback for cleared QML widgets.
  2. **Declarative Layer 2** (Pydantic v2 `Annotated` widget types):
     ``QmlVar``, ``QmlVars``, ``QmlPairs``, ``QmlStr``, ``QmlBool``, ``QmlInt``,
     ``QmlOptInt``, ``QmlFloat``, ``QmlOptFloat``, ``QmlCI``, ``QmlProportion``,
     ``QmlFormula``, ``QmlFormulaInf``, and ``QmlOptFormula``.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, get_args, get_origin

from pydantic import AliasChoices, BaseModel, BeforeValidator
from pydantic.alias_generators import to_camel
from pydantic_core import PydanticUndefined

from .formula import parse_formula_num

_JASP_FLOAT_KEY = "$jaspFloat"
_ENVELOPE_ALLOWED_KEYS = frozenset({"value", "types", "optionKey", "isList", "raw", "model"})
_ENVELOPE_TRIGGER_KEYS = frozenset({"types", "optionKey", "isList"})
_COL_CONSTRAINTS_KEY = "jasp_col_constraints"

_TRUE_STRINGS = frozenset({"true", "t", "1", "yes", "y", "on"})
_FALSE_STRINGS = frozenset({"false", "f", "0", "no", "n", "off"})


# ── Low-level wire decoders & envelope helpers ───────────────────────────────


def _parse_jasp_float_tag(tag_raw: Any) -> float:
    tag = str(tag_raw).strip().lower()
    if tag in ("inf", "+inf", "infinity", "+infinity", "∞", "+∞"):
        return math.inf
    if tag in ("-inf", "-infinity", "-∞"):
        return -math.inf
    if tag in ("nan", "na", "null"):
        return math.nan
    try:
        return float(tag_raw)
    except (TypeError, ValueError):
        return math.nan


def is_jasp_float_sentinel(val: Any) -> bool:
    """Return True if `val` is a `{"$jaspFloat": ...}` non-finite float sentinel."""
    return isinstance(val, Mapping) and len(val) == 1 and _JASP_FLOAT_KEY in val


def unwrap_jasp_float(val: Any) -> Any:
    """Recursively decode `{"$jaspFloat": "Inf" | "-Inf" | "NaN"}` sentinels in dicts/lists."""
    if isinstance(val, Mapping):
        if len(val) == 1 and _JASP_FLOAT_KEY in val:
            return _parse_jasp_float_tag(val[_JASP_FLOAT_KEY])
        return {k: unwrap_jasp_float(v) for k, v in val.items()}
    if isinstance(val, list):
        return [unwrap_jasp_float(item) for item in val]
    if isinstance(val, tuple):
        return tuple(unwrap_jasp_float(item) for item in val)
    return val


def is_qml_envelope(val: Any) -> bool:
    """Return True when `val` is a QML `{value, types[, optionKey]}` or single-key `{value}` envelope.

    Deliberately returns False for:
      - SEM multi-key nodes (`"optionKey" in val and len(val) > 3`, e.g. carrying `columns`),
      - User row dicts that merely happen to have a `"value"` column (e.g. `{"name": "Mean", "value": 1.5}`).
    """
    if not isinstance(val, Mapping) or "value" not in val:
        return False
    n = len(val)
    if "optionKey" in val and n > 3:
        return False
    if n == 1:
        return True
    keys = set(val.keys())
    if not keys.issubset(_ENVELOPE_ALLOWED_KEYS):
        return False
    if keys & _ENVELOPE_TRIGGER_KEYS:
        return True
    if keys == {"value", "raw"} or keys == {"value", "model"}:
        return True
    return False


def unwrap_qml(val: Any) -> Any:
    """Unwrap QML wire envelopes (`{value, types}`, `{value, optionKey}`, `{$jaspFloat}`) cleanly."""
    cur = val
    for _ in range(8):
        if is_jasp_float_sentinel(cur):
            return _parse_jasp_float_tag(cur[_JASP_FLOAT_KEY])
        if is_qml_envelope(cur):
            cur = cur["value"]
            continue
        break
    return cur


def unwrap_qml_recursive(val: Any) -> Any:
    """Recursively unwrap `$jaspFloat` and QML envelopes through nested lists and dicts."""
    cur = unwrap_qml(val)
    if isinstance(cur, Mapping):
        return {k: unwrap_qml_recursive(v) for k, v in cur.items()}
    if isinstance(cur, list):
        return [unwrap_qml_recursive(item) for item in cur]
    if isinstance(cur, tuple):
        return tuple(unwrap_qml_recursive(item) for item in cur)
    return cur


def unwrap_component_scalar(val: Any) -> Any:
    """Unwrap QML envelopes and `ComponentsList` 1-element list scalar wrappers (`[0.5]` -> `0.5`)."""
    v = unwrap_qml(val)
    for _ in range(8):
        if isinstance(v, (list, tuple)):
            if len(v) == 1:
                v = unwrap_qml(v[0])
                continue
            if len(v) == 0:
                return None
        break
    return v


def _normalize_types_list(raw_types: Any, *, preserve_nested: bool = False) -> list[Any]:
    if raw_types is None:
        return []
    if isinstance(raw_types, str):
        s = raw_types.strip()
        return [s] if s else []
    if isinstance(raw_types, (list, tuple)):
        if preserve_nested:
            return list(raw_types)
        out: list[str] = []
        for item in raw_types:
            if isinstance(item, str):
                out.append(item.strip())
            elif isinstance(item, (list, tuple)):
                for sub in item:
                    if isinstance(sub, str):
                        out.append(sub.strip())
            elif item is not None:
                out.append(str(item).strip())
        return out
    return [str(raw_types).strip()]


def extract_qml_types(
    raw: Any,
    field_name: str | None = None,
    *,
    preserve_nested: bool = False,
) -> list[Any]:
    """Extract declared QML measurement types from an envelope dict or raw options mapping.

    Supports both forms:
      - ``extract_qml_types({"value": ["x"], "types": ["scale"]})`` -> ``["scale"]``
      - ``extract_qml_types(raw_dict, "variables")`` checking ``variables.types``,
        ``variablesTypes``/``variables_types``, and ``raw_dict["variables"]["types"]``
        (also trying camelCase alias if ``field_name`` is snake_case).
    """
    if field_name is None:
        if isinstance(raw, Mapping) and "types" in raw:
            return _normalize_types_list(raw["types"], preserve_nested=preserve_nested)
        return []

    if not isinstance(raw, Mapping):
        return []

    candidates = [field_name]
    camel = to_camel(field_name)
    if camel != field_name:
        candidates.append(camel)

    for key in candidates:
        dotted = f"{key}.types"
        if dotted in raw and raw[dotted] is not None:
            return _normalize_types_list(raw[dotted], preserve_nested=preserve_nested)
        node = raw.get(key)
        if isinstance(node, Mapping) and "types" in node and node["types"] is not None:
            return _normalize_types_list(node["types"], preserve_nested=preserve_nested)
    return []


# ── Typed coercers for every QML widget family ───────────────────────────────


def coerce_single_str(val: Any, default: str = "") -> str:
    """Coerce a single-variable / scalar string QML option (`AssignedVariablesList`, `TextField`)."""
    v = unwrap_component_scalar(val)
    if v is None:
        return default
    if isinstance(v, (list, tuple)):
        for item in v:
            s = coerce_single_str(item, "")
            if s:
                return s
        return default
    if isinstance(v, str):
        return v
    return str(v)


def coerce_str_list(val: Any) -> list[str]:
    """Coerce a multi-variable QML option (`AssignedVariablesList`, `VariablesList`) to `list[str]`."""
    v = unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, (list, tuple)):
        out: list[str] = []
        for item in v:
            u = unwrap_qml(item)
            if isinstance(u, str):
                if u:
                    out.append(u)
            elif u is not None and not isinstance(u, (list, tuple, Mapping)):
                s = str(u)
                if s:
                    out.append(s)
        return out
    return []


def coerce_pairs(val: Any, *, drop_empty: bool = True) -> list[tuple[str, str]]:
    """Coerce a QML `PairsList` / paired `AssignedVariablesList` into `list[tuple[str, str]]`."""
    v = unwrap_qml(val)
    if not isinstance(v, (list, tuple)):
        return []
    pairs: list[tuple[str, str]] = []
    for item in v:
        u = unwrap_qml(item)
        if isinstance(u, (list, tuple)) and len(u) >= 2:
            a = coerce_single_str(u[0], "")
            b = coerce_single_str(u[1], "")
            if not drop_empty or (a and b):
                pairs.append((a, b))
    return pairs


def coerce_bool(val: Any, default: bool = False) -> bool:
    """Coerce a QML `CheckBox` / `GroupBox` value (`bool`, `0`/`1`, `'true'`/`'false'`)."""
    v = unwrap_component_scalar(val)
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        if math.isnan(float(v)):
            return default
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if not s:
            return default
        if s in _TRUE_STRINGS:
            return True
        if s in _FALSE_STRINGS:
            return False
    return default


def coerce_optional_int(val: Any) -> int | None:
    """Coerce a QML `IntegerField` value into `int | None` (`None`/`''`/`bool`/non-finite -> `None`)."""
    v = unwrap_component_scalar(val)
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(round(v)) if math.isfinite(v) else None
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        try:
            f = float(s)
        except ValueError:
            return None
        return int(round(f)) if math.isfinite(f) else None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(round(f)) if math.isfinite(f) else None


def coerce_int(val: Any, default: int = 0) -> int:
    """Coerce a QML `IntegerField` value into `int`, falling back to `default` when blank/invalid."""
    parsed = coerce_optional_int(val)
    return default if parsed is None else parsed


def coerce_optional_float(
    val: Any,
    *,
    allow_inf: bool = True,
    allow_nan: bool = False,
) -> float | None:
    """Coerce a QML `DoubleField` / `BoundTextField` value into `float | None`."""
    v = unwrap_component_scalar(val)
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
    elif isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        low = s.lower()
        if low in ("inf", "+inf", "infinity", "+infinity", "∞", "+∞"):
            f = math.inf
        elif low in ("-inf", "-infinity", "-∞"):
            f = -math.inf
        elif low in ("nan", "na"):
            f = math.nan
        else:
            try:
                f = float(s)
            except ValueError:
                return None
    else:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None

    if math.isnan(f):
        return f if allow_nan else None
    if math.isinf(f) and not allow_inf:
        return None
    return f


def coerce_float(
    val: Any,
    default: float = 0.0,
    *,
    allow_inf: bool = True,
    allow_nan: bool = False,
) -> float:
    """Coerce a QML `DoubleField` value into `float`, falling back to `default` when blank/invalid."""
    parsed = coerce_optional_float(val, allow_inf=allow_inf, allow_nan=allow_nan)
    return default if parsed is None else parsed


def normalize_ci_level(val: Any, default: float = 0.95) -> float:
    """Normalize a QML `CIField` value (`0.95`, `95`, `'95%'`, `{'value': 0.95}`) strictly into `(0, 1)`."""
    v = unwrap_component_scalar(val)
    if isinstance(v, str):
        v = v.strip().rstrip("%").strip()
    f = coerce_optional_float(v, allow_inf=False)
    if f is None or not math.isfinite(f):
        return default
    if 1.0 < f < 100.0:
        f = f / 100.0
    if not (0.0 < f < 1.0):
        return default
    return f


def normalize_proportion(val: Any, default: float = 0.5) -> float:
    """Normalize a QML `PercentField` / opacity / proportion (`50`, `'50%'`, `0.5`) into `[0, 1]`."""
    v = unwrap_component_scalar(val)
    if isinstance(v, str):
        v = v.strip().rstrip("%").strip()
    f = coerce_optional_float(v, allow_inf=False)
    if f is None or not math.isfinite(f) or f < 0.0:
        return default
    if 1.0 < f <= 100.0:
        f = f / 100.0
    if f > 1.0:
        return default
    return f


def coerce_optional_formula(
    val: Any,
    *,
    name: str = "value",
    allow_inf: bool = False,
) -> float | None:
    """Evaluate a QML `FormulaField` via `jasp.formula.parse_formula_num`, returning `None` if blank."""
    v = unwrap_component_scalar(val)
    if v is None:
        return None
    if isinstance(v, str) and not v.strip():
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    return parse_formula_num(v, default=math.nan, name=name, allow_inf=allow_inf)


def coerce_formula(
    val: Any,
    default: float = 0.0,
    *,
    name: str = "value",
    allow_inf: bool = False,
) -> float:
    """Evaluate a QML `FormulaField`, falling back to `default` when blank and raising on bad syntax."""
    parsed = coerce_optional_formula(val, name=name, allow_inf=allow_inf)
    return default if parsed is None else parsed


# ── Declarative Pydantic v2 QML Component Types (Layer 2) ────────────────────


@dataclass(frozen=True)
class _QmlSpec:
    kind: str
    allow_inf: bool = False
    optional: bool = False


def coerce_var_name(val: Any, default: str = "") -> Any:
    """Coerce a single-variable QML slot (`AssignedVariablesList`) without stringifying invalid non-strings."""
    v = unwrap_component_scalar(val)
    if v is None:
        return default
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        for item in v:
            u = unwrap_qml(item)
            if isinstance(u, str) and u:
                return u
        return default
    # Return non-string values untouched so Pydantic surfaces a clean validationError
    return v


def _v_var(v: Any) -> Any:
    return coerce_var_name(v, "")


def _v_vars(v: Any) -> list[str]:
    return coerce_str_list(v)


def _v_pairs(v: Any) -> list[tuple[str, str]]:
    return coerce_pairs(v, drop_empty=True)


def _v_str(v: Any) -> str:
    return coerce_single_str(v, "")


def _v_bool(v: Any) -> bool:
    return coerce_bool(v, False)


def _v_int(v: Any) -> int:
    parsed = coerce_optional_int(v)
    if parsed is None:
        return 0
    return parsed


def _v_opt_int(v: Any) -> int | None:
    return coerce_optional_int(v)


def _v_float(v: Any) -> float:
    parsed = coerce_optional_float(v, allow_inf=True)
    if parsed is None:
        return 0.0
    return parsed


def _v_opt_float(v: Any) -> float | None:
    return coerce_optional_float(v, allow_inf=True)


def _v_ci(v: Any) -> float:
    return normalize_ci_level(v, 0.95)


def _v_proportion(v: Any) -> float:
    return normalize_proportion(v, 0.5)


def _v_formula(v: Any) -> float:
    return coerce_formula(v, 0.0, allow_inf=False)


def _v_formula_inf(v: Any) -> float:
    return coerce_formula(v, 0.0, allow_inf=True)


def _v_opt_formula(v: Any) -> float | None:
    return coerce_optional_formula(v, allow_inf=False)


QmlVar = Annotated[str, _QmlSpec("var"), BeforeValidator(_v_var)]
QmlVars = Annotated[list[str], _QmlSpec("vars"), BeforeValidator(_v_vars)]
QmlPairs = Annotated[list[tuple[str, str]], _QmlSpec("pairs"), BeforeValidator(_v_pairs)]
QmlStr = Annotated[str, _QmlSpec("str"), BeforeValidator(_v_str)]
QmlBool = Annotated[bool, _QmlSpec("bool"), BeforeValidator(_v_bool)]
QmlInt = Annotated[int, _QmlSpec("int"), BeforeValidator(_v_int)]
QmlOptInt = Annotated[int | None, _QmlSpec("int", optional=True), BeforeValidator(_v_opt_int)]
QmlFloat = Annotated[float, _QmlSpec("float", allow_inf=True), BeforeValidator(_v_float)]
QmlOptFloat = Annotated[float | None, _QmlSpec("float", allow_inf=True, optional=True), BeforeValidator(_v_opt_float)]
QmlCI = Annotated[float, _QmlSpec("ci"), BeforeValidator(_v_ci)]
QmlProportion = Annotated[float, _QmlSpec("proportion"), BeforeValidator(_v_proportion)]
QmlFormula = Annotated[float, _QmlSpec("formula", allow_inf=False), BeforeValidator(_v_formula)]
QmlFormulaInf = Annotated[float, _QmlSpec("formula", allow_inf=True), BeforeValidator(_v_formula_inf)]
QmlOptFormula = Annotated[float | None, _QmlSpec("formula", allow_inf=False, optional=True), BeforeValidator(_v_opt_formula)]


# ── Layer 1 Model-Level Pre-Pass for `jasp.OptionsModel` ─────────────────────


@dataclass(frozen=True)
class _FieldPlan:
    field_name: str
    qml_spec: _QmlSpec | None
    has_default: bool
    default_value: Any
    is_var_field: bool
    is_vars_field: bool
    is_literal_field: bool
    has_nested_model: bool


def _extract_qml_spec_from_field(field_info: Any) -> _QmlSpec | None:
    for meta in getattr(field_info, "metadata", ()):
        if isinstance(meta, _QmlSpec):
            return meta
    ann = getattr(field_info, "annotation", None)
    if get_origin(ann) is Annotated:
        for meta in get_args(ann)[1:]:
            if isinstance(meta, _QmlSpec):
                return meta
    return None


def _unwrap_annotated(ann: Any) -> Any:
    while get_origin(ann) is Annotated:
        ann = get_args(ann)[0]
    return ann


def _is_list_str_annotation(ann: Any) -> bool:
    ann = _unwrap_annotated(ann)
    orig = get_origin(ann)
    if orig in (list, Sequence):
        args = get_args(ann)
        return bool(args) and _unwrap_annotated(args[0]) is str
    return False


def _is_literal_annotation(ann: Any) -> bool:
    from typing import Literal, Union
    import types

    ann = _unwrap_annotated(ann)
    orig = get_origin(ann)
    if orig is Literal:
        return True
    if orig in (Union, types.UnionType):
        non_none = [a for a in get_args(ann) if a is not type(None)]
        return len(non_none) == 1 and get_origin(_unwrap_annotated(non_none[0])) is Literal
    return False


def _has_nested_base_model(ann: Any) -> bool:
    from typing import Union
    import types

    ann = _unwrap_annotated(ann)
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        return True
    orig = get_origin(ann)
    if orig in (list, tuple, Sequence, Union, types.UnionType):
        return any(_has_nested_base_model(a) for a in get_args(ann))
    return False


@functools.lru_cache(maxsize=None)
def _build_class_field_plan(
    cls: type[BaseModel],
) -> tuple[dict[str, _FieldPlan], dict[str, str]]:
    """Precompute key -> `_FieldPlan` and `<base_key> -> <explicit_types_field>` once per OptionsModel class."""
    key_map: dict[str, _FieldPlan] = {}
    types_targets: dict[str, str] = {}

    for fname, finfo in cls.model_fields.items():
        spec = _extract_qml_spec_from_field(finfo)
        has_def = finfo.default is not PydanticUndefined
        def_val = finfo.default if has_def else None

        extra = finfo.json_schema_extra
        has_col_constraints = isinstance(extra, Mapping) and _COL_CONSTRAINTS_KEY in extra
        is_vars = bool(has_col_constraints and _is_list_str_annotation(finfo.annotation))
        is_var = bool(has_col_constraints and not is_vars and finfo.annotation is str)

        plan = _FieldPlan(
            field_name=fname,
            qml_spec=spec,
            has_default=has_def,
            default_value=def_val,
            is_var_field=is_var,
            is_vars_field=is_vars,
            is_literal_field=_is_literal_annotation(finfo.annotation),
            has_nested_model=_has_nested_base_model(finfo.annotation),
        )

        aliases: list[str] = [fname]
        if isinstance(finfo.alias, str) and finfo.alias:
            aliases.append(finfo.alias)
        va = finfo.validation_alias
        if isinstance(va, str) and va:
            aliases.append(va)
        elif isinstance(va, AliasChoices):
            for ch in va.choices:
                if isinstance(ch, str) and ch:
                    aliases.append(ch)
        camel = to_camel(fname)
        if camel not in aliases:
            aliases.append(camel)

        for k in aliases:
            key_map[k] = plan

        if fname.endswith("_types") and len(fname) > 6:
            base = fname[:-6]
            types_targets[base] = fname
            types_targets[to_camel(base)] = fname

    return key_map, types_targets


def _apply_field_plan(raw_val: Any, plan: _FieldPlan) -> Any:
    spec = plan.qml_spec
    if spec is None:
        if plan.is_var_field:
            return coerce_var_name(raw_val, plan.default_value if isinstance(plan.default_value, str) else "")
        if plan.is_vars_field:
            return coerce_str_list(raw_val)
        if plan.is_literal_field:
            v = unwrap_component_scalar(raw_val)
            if v is None and plan.has_default:
                return plan.default_value
            return v
        return raw_val

    if spec.optional:
        if spec.kind == "int":
            return coerce_optional_int(raw_val)
        if spec.kind == "float":
            return coerce_optional_float(raw_val, allow_inf=spec.allow_inf)
        if spec.kind == "formula":
            return coerce_optional_formula(raw_val, name=plan.field_name, allow_inf=spec.allow_inf)
        return raw_val

    if spec.kind == "var":
        d = plan.default_value if (plan.has_default and isinstance(plan.default_value, str)) else ""
        return coerce_var_name(raw_val, d)
    if spec.kind == "vars":
        return coerce_str_list(raw_val)
    if spec.kind == "pairs":
        return coerce_pairs(raw_val, drop_empty=True)
    if spec.kind == "str":
        d = plan.default_value if (plan.has_default and isinstance(plan.default_value, str)) else ""
        return coerce_single_str(raw_val, d)
    if spec.kind == "bool":
        d = bool(plan.default_value) if plan.has_default else False
        return coerce_bool(raw_val, d)
    if spec.kind == "int":
        d = int(plan.default_value) if (plan.has_default and isinstance(plan.default_value, (int, float))) else 0
        return coerce_int(raw_val, d)
    if spec.kind == "float":
        d = float(plan.default_value) if (plan.has_default and isinstance(plan.default_value, (int, float))) else 0.0
        return coerce_float(raw_val, d, allow_inf=spec.allow_inf)
    if spec.kind == "ci":
        d = float(plan.default_value) if (plan.has_default and isinstance(plan.default_value, (int, float))) else 0.95
        return normalize_ci_level(raw_val, d)
    if spec.kind == "proportion":
        d = float(plan.default_value) if (plan.has_default and isinstance(plan.default_value, (int, float))) else 0.5
        return normalize_proportion(raw_val, d)
    if spec.kind == "formula":
        d = float(plan.default_value) if (plan.has_default and isinstance(plan.default_value, (int, float))) else 0.0
        return coerce_formula(raw_val, d, name=plan.field_name, allow_inf=spec.allow_inf)
    return raw_val


def normalize_qml_options_input(
    cls: type[BaseModel],
    data: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """Normalize a raw QML options mapping for an `OptionsModel` subclass.

    Returns ``(cleaned_dict, qml_types_map)`` where:
      - ``$jaspFloat`` sentinels and QML ``{value, types[, optionKey]}`` envelopes are unwrapped recursively,
      - ``types`` metadata from both envelopes and flat ``<key>.types`` sibling keys is captured in
        ``qml_types_map`` (indexed by both wire key and Python field name) and copied into any declared
        ``<field>_types`` sibling field if not already provided,
      - ``Qml*`` typed fields cleanly apply widget coercion with per-field default fallback.
    """
    key_map, types_targets = _build_class_field_plan(cls)
    cleaned: dict[str, Any] = {}
    qml_types: dict[str, list[Any]] = {}

    # Pass 1: capture flat "<key>.types" entries first so envelope types can override if both appear.
    for key, val in data.items():
        if isinstance(key, str) and key.endswith(".types") and len(key) > 6:
            base_key = key[:-6]
            t_list = _normalize_types_list(val)
            if t_list:
                qml_types[base_key] = t_list
                plan = key_map.get(base_key)
                if plan is not None:
                    qml_types[plan.field_name] = t_list

    # Pass 2: unwrap wire envelopes & apply per-field QML component plans.
    for key, val in data.items():
        if isinstance(key, str) and key.endswith(".types") and len(key) > 6:
            continue

        if isinstance(val, Mapping) and "types" in val and val["types"] is not None:
            t_list = _normalize_types_list(val["types"])
            if t_list:
                qml_types[key] = t_list
                plan = key_map.get(key)
                if plan is not None:
                    qml_types[plan.field_name] = t_list

        plan = key_map.get(key)
        if plan is not None and plan.has_nested_model:
            # Unwrap only the outer container envelope (e.g. `{"value": [...], "optionKey": ...}`)
            # so nested `OptionsModel` items receive raw dicts and capture their own `_qml_types`.
            unwrapped = unwrap_qml(val)
        else:
            unwrapped = unwrap_qml_recursive(val)
        if plan is not None:
            cleaned[key] = _apply_field_plan(unwrapped, plan)
        else:
            cleaned[key] = unwrapped

    # Pass 3: auto-populate explicit `<field>_types` sibling fields if declared and not explicitly passed.
    for base_key, target_field in types_targets.items():
        if base_key in qml_types:
            target_camel = to_camel(target_field)
            if target_field not in cleaned and target_camel not in cleaned:
                cleaned[target_field] = list(qml_types[base_key])

    return cleaned, qml_types


__all__ = [
    "QmlBool",
    "QmlCI",
    "QmlFloat",
    "QmlFormula",
    "QmlFormulaInf",
    "QmlInt",
    "QmlOptFloat",
    "QmlOptFormula",
    "QmlOptInt",
    "QmlPairs",
    "QmlProportion",
    "QmlStr",
    "QmlVar",
    "QmlVars",
    "coerce_bool",
    "coerce_float",
    "coerce_formula",
    "coerce_int",
    "coerce_optional_float",
    "coerce_optional_formula",
    "coerce_optional_int",
    "coerce_pairs",
    "coerce_single_str",
    "coerce_str_list",
    "extract_qml_types",
    "is_jasp_float_sentinel",
    "is_qml_envelope",
    "normalize_ci_level",
    "normalize_proportion",
    "normalize_qml_options_input",
    "unwrap_component_scalar",
    "unwrap_jasp_float",
    "unwrap_qml",
    "unwrap_qml_recursive",
]
