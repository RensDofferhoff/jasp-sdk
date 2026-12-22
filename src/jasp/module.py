"""JASP Python module descriptor and standard entry_points discovery."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Callable, Literal

from .custom_plots import PlotRecipeDefinition, get_registered_plot_recipe
from .results import Report

ENTRY_POINT_GROUP = "jasp.modules"


def _normalize_plot_recipes(
    raw: dict[str, Any] | list[Any] | tuple[Any, ...] | None,
) -> dict[str, PlotRecipeDefinition]:
    out: dict[str, PlotRecipeDefinition] = {}
    if not raw:
        return out
    items = raw.items() if isinstance(raw, dict) else ((None, v) for v in raw)
    for explicit_name, obj in items:
        if isinstance(obj, PlotRecipeDefinition):
            defn = obj
        else:
            defn = getattr(obj, "__jasp_plot_recipe__", None)
            if not isinstance(defn, PlotRecipeDefinition):
                if callable(obj) and explicit_name:
                    defn = PlotRecipeDefinition(name=str(explicit_name), fn=obj)
                else:
                    raise TypeError(
                        f"plot_recipes entry {explicit_name or obj!r} must be decorated with @jasp.plot_recipe(...)"
                    )
        key = str(explicit_name) if explicit_name else defn.name
        out[key] = defn
    return out


@dataclass(frozen=True)
class JaspModule:
    name: str
    version: str
    analyses: dict[str, Callable[..., Report]] = field(default_factory=dict)
    plot_recipes: dict[str, Any] = field(default_factory=dict)
    isolation: Literal["shared", "isolated"] = "shared"
    ui_dir: Path | None = None

    def get_analysis(self, name: str) -> Callable[..., Report]:
        if name not in self.analyses:
            raise KeyError(f"Analysis '{name}' not found in module '{self.name}'")
        return self.analyses[name]

    def get_plot_recipe(self, name: str) -> PlotRecipeDefinition:
        recipes = _normalize_plot_recipes(self.plot_recipes)
        if name in recipes:
            return recipes[name]
        fallback = get_registered_plot_recipe(name)
        if fallback is not None:
            return fallback
        raise KeyError(f"Plot recipe '{name}' not found in module '{self.name}'")

    def options_schema(self, analysis_name: str) -> dict[str, Any]:
        fn = self.get_analysis(analysis_name)
        spec = getattr(fn, "__jasp_analysis__", None)
        if spec is None or spec.options_model is None:
            return {}
        return spec.options_model.model_json_schema()


def discover_modules() -> dict[str, JaspModule]:
    """Discover all installed JASP Python modules registered under `jasp.modules`."""
    found: dict[str, JaspModule] = {}
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        mod = ep.load()
        if isinstance(mod, JaspModule):
            found[mod.name] = mod
    return found
