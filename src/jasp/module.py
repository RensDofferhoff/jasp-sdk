"""JASP Python module descriptor and standard entry_points discovery."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from importlib.metadata import EntryPoint, entry_points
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


class LazyJaspModule:
    """Zero-import handle for an installed `jasp.modules` entry point.

    Exposes `.name`, `.version`, and `.ui_dir` from distribution metadata and
    `importlib.util.find_spec()` without importing the module's Python code
    (or heavy dependencies like `scikit-learn` / `scipy`) until `.resolve()` or
    an analysis / plot-recipe lookup is performed.
    """

    __slots__ = ("name", "version", "ui_dir", "_entry_point", "_resolved")

    def __init__(
        self,
        *,
        name: str,
        version: str,
        ui_dir: Path | None,
        entry_point: EntryPoint,
    ) -> None:
        self.name = name
        self.version = version
        self.ui_dir = ui_dir
        self._entry_point = entry_point
        self._resolved: JaspModule | None = None

    @property
    def is_loaded(self) -> bool:
        return self._resolved is not None

    def resolve(self) -> JaspModule:
        if self._resolved is None:
            loaded = self._entry_point.load()
            if not isinstance(loaded, JaspModule):
                raise TypeError(
                    f"Entry point '{self._entry_point.name}' ({self._entry_point.value}) "
                    f"did not resolve to a JaspModule (got {type(loaded).__name__})"
                )
            self._resolved = loaded
        return self._resolved

    @property
    def analyses(self) -> dict[str, Callable[..., Report]]:
        return self.resolve().analyses

    @property
    def plot_recipes(self) -> dict[str, Any]:
        return self.resolve().plot_recipes

    @property
    def isolation(self) -> Literal["shared", "isolated"]:
        return self.resolve().isolation

    def get_analysis(self, name: str) -> Callable[..., Report]:
        return self.resolve().get_analysis(name)

    def get_plot_recipe(self, name: str) -> PlotRecipeDefinition:
        return self.resolve().get_plot_recipe(name)

    def options_schema(self, analysis_name: str) -> dict[str, Any]:
        return self.resolve().options_schema(analysis_name)

    def __repr__(self) -> str:
        state = "loaded" if self._resolved is not None else "lazy"
        return f"LazyJaspModule(name={self.name!r}, version={self.version!r}, state={state})"


def _locate_package_ui_dir(module_path: str) -> Path | None:
    """Locate `<pkg_dir>/<ModuleName>/Description.qml` without importing `module_path`.

    Only resolves the top-level package via `importlib.util.find_spec()` so no
    package `__init__.py` is executed during worker startup discovery.
    """
    top_pkg = module_path.split(".", 1)[0].strip()
    if not top_pkg:
        return None
    try:
        spec = importlib.util.find_spec(top_pkg)
    except (ImportError, ValueError, ModuleNotFoundError):
        return None
    if spec is None:
        return None

    pkg_dir: Path | None = None
    if spec.origin:
        pkg_dir = Path(spec.origin).parent
    elif spec.submodule_search_locations:
        first_loc = next(iter(spec.submodule_search_locations), None)
        if first_loc:
            pkg_dir = Path(first_loc)
    if pkg_dir is None or not pkg_dir.is_dir():
        return None

    try:
        matches = [
            child
            for child in sorted(pkg_dir.iterdir())
            if child.is_dir() and (child / "Description.qml").is_file()
        ]
    except OSError:
        return None
    if len(matches) == 1:
        return matches[0]
    return None


def discover_module_handles() -> dict[str, JaspModule | LazyJaspModule]:
    """Discover installed `jasp.modules` lazily with zero eager module imports.

    Modules that ship a `<pkg>/<ModuleName>/Description.qml` directory are
    returned as `LazyJaspModule` handles using distribution metadata (~10 ms
    total for 26+ modules). Headless or custom modules without `Description.qml`
    fall back to eager `ep.load()` so no module is ever missed.
    """
    found: dict[str, JaspModule | LazyJaspModule] = {}
    for ep in sorted(entry_points(group=ENTRY_POINT_GROUP), key=lambda e: e.name):
        ui_dir = _locate_package_ui_dir(ep.module)
        if ui_dir is not None:
            version = ep.dist.version if ep.dist is not None and ep.dist.version else "0.1.0"
            handle = LazyJaspModule(
                name=ui_dir.name,
                version=version,
                ui_dir=ui_dir,
                entry_point=ep,
            )
            found[handle.name] = handle
        else:
            mod = ep.load()
            if isinstance(mod, JaspModule):
                found[mod.name] = mod
    return found


def discover_modules() -> dict[str, JaspModule]:
    """Discover and eagerly load all installed JASP Python modules registered under `jasp.modules`."""
    found: dict[str, JaspModule] = {}
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        mod = ep.load()
        if isinstance(mod, JaspModule):
            found[mod.name] = mod
    return found
