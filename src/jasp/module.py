"""JASP Python module descriptor and standard entry_points discovery."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Callable, Literal

from .results import Report

ENTRY_POINT_GROUP = "jasp.modules"


@dataclass(frozen=True)
class JaspModule:
    name: str
    version: str
    analyses: dict[str, Callable[..., Report]] = field(default_factory=dict)
    isolation: Literal["shared", "isolated"] = "shared"
    ui_dir: Path | None = None

    def get_analysis(self, name: str) -> Callable[..., Report]:
        if name not in self.analyses:
            raise KeyError(f"Analysis '{name}' not found in module '{self.name}'")
        return self.analyses[name]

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
