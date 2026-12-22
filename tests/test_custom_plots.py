"""Tests for the generalized NEO custom plot recipe system (`jasp.custom_plots`)."""

from __future__ import annotations

import io
import struct
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp
from jasp.worker import execute_plot_render_item


@jasp.plot_recipe(
    "test_svg_diagram",
    format="svg",
    resizable=True,
    params=[
        jasp.plot_param("layout", "Layout", choices=["horizontal", "tree"], default="horizontal"),
        jasp.plot_param("show_weights", "Show weights", default=True),
        jasp.plot_param("accent_color", "Accent color", default="#1D4ED8", color=True),
    ],
)
def _draw_test_svg(args: dict[str, Any], data: dict[str, pl.DataFrame], ctx: jasp.PlotRenderContext) -> str:
    label = str(args.get("label", "Demo"))
    layout = str(ctx.params.get("layout", "horizontal"))
    show_w = bool(ctx.params.get("show_weights", True))
    color = str(ctx.params.get("accent_color", "#1D4ED8"))
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{ctx.width}" height="{ctx.height}" '
        f'viewBox="0 0 {ctx.width} {ctx.height}">'
        f'<rect width="100%" height="100%" fill="{ctx.background}"/>'
        f'<text x="16" y="32" fill="{color}">{label}:{layout}:{int(show_w)}:{ctx.width}x{ctx.height}</text>'
        f"</svg>"
    )


@jasp.plot_recipe(
    "test_png_heatmap",
    format="png",
    resizable=True,
    params=[
        jasp.plot_param("intensity", "Intensity", default=1.0, min=0.2, max=3.0, step=0.2),
    ],
)
def _draw_test_png(args: dict[str, Any], data: dict[str, pl.DataFrame], ctx: jasp.PlotRenderContext) -> bytes:
    pts = data["points"]
    assert isinstance(pts, pl.DataFrame)
    assert pts.height > 0
    w = ctx.pixel_width
    h = ctx.pixel_height
    intensity = float(ctx.params.get("intensity", 1.0))
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = min(255, int(80 * intensity))
    rgba[..., 1] = int(args.get("green", 140))
    rgba[..., 2] = 210
    rgba[..., 3] = 255
    return jasp.rgba_array_to_png(rgba, dpi=ctx.dpi)


@jasp.plot_recipe("test_fixed_badge", format="svg", resizable=False)
def _draw_fixed_badge(args: dict[str, Any], data: dict[str, pl.DataFrame], ctx: jasp.PlotRenderContext) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{ctx.width}" height="{ctx.height}"/>'


def test_svg_and_png_recipes_persist_json_arrow_and_rerender_with_cas(tmp_path: Path) -> None:
    @jasp.analysis("CustomPlotTestAnalysis")
    def _run(opts: jasp.OptionsModel) -> jasp.Report:
        rep = jasp.Report()
        rep.custom_plot(
            "diag",
            "Diagram",
            recipe="test_svg_diagram",
            args={"label": "ModelA"},
            width=480,
            height=320,
        )
        df = pl.DataFrame({"x": [0.1, 0.5, 0.9], "y": [1.0, 2.0, 3.0]})
        rep.custom_plot(
            "heat",
            "Heatmap",
            recipe="test_png_heatmap",
            args={"green": 160},
            data={"points": df},
            width=240,
            height=160,
        )
        rep.custom_plot(
            "badge",
            "Badge",
            recipe="test_fixed_badge",
            args={},
            width=200,
            height=80,
        )
        return rep

    out = jasp.run_analysis(_run, None, {}, output_dir=tmp_path)
    nodes = {n.id: n for n in out.document.nodes}

    diag = nodes["diag"]
    assert isinstance(diag, jasp.CustomPlotNode)
    assert diag.format == "svg"
    assert diag.defaultDpi == 96
    assert diag.recipe is not None
    assert diag.recipe.name == "test_svg_diagram"
    assert diag.recipe.resizable is True
    assert (tmp_path / diag.asset).is_file()
    assert (tmp_path / diag.recipe.argsRef).is_file()
    assert "ModelA:horizontal:1:480x320" in (tmp_path / diag.asset).read_text(encoding="utf-8")

    heat = nodes["heat"]
    assert isinstance(heat, jasp.CustomPlotNode)
    assert heat.format == "png"
    assert heat.defaultDpi == 192
    assert heat.recipe is not None
    assert heat.recipe.resizable is True
    assert heat.recipe.dataRefs is not None and "points" in heat.recipe.dataRefs
    assert (tmp_path / heat.recipe.dataRefs["points"]).is_file()
    init_png = (tmp_path / heat.asset).read_bytes()
    assert init_png.startswith(b"\x89PNG\r\n\x1a\n")
    w_init, h_init = struct.unpack(">II", init_png[16:24])
    assert (w_init, h_init) == (480, 320)

    badge = nodes["badge"]
    assert isinstance(badge, jasp.CustomPlotNode)
    assert badge.recipe is not None
    assert badge.recipe.resizable is False

    # Re-render PNG recipe via worker protocol at 400x300 @ 300 DPI (crisp high-res!)
    mod = jasp.JaspModule(
        name="jaspTestCustom",
        version="0.1.0",
        analyses={"CustomPlotTestAnalysis": _run},
        plot_recipes={"test_svg_diagram": _draw_test_svg, "test_png_heatmap": _draw_test_png},
    )
    pr_work = {
        "kind": "plot_render",
        "output_dir": str(tmp_path),
        "payload": {
            "module": "jaspTestCustom",
            "module_version": "0.1.0",
            "owner_work_id": "a0",
            "owner_revision": 0,
            "node_id": "heat",
            "recipe": "test_png_heatmap",
            "recipe_key": heat.recipe.key,
            "args_ref": heat.recipe.argsRef,
            "data_refs": heat.recipe.dataRefs,
            "format": "png",
            "width": 400,
            "height": 300,
            "dpi": 300,
            "theme": {"mode": "dark"},
            "params": {"intensity": 2.0},
        },
    }
    status, payload, ver = execute_plot_render_item(pr_work, {"jaspTestCustom": mod})
    assert status == "complete"
    assert ver == "0.1.0"
    rendered_png = (tmp_path / payload["asset"]).read_bytes()
    assert rendered_png.startswith(b"\x89PNG\r\n\x1a\n")
    w_hi, h_hi = struct.unpack(">II", rendered_png[16:24])
    assert (w_hi, h_hi) == (int(round(400 * 300 / 96)), int(round(300 * 300 / 96)))

    # Repeat call hits CAS render cache directly.
    asset2, hit = jasp.render_saved_plot_recipe(
        mod.get_plot_recipe("test_png_heatmap"),
        output_dir=tmp_path,
        recipe_key=heat.recipe.key,
        args_ref=heat.recipe.argsRef,
        data_refs=heat.recipe.dataRefs,
        format="png",
        width=400,
        height=300,
        dpi=300,
        theme={"mode": "dark"},
        params={"intensity": 2.0},
    )
    assert hit is True
    assert asset2 == payload["asset"]


def test_custom_plot_rejects_closures_dataframes_in_args_and_path_traversal(tmp_path: Path) -> None:
    rep = jasp.Report()
    with pytest.raises(TypeError, match="closure-free"):
        rep.custom_plot(
            "bad_fn",
            "Bad",
            recipe="test_svg_diagram",
            args={"callback": lambda x: x},
            output_dir=tmp_path,
        )

    with pytest.raises(TypeError, match="Arrow IPC sidecar"):
        rep.custom_plot(
            "bad_df",
            "Bad",
            recipe="test_svg_diagram",
            args={"tbl": pl.DataFrame({"a": [1, 2]})},
            output_dir=tmp_path,
        )

    mod = jasp.JaspModule(
        name="jaspTestCustom",
        version="0.1.0",
        analyses={},
        plot_recipes={"test_svg_diagram": _draw_test_svg},
    )
    status, payload, _ = execute_plot_render_item(
        {
            "kind": "plot_render",
            "output_dir": str(tmp_path),
            "payload": {
                "module": "jaspTestCustom",
                "module_version": "0.1.0",
                "node_id": "diag",
                "recipe": "test_svg_diagram",
                "recipe_key": "k",
                "args_ref": "../escape.json",
                "format": "svg",
                "width": 480,
                "height": 320,
                "dpi": 96,
            },
        },
        {"jaspTestCustom": mod},
    )
    assert status == "fatalError"
    assert "Unsafe" in payload["error"] or "escapes" in payload["error"]


def test_matplotlib_render_helper_duck_typed_figure() -> None:
    calls: dict[str, Any] = {}

    class FakeFigure:
        def set_size_inches(self, w: float, h: float) -> None:
            calls["size_in"] = (w, h)

        def savefig(self, buf: io.BytesIO, **kwargs: Any) -> None:
            calls["kwargs"] = kwargs
            buf.write(b"<svg>fake-mpl</svg>")

    ctx = jasp.PlotRenderContext(width=480, height=288, dpi=300, format="svg", theme={"mode": "dark"})
    raw = jasp.matplotlib_render_helper(FakeFigure(), ctx, close=False)
    assert raw == b"<svg>fake-mpl</svg>"
    assert calls["size_in"] == (5.0, 3.0)
    assert calls["kwargs"]["format"] == "svg"
    assert calls["kwargs"]["dpi"] == 300
    assert calls["kwargs"]["facecolor"] == "#111827"
