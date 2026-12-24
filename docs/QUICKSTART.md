# Python NG SDK Quickstart (`jasp-sdk` + `jasp-graphs`)

Build, plot, test, and live-attach your first NEO JASP Python analysis in 10 minutes.

---

## 1. Install

```bash
# Inside the jasp-desktop workspace:
cd python && uv sync

# Or standalone in any Python >= 3.12 environment:
uv pip install git+https://github.com/RensDofferhoff/jasp-sdk.git
uv pip install git+https://github.com/RensDofferhoff/jasp-graphs.git
```

---

## 2. Minimal Module Layout

```text
jasp-my-module/
├── pyproject.toml
├── src/jasp_my_module/
│   ├── __init__.py                    # exports MODULE = JaspModule(...)
│   ├── mean_diff.py                   # @jasp.step + @jasp.analysis
│   └── jaspMyModuleNeo/               # leaf dir name MUST match MODULE.name!
│       ├── jasp-module.json
│       ├── Description.qml
│       ├── icons/
│       └── qml/MeanDiff.qml
└── tests/
    └── test_mean_diff.py
```

**`pyproject.toml` (entry point registration):**
```toml
[project]
name = "jasp-my-module"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["jasp-sdk", "jasp-graphs", "numpy>=2.0", "polars>=1.15", "scipy>=1.14"]

[project.entry-points."jasp.modules"]
jasp_my_module = "jasp_my_module:MODULE"
```

**`jaspMyModuleNeo/jasp-module.json`:**
```json
{
  "manifest_version": 1,
  "name": "jaspMyModuleNeo",
  "title": "My Module (NEO)",
  "version": "0.1.0",
  "runtime": "python",
  "package": "jasp_my_module",
  "protocol_version": 1,
  "ui_api": 1,
  "analyses": ["MeanDiff"]
}
```

---

## 3. Write Your First Analysis (`mean_diff.py`)

```python
from __future__ import annotations
from typing import Any
import altair as alt
import numpy as np
import polars as pl
from pydantic import Field, field_validator
from scipy import stats

import jasp
import jasp_graphs as jg


# 1. Typed options (camelCase QML aliases; unwrap QML {value, types} wrappers)
class MeanDiffOptions(jasp.OptionsModel):
    dependent: str = ""
    group: str = ""
    show_raincloud: bool = True
    show_custom_plot: bool = False
    color_palette: str = "colorblind"

    @field_validator("dependent", "group", mode="before")
    @classmethod
    def _unwrap_qml_var(cls, v: Any) -> str:
        if isinstance(v, dict):
            v = v.get("value", "")
        if isinstance(v, list):
            v = v[0] if v else ""
        return str(v or "")


# 2. Cached compute step: pass ONLY projected DatasetView + scalar params
@jasp.step(cache="auto", max_rows=500_000)
def fit_welch(view: jasp.DatasetView, dep: str, grp: str) -> dict[str, Any]:
    df = view.to_polars(include_row_id=True).drop_nulls([dep, grp])
    levels = jasp.factor_levels(df[grp])  # preserves Arrow Dictionary level order!
    if len(levels) != 2:
        raise ValueError(f"Expected 2 groups, found {len(levels)}.")

    g1 = df.filter(pl.col(grp).cast(pl.Utf8) == levels[0])[dep].to_numpy()
    g2 = df.filter(pl.col(grp).cast(pl.Utf8) == levels[1])[dep].to_numpy()
    res = stats.ttest_ind(g1, g2, equal_var=False)
    return {
        "levels": levels,
        "t": float(res.statistic),
        "df": float(res.df),
        "p": float(res.pvalue),
        "diff": float(np.mean(g1) - np.mean(g2)),
        "groups": df[grp].cast(pl.Utf8).to_list(),
        "values": df[dep].to_numpy(),
        "row_ids": df["__row_id"].to_list(),
    }


# 3. Declarative analysis returning a neo-v2 Report
@jasp.analysis("MeanDiff")
def mean_diff(data: jasp.Dataset, opts: MeanDiffOptions) -> jasp.Report:
    report = jasp.Report()
    if not opts.dependent or not opts.group:
        return report

    # Project ONLY needed columns so edits to unrelated columns hit CAS in <1 ms
    view = data.select([opts.dependent, opts.group])
    fit = fit_welch(view, opts.dependent, opts.group)

    dep_label = data.display_name(opts.dependent)
    grp_label = data.display_name(opts.group)

    report.table(
        "welch_table",
        "Welch Two-Sample t-Test",
        columns=[
            jasp.TableColumn("variable", "Variable", type="string"),
            jasp.TableColumn("t", "t", type="number"),
            jasp.TableColumn("df", "df", type="number"),
            jasp.TableColumn("p", "p", type="pvalue"),
            jasp.TableColumn("diff", "Mean Difference", type="number"),
        ],
        rows=[{
            "variable": dep_label,
            "t": fit["t"],
            "df": fit["df"],
            "p": fit["p"],
            "diff": fit["diff"],
        }],
        footnotes=[jasp.Footnote("fn_welch", "Welch unequal-variances t-test.")],
    )

    # Canonical plot from jasp-graphs (1 call: APA theme, Plot Editor, _row_id brushing)
    if opts.show_raincloud:
        chart = jg.raincloud(
            groups=fit["groups"],
            values=fit["values"],
            row_ids=fit["row_ids"],
            group_order=fit["levels"],       # preserves exact factor level order
            group_label=grp_label,
            value_label=dep_label,
            color_palette=opts.color_palette,
            selectable=True,
        )
        report.plot("raincloud", f"{dep_label} by {grp_label}", chart)

    # Custom Altair / Vega-Lite v6 plot (same theming, zoom, Plot Editor & brushing!)
    if opts.show_custom_plot:
        pts = pl.DataFrame({
            "group": fit["groups"],
            "value": fit["values"],
            "_row_id": fit["row_ids"],
        })
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        custom = (
            alt.Chart(pts)
            .mark_circle(size=55, clip=True)
            .encode(
                x=alt.X("group:N", title=grp_label, sort=fit["levels"]),
                y=alt.Y("value:Q", title=dep_label),
                opacity=alt.condition(sel, alt.value(0.85), alt.value(0.2)),
                tooltip=["group:N", alt.Tooltip("value:Q", format=".3f")],
            )
            .add_params(sel)
            .properties(width=420, height=300)
        )
        report.plot("custom_strip", "Custom Strip Plot", custom)

    return report
```

Register in `src/jasp_my_module/__init__.py`:
```python
from pathlib import Path
import jasp
from .mean_diff import mean_diff

MODULE = jasp.JaspModule(
    name="jaspMyModuleNeo",
    version="0.1.0",
    analyses={"MeanDiff": mean_diff},
    ui_dir=Path(__file__).parent / "jaspMyModuleNeo",
)
```

### Controlling Cache Granularity: Loop Outside `@jasp.step`

`@jasp.step` caches each individual call by `BLAKE3(function, arguments)` with **no call-order index in the key** and **O(1) `STEP_REF:` tracking** for upstream step outputs. You choose which computations cache together vs. independently simply by where you place the `@jasp.step` boundary:

```python
@jasp.step(cache="auto")
def fit_shared_model(view: jasp.DatasetView, outcome: str, predictors: tuple[str, ...]):
    ...  # cached once as a shared upstream unit

@jasp.step(cache="auto")
def compute_item_emm(fit, var: str, sd_factor: float):
    ...  # keyed by (STEP_REF(fit), var, sd_factor) — order-independent!

@jasp.analysis("MyAnalysis")
def my_analysis(data: jasp.Dataset, opts: MyOptions) -> jasp.Report:
    fit = fit_shared_model(data.select([opts.outcome, *opts.predictors]), opts.outcome, tuple(opts.predictors))

    # Loop OUTSIDE the step so reordering/removing/adding selected variables
    # or editing one Plot Builder tab never recomputes untouched items:
    results = [compute_item_emm(fit, v, opts.sd_factor) for v in opts.selected_variables]
    ...
```

- **Selected variables / contrasts:** Reordering `[A, B]` → `[B, A]` or removing `B` hits 100% cache on untouched items; adding `C` computes only `C`.
- **Multi-tab UIs (e.g. Plot Builder):** Loop over `opts.plot_tabs` outside a per-tab `@jasp.step(data.select(tab_cols), tab_spec)` — editing Tab 2 never recomputes Tab 1, and stripping UI-only fields (like auto-numbered `"Plot 1"`/`"Plot 2"` tab titles) keeps later tabs cached even if an earlier tab is deleted.
- **Avoid monolithic steps:** Do **not** pass the entire `opts` object or a whole list/tab array into one `@jasp.step` that loops internally, or changing any single element will invalidate the whole step.

### Emitting Invisible Machine-Readable Data (`export=` & `report.data()`)

To make structured summaries available to NEO R Syntax (`jasp`), Autostat Report scripts, and AI/MCP tools without rendering extra UI clutter, emit invisible payloads on any node (`export={...}`) or as standalone `DataNode`s (`report.data(...)`):

```python
# 1. Attach plot/table summary metadata directly to the node that computed it:
report.plot(
    "raincloud",
    f"{dep_label} by {grp_label}",
    chart,
    export={
        "variable": dep_label,   # always use data.display_name(), never raw D11 tokens
        "group": grp_label,
        "meanDiff": fit["diff"],
        "pValue": fit["p"],
    },
)

# 2. Emit analysis-wide state (not tied to any single plot/table) as a DataNode:
report.data(
    "assumptions",
    data={"normality_violated": False, "recommended_test": "welch"},
)

# 3. For large tables, matrices, or posterior draws, pass `df=` to auto-write
#    an LZ4 Arrow IPC sidecar (`dataRef`) instead of bloating `results.json`:
report.data("posterior_draws", data={"n_draws": draws_df.height}, df=draws_df)
```

- `@jasp/results-ui` and HTML/APA exports ignore both `export` and `DataNode`, while `results.json` and `.jasp` v7 preserve them verbatim.
- Keep inline JSON compact (`<= ~100 KB`); IEEE-754 special floats (`NaN`, `±Inf`) are sanitized automatically, and `assert_no_leaked_tokens(doc, check_ids=True)` validates `export` and `DataNode.data` for leaked D11 tokens.
- In unit tests, inspect them with `r1.plot("raincloud").export` and `r1.data("assumptions").data`.

---

## 4. How Plotting Works (`jasp-graphs` + `@jasp/results-ui`)

NEO separates **statistical geometry** (backend) from **theming and interactive editing** (frontend):

- **Your Python module (`jasp-graphs` / Altair)** emits **theme-free Vega-Lite v6 JSON**.
  - Never hardcode fonts, backgrounds, or `jasp_zoom` — `@jasp/results-ui` injects APA Light/Dark/Compact themes, interactive zoom/pan, and live Plot Editor controls (axis ranges, custom ticks, decimals/sig-digits, tick angles, label elide/truncate, reference lines) in `< 16 ms` without re-running Python.
  - Always set `clip=True` on curves, ribbons, and point layers so user zoom/axis-range edits stay inside the axes.
  - Pass `row_ids=df["__row_id"].to_list()` + `selectable=True` (or attach `_row_id` + `jasp_select` on custom Altair charts) to enable point brushing → **Exclude / Subset Filter** in JASP Desktop.
  - Datasets with **`> 3,000` rows** are automatically written by `report.plot()` to uncompressed `.arrow` IPC sidecars and rendered via WebGPU/Canvas in the frontend.
- See the full chart catalog & cookbook in [`jasp-graphs/docs/PLOTTING_GUIDE.md`](https://github.com/RensDofferhoff/jasp-graphs/blob/main/docs/PLOTTING_GUIDE.md).

---

## 5. Test & Live-Attach

```python
# tests/test_mean_diff.py (uses built-in jasp pytest plugin)
import polars as pl
import jasp
from jasp.testing import assert_no_leaked_tokens, make_encoded_dataset
from jasp_my_module.mean_diff import mean_diff


def test_mean_diff_with_d11_and_cas(jasp_run, tmp_path):
    df = pl.DataFrame({"score": [1.0, 2.0, 3.0, 5.0, 6.0, 7.0], "grp": ["A", "A", "A", "B", "B", "B"]})
    ds = make_encoded_dataset(df, tmp_path)  # encodes column names as jasp_enc_hex_..._end
    opts = {"dependent": ds.columns[0], "group": ds.columns[1], "showRaincloud": True}

    r1 = jasp_run(mean_diff, ds, opts)
    assert_no_leaked_tokens(r1.document, check_ids=True)
    assert r1.table("welch_table").rows[0]["p"] < 0.05

    # Re-run with identical data+options hits LocalDiskCas
    r2 = jasp_run(mean_diff, ds, opts)
    assert r2.step_stats.hits >= 1
```

```bash
# 1. Offline tests & static QML option verification
pytest tests
jasp-check -m jasp_my_module:MODULE --check-qml-options

# 2. Live-attach to a running JASP Desktop (with breakpoints/pdb!)
jasp-dev --path ./jasp-my-module --pdb

# 3. Full headless E2E through real QML + Node Vega-Lite v6 check
jasp-test-headless -p ./jasp-my-module --mode both
```
