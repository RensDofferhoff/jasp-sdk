# jasp-sdk

Idiomatic Python analysis SDK, column-projection DAG CAS caching, `neo-v2` results builder, `pytest` testing plugin, and interactive developer session attacher for the NEO JASP orchestrator.

- **New to `jasp-sdk`?** Start with the **[10-Minute Python SDK Quickstart](docs/QUICKSTART.md)** (complete analysis, plotting, testing & live-attach walkthrough).
- **For coding agents & contributors:** See [`AGENTS.md`](AGENTS.md) for SDK invariants, step-caching granularity rules, and verification commands.
- **Plotting:** Companion package [`RensDofferhoff/jasp-graphs`](https://github.com/RensDofferhoff/jasp-graphs) ([Plotting Guide](https://github.com/RensDofferhoff/jasp-graphs/blob/main/docs/PLOTTING_GUIDE.md)).
- **Bayesian Core:** Pure-Rust [`jasp-stats/jaspBayesCore`](https://github.com/jasp-stats/jaspBayesCore) (`jaspbayes_rs`).

## Step Caching & Granularity (CAS)

`@jasp.step(cache="auto")` does **not** track coarse UI containers or option-tree layout — it content-addresses each individual function call by `BLAKE3(function, arguments)` (persisting results to `LocalDiskCas` when `cache="always"` or when `cache="auto"` takes `>= 15 ms`).

- **Call order is not in the cache key**, and upstream step outputs passed into downstream steps propagate in O(1) via `STEP_REF:` without re-hashing the object.
- **Caching granularity is controlled purely by where you place the `@jasp.step` boundary.**
- **Loop outside the step for independent items** (e.g. per-variable tables/EMMs in a selected-variables box, or per-tab plots in a tabbed Plot Builder):
  - Put shared upstream work (like fitting a model) in one `@jasp.step`, then loop *outside* a per-item `@jasp.step(fit, item, ...)` for each variable/tab.
  - Reordering or removing items hits 100% cache on untouched items; adding or editing one item recomputes only that item.
  - Pass a per-item column projection (`data.select(item_cols)`) instead of the full dataset so unrelated column edits don't invalidate unaffected items, and keep UI-only metadata (like tab title/index `"Plot 1"`/`"Plot 2"`) out of the step arguments so deleting an earlier tab doesn't bust later tabs' keys.
  - Avoid passing the entire `opts` model or a full list/tab array into a single monolithic `@jasp.step` that loops internally — changing any element of that list would invalidate the whole step.

## Install

From the `python/` workspace (using [`uv`](https://docs.astral.sh/uv/)):

```bash
cd python
uv sync
```

## Attach a Live Python Dev Session (Terminal / VS Code / Positron / PyCharm / Jupyter)

Python counterpart to `jaspRunner::attach_dev_session()` in R/RStudio.

### Terminal

Open JASP Desktop (with **Preferences → Advanced → Developer mode** enabled), then run:

```bash
# Auto-discovers the running orchestrator's local IPC worker endpoint
uv run jasp-dev

# Restrict to a single module
uv run jasp-dev --module jaspTTestsNeo

# Attach straight from an uninstalled local module checkout
uv run jasp-dev --path ./modules/jasp-ttests

# Drop into pdb post-mortem on unhandled analysis exceptions
uv run jasp-dev --pdb

# Remote / Docker / WSL attach (copy TCP URL from Preferences -> Advanced -> Developer mode)
uv run jasp-dev --url tcp://host.docker.internal:9556 --no-ui
```

Press `Ctrl+C` (or Stop in your IDE) to cleanly deregister and detach. Interactive dev sessions:
- Register with `dev=True` and `priority=10`, overriding bundled or user-installed workers.
- Are exempt from orchestrator hang timeouts, so breakpoints can stay paused indefinitely.
- Execute analyses directly on the **main thread** so `breakpoint()`, `pdb`, VS Code `debugpy`, PyCharm, and Jupyter debuggers work natively while a background watcher thread preserves `< 50 ms` cooperative cancellation.
- Run with real `@jasp.step` CAS caching backed by a **fresh per-attach temporary directory** (deleted on detach, logged on every run; pass `--no-cache` to disable).

### VS Code / Positron (F5 Breakpoints)

Add to `.vscode/launch.json`:

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "JASP: Attach Python Dev Worker",
      "type": "debugpy",
      "request": "launch",
      "module": "jasp.dev",
      "args": ["--module", "jaspTTestsNeo"],
      "python": "${workspaceFolder}/.venv/bin/python",
      "console": "integratedTerminal",
      "justMyCode": true
    }
  ]
}
```

*(On Windows, set `"python"` to `"${workspaceFolder}\\.venv\\Scripts\\python.exe"`.)*

Set breakpoints inside any `@jasp.analysis` or `@jasp.step`, press **F5**, and click in JASP Desktop. After editing `.py` files, hit **Restart (`Ctrl+Shift+F5`)** for a fresh process and fresh CAS.

### PyCharm

Create a **Python Run/Debug Configuration** targeting **Module name** `jasp.dev` (Parameters: `--module jaspTTestsNeo`) using your project `.venv`, and press **Debug**.

### Positron Console / Jupyter / IPython

```python
import jasp
from jasp_ttests import MODULE

# Auto-discover all installed modules:
jasp.attach_dev_session()

# Or pass an in-memory JaspModule directly (no editable install needed):
jasp.attach_dev_session(modules=MODULE)
```

## Validate Module Contracts & Run Tests

```bash
uv run jasp-check
uv run pytest
```

See [`../../README.md`](../../README.md) for the full Python module authoring and testing guide.
