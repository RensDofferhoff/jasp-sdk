# `jasp-sdk` — Agent & Contributor Guidelines

Read [`docs/QUICKSTART.md`](docs/QUICKSTART.md) for a full end-to-end example and [`README.md`](README.md) for live-attach and CLI usage.

## 1. Step Caching Boundaries (`@jasp.step` / CAS) — CRITICAL

`jasp-sdk` uses a content-addressed BLAKE3 step cache (`LocalDiskCas`, default `cache="auto"`, `15 ms` threshold, `64 MiB` auto cap). Each call is keyed solely by `(module.qualname, version, args, kwargs)` — **never** by call order or UI container hierarchy. Upstream step outputs passed downstream are referenced in O(1) via `STEP_REF:` (`id(obj)`).

**Always design caching boundaries around independent units of work:**

1. **Loop *outside* `@jasp.step` for independent items.**
   - Whenever an option contains a list of independent variables, contrasts, plots, or tabs (e.g., Selected Variables, Plot Builder tabs, per-variable diagnostics):
     - Compute shared upstream work (such as a model fit) in one `@jasp.step`.
     - Put the per-item computation in its own `@jasp.step` taking **one item** (`fit, var, ...` or `view, tab_config`) and loop over the list *outside* the step in the `@jasp.analysis` entrypoint.
   - Reordering `[A, B]` → `[B, A]` or deleting `B` then hits 100% cache on untouched items, and adding/editing one item recomputes only that item.
   - **Never** pass the whole `OptionsModel` or a whole list/tab array into a single monolithic `@jasp.step` that loops internally — editing any single element or reordering the list invalidates the entire step.
2. **Project columns per step with `DatasetView`.**
   - Pass `data.select(needed_cols)` (not the full `Dataset` or pre-extracted raw NumPy/Polars arrays) into each `@jasp.step`. `DatasetView` hashes only the selected columns in O(1), so edits to unrelated columns hit cache without reading data from disk.
3. **Strip UI-only metadata from step inputs.**
   - Exclude purely presentational fields (such as auto-numbered tab labels `"Plot 1"` / `"Plot 2"` or display order indices) from compute step arguments so renaming/deleting an earlier tab does not invalidate unchanged later tabs.
4. **Don't decorate trivial data extraction helpers** with `@jasp.step` (raw columns already live in Arrow IPC). Reserve `cache="always"` for seeded stochastic / MCMC steps and expensive intermediates that should persist even if fast or large.

## 2. Other Hard Invariants

- **D11 `_end` column tokens:** Column names arrive as `jasp_enc_hex_<hex>_end`. Decode visible text with `data.display_name(col)` / `data.decode_text(text)` / `jasp.decode(text)`. Never put raw D11 tokens into structural IDs (`node.id`, `column.key`, `footnote.id`, Vega field names). Always verify with `assert_no_leaked_tokens(doc, check_ids=True)` on `make_encoded_dataset(...)`.
- **Factor level ordering:** Never sort categorical levels alphabetically. Extract ordered levels with `jasp.factor_levels(series)` (Arrow `Dictionary` columns are auto-promoted to `pl.Enum`), and pass explicit `factor_levels=` to `jaspbayes_rs` and `group_order=` to `jasp_graphs`.
- **Table cell semantics:** Use `None` (JSON `null`, blank cell) for structurally inapplicable cells; preserve `float("nan")` → `"NaN"` and `±float("inf")` → `"Inf"`/`"-Inf"` for undefined/divergent statistics.
- **QML option envelopes:** `OptionsModel` uses `camelCase` aliases (`extra="ignore"`) and does **not** auto-unwrap QML `{value, types}` envelopes — unwrap variable/term fields in Pydantic validators.
- **Vega-Lite v6 plots:** Emit theme-free specs, never emit `jasp_zoom`, set `clip=True` on curves/ribbons/points, and keep DataFrames attached lazily so `Report.plot()` auto-externalizes `> 3,000`-row tables to Arrow sidecars.
- **Cancellation & limits:** Use `max_rows`/`max_cols`/`max_cells` on `@jasp.step` (or `jasp.check_limit()`) inside `with report.optional(...):` and call `jasp.check_cancelled()` / `jasp.progress(...)` in long loops.

## 3. Verify Commands

```bash
# Run SDK tests (from python/ workspace or standalone venv)
pytest -q packages/jasp-sdk/tests

# Validate a module's manifest, Description.qml, and QML options (must emit 0 warnings)
jasp-check -m <pkg>:MODULE --check-qml-options
```
