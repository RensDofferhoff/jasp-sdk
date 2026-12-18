"""Auto-loaded pytest11 plugin for `jasp-sdk` providing `jasp_cas`, `jasp_run`, and `--jasp-update-snapshots`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import polars as pl
import pytest
from pydantic import BaseModel

from .cache import LocalDiskCas, StepCache
from .data import Dataset
from .results import Report
from .testing import TestRunResult, run as _testing_run


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("jasp", "JASP analysis testing helpers")
    group.addoption(
        "--jasp-update-snapshots",
        action="store_true",
        default=False,
        help="Create or update JSON golden snapshots verified with jasp.testing.assert_snapshot_close.",
    )


@pytest.fixture
def jasp_update_snapshots(request: pytest.FixtureRequest) -> bool:
    """Boolean flag controlled by `--jasp-update-snapshots`."""
    return bool(request.config.getoption("--jasp-update-snapshots"))


@pytest.fixture
def jasp_cas(tmp_path: Path) -> LocalDiskCas:
    """Isolated per-test LocalDiskCas directory."""
    return LocalDiskCas(tmp_path / "jasp-cas")


@pytest.fixture
def jasp_run(tmp_path: Path, jasp_cas: LocalDiskCas) -> Callable[..., TestRunResult]:
    """Run a `@jasp.analysis` function against a dict, Polars DataFrame, CSV, or `jasp.Dataset`."""
    call_counter = 0

    def _runner(
        analysis_fn: Callable[..., Report],
        data: Dataset | pl.DataFrame | Mapping[str, Sequence[Any]] | str | Path,
        options: BaseModel | dict[str, Any],
        *,
        cache: StepCache | None = jasp_cas,
        cas_threshold_ms: float = 15.0,
        validate: bool = True,
        record_stream: bool = True,
        dataset_id: str = "test-ds",
        filter_hash: str = "",
        **kwargs: Any,
    ) -> TestRunResult:
        nonlocal call_counter
        call_counter += 1
        run_dir = tmp_path / f"run-{call_counter}"
        run_dir.mkdir(parents=True, exist_ok=True)
        return _testing_run(
            analysis_fn,
            data,
            options,
            tmp_path=run_dir,
            cache=cache,
            cas_threshold_ms=cas_threshold_ms,
            validate=validate,
            record_stream=record_stream,
            dataset_id=dataset_id,
            filter_hash=filter_hash,
            **kwargs,
        )

    return _runner
