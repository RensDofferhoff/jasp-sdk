"""Unit tests for `jasp.max_threads()`."""

from __future__ import annotations

import os

import pytest

import jasp


def test_max_threads_unset_and_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.delenv("JASP_MAX_THREADS", raising=False)
    assert jasp.max_threads() == 8

    monkeypatch.setenv("JASP_MAX_THREADS", "")
    assert jasp.max_threads() == 8

    monkeypatch.setenv("JASP_MAX_THREADS", "   ")
    assert jasp.max_threads() == 8


def test_max_threads_valid_int(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setenv("JASP_MAX_THREADS", "4")
    assert jasp.max_threads() == 4

    monkeypatch.setenv("JASP_MAX_THREADS", " 1 ")
    assert jasp.max_threads() == 1


def test_max_threads_zero_negative_and_garbage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    for bad in ("0", "-1", "-42", "abc", "2.5", "inf"):
        monkeypatch.setenv("JASP_MAX_THREADS", bad)
        assert jasp.max_threads() == 6


def test_max_threads_clamped_to_logical(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    monkeypatch.setenv("JASP_MAX_THREADS", "64")
    assert jasp.max_threads() == 4


def test_max_threads_cpu_count_none_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    monkeypatch.delenv("JASP_MAX_THREADS", raising=False)
    assert jasp.max_threads() == 1

    monkeypatch.setenv("JASP_MAX_THREADS", "4")
    assert jasp.max_threads() == 1
