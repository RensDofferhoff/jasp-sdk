"""Regression tests verifying the Python worker aborts in-flight work if the orchestrator pipe closes."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import pynng
from pydantic import BaseModel

import jasp
from jasp.runtime import CancelledError, check_cancelled
from jasp.worker import pack_frame, run_worker, unpack_frame


class _EmptyOptions(BaseModel):
    pass


def test_python_worker_cancels_inflight_work_when_orchestrator_pipe_closes(tmp_path: Path) -> None:
    """When the orchestrator dies/closes the Pair1 socket mid-analysis, the worker must cancel
    the running analysis promptly via `cancel_event` and exit instead of grinding to completion."""
    started = threading.Event()
    cancelled = threading.Event()

    @jasp.analysis("SlowAnalysis")
    def slow_analysis(opts: _EmptyOptions) -> jasp.ResultDocument:
        started.set()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            try:
                check_cancelled()
            except CancelledError:
                cancelled.set()
                raise
            time.sleep(0.02)
        return jasp.ResultDocument(title="Should not complete")

    mod = jasp.JaspModule(
        name="jaspDisconnectTest",
        version="0.1.0",
        analyses={"SlowAnalysis": slow_analysis},
    )

    ctrl_url = f"inproc://jasp-disc-ctrl-{os.getpid()}"
    chan_url = f"inproc://jasp-disc-ch-{os.getpid()}"

    worker_done = threading.Event()
    worker_errors: list[BaseException] = []

    with pynng.Rep0(listen=ctrl_url, recv_timeout=5000, send_timeout=5000) as rep:
        pair = pynng.Pair1(listen=chan_url, recv_timeout=5000, send_timeout=5000)
        try:

            def _run() -> None:
                try:
                    run_worker(
                        ctrl_url,
                        modules={mod.name: mod},
                        dev=False,
                        use_cache=False,
                        idle_timeout_s=10.0,
                    )
                except BaseException as exc:  # pragma: no cover
                    worker_errors.append(exc)
                finally:
                    worker_done.set()

            t = threading.Thread(target=_run, daemon=True)
            t.start()

            # 1. Complete Register handshake
            reg_raw = rep.recv()
            reg_msg, _ = unpack_frame(reg_raw)
            assert reg_msg["type"] == "register"
            rep.send(
                pack_frame(
                    {
                        "v": 1,
                        "id": "ack-1",
                        "reply_to": reg_msg["id"],
                        "type": "register_ack",
                        "ok": True,
                        "runner_id": "r-test-1",
                        "channel_url": chan_url,
                    }
                )
            )

            # 2. Wait for worker activity ready signal, then dispatch SlowAnalysis
            act_raw = pair.recv()
            act_msg, _ = unpack_frame(act_raw)
            assert act_msg["type"] == "activity"

            pair.send(
                pack_frame(
                    {
                        "v": 1,
                        "id": "w-msg-1",
                        "session_id": "s-1",
                        "type": "work",
                        "work_id": "w-slow-1",
                        "revision": 1,
                        "kind": "analysis_ng",
                        "payload": {
                            "module": "jaspDisconnectTest",
                            "analysis": "SlowAnalysis",
                            "options": {},
                        },
                    }
                )
            )

            assert started.wait(timeout=5.0), "SlowAnalysis never started"

            # 3. Simulate abrupt orchestrator disconnect by closing the Pair1 listener socket
            t_close = time.monotonic()
            pair.close()
            pair = None

            assert cancelled.wait(timeout=3.0), (
                "Python worker did NOT cancel in-flight analysis when orchestrator pipe closed!"
            )
            assert worker_done.wait(timeout=3.0), "Python worker did not exit promptly after pipe close"
            elapsed = time.monotonic() - t_close
            assert elapsed < 3.0, f"disconnect abort took too long: {elapsed:.2f}s"
            assert not worker_errors, f"unexpected worker error: {worker_errors}"
        finally:
            if pair is not None:
                pair.close()
