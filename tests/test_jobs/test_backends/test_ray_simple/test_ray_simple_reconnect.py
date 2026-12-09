"""Regression tests for the ray-simple backend after the Ray Client connection is lost.

A deployment that connects to a remote cluster (``address="ray://..."``) loses its
Ray Client connection when the head is unreachable for longer than Ray's reconnect
grace period (``RAY_CLIENT_RECONNECT_GRACE_PERIOD``, 30s by default). Ray then
reports ``ray.is_initialized() == False`` but keeps the dead connection registered,
so the auto-init inside every Ray call (task submission, ``ray.wait``, ``ray.get``,
``ray.cancel``) calls a bare ``ray.init()`` that fails with "The client has already
connected to the cluster with allow_multiple=True", until the process restarts.

The rule under test: submissions reconnect, once even when several arrive together;
job handles never reconnect. After a reconnect, ObjectRefs from the earlier session
must not be used: Ray does not support them across sessions, and they can hang or
name another job's task. A handle that already resolved keeps its result.

Reproducing that needs a real cluster outage, so these tests swap the backend's
``ray`` module for a fake that models the Ray Client behavior the backend sees.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from ray.exceptions import GetTimeoutError

from checkmaite.core.report import InlineTextReport
from checkmaite.jobs import CapabilityRunRef, JobFailedError, JobStatus
from checkmaite.jobs.backends.ray_simple import job_backend
from checkmaite.jobs.backends.ray_simple.job_backend import RaySimpleJob, RaySimpleJobBackend
from tests.test_jobs.fakes import TinyCapability, TinyConfig

CLUSTER_ADDRESS = "ray://batch-ray-head:10001"

# Raised by ray.client_builder.ClientBuilder.connect when the default client is not
# connected but a (dead) connection is still registered.
ALLOW_MULTIPLE_MESSAGE = "The client has already connected to the cluster with allow_multiple=True. Please set allow_multiple=True to proceed"

GATE_TIMEOUT = 5.0


@dataclass(frozen=True)
class FakeRef:
    """An ObjectRef that remembers the Ray session it was created in."""

    session: int
    task: int


class FakeRayClient:
    """The slice of the ``ray`` module the backend uses, with Ray Client connection state."""

    def __init__(self) -> None:
        self.connected = False
        self.dead_connection_registered = False
        self.head_reachable = True
        self.session = 0
        self.calls: list[tuple[Any, ...]] = []
        self.submitted: list[FakeRef] = []
        self.finished: set[FakeRef] = set()
        self.waited: list[FakeRef] = []
        self.fetched: list[FakeRef] = []
        self.cancelled: list[FakeRef] = []
        # Times is_initialized() answered False, so tests can tell a thread got there.
        self.reported_disconnected = 0
        # When set, ray.init() waits on it: a reconnect in progress.
        self.init_gate: threading.Event | None = None
        # ray.get() on these refs waits on the event: a long-running result() call.
        self.get_gates: dict[FakeRef, threading.Event] = {}
        # Called inside ray.cancel(): what other callers do while a cancel is in flight.
        self.during_cancel: Callable[[], None] | None = None
        self._lock = threading.Lock()

    # -- outage and task controls --------------------------------------------

    def lose_connection(self) -> None:
        """The client gave up reconnecting: not initialized, but still registered."""
        self.connected = False
        self.dead_connection_registered = True

    def finish_all(self) -> None:
        self.finished.update(self.submitted)

    # -- ray API --------------------------------------------------------------

    def is_initialized(self) -> bool:
        if not self.connected:
            with self._lock:
                self.reported_disconnected += 1
        return self.connected

    def init(self, address: str | None = None, runtime_env: dict[str, Any] | None = None) -> None:
        self.calls.append(("init", address))
        if self.init_gate is not None:
            assert self.init_gate.wait(GATE_TIMEOUT), "reconnect gate never opened"
        if self.dead_connection_registered:
            raise ValueError(ALLOW_MULTIPLE_MESSAGE)
        if not self.head_reachable:
            raise ConnectionError("ray client connection timeout")
        self.session += 1
        self.connected = True

    def shutdown(self) -> None:
        self.calls.append(("shutdown",))
        self.connected = False
        self.dead_connection_registered = False

    def remote(self, **_options: Any):
        client = self

        class _RemoteFunction:
            def remote(self, *_args: Any, **_kwargs: Any) -> FakeRef:
                client._auto_init()
                with client._lock:
                    ref = FakeRef(client.session, len(client.submitted))
                    client.submitted.append(ref)
                return ref

        return lambda _fn: _RemoteFunction()

    def wait(self, refs: list[FakeRef], timeout: float | None = None) -> tuple[list[FakeRef], list[FakeRef]]:
        self._auto_init()
        for ref in refs:
            self._check_session(ref)
            self.waited.append(ref)
        return [ref for ref in refs if ref in self.finished], [ref for ref in refs if ref not in self.finished]

    def get(self, ref: FakeRef, timeout: float | None = None) -> CapabilityRunRef:
        self._auto_init()
        self._check_session(ref)
        self.fetched.append(ref)
        if ref in self.get_gates:
            assert self.get_gates[ref].wait(GATE_TIMEOUT), "result gate never opened"
        if ref not in self.finished:
            raise GetTimeoutError("not finished")
        return CapabilityRunRef(
            run_uid=f"run-{ref.task}",
            capability_id="tiny",
            store_uri="memory://reconnect",
            outputs_uri=None,
            report=InlineTextReport(media_type="text/plain", content="ok", filename="report.txt"),
        )

    def cancel(self, ref: FakeRef) -> None:
        self._auto_init()
        self._check_session(ref)
        if self.during_cancel is not None:
            self.during_cancel()
        self.cancelled.append(ref)

    def _auto_init(self) -> None:
        # Ray wraps these calls in auto_init_ray(): a bare ray.init() (address
        # from RAY_ADDRESS) whenever Ray reports not initialized.
        if not self.is_initialized():
            self.init()

    def _check_session(self, ref: FakeRef) -> None:
        # Real Ray would hang, or resolve another job's task with the same ID.
        if ref.session != self.session:
            raise AssertionError(f"used a ref from Ray session {ref.session} in session {self.session}")


@pytest.fixture
def fake_ray(monkeypatch: pytest.MonkeyPatch) -> FakeRayClient:
    fake = FakeRayClient()
    monkeypatch.setattr(job_backend, "ray", fake)
    return fake


def _backend(tmp_path: Path) -> RaySimpleJobBackend:
    return RaySimpleJobBackend(
        analytics_store={"backend": "parquet", "uri": str(tmp_path / "analytics-store")},
        artifact_store={"uri": str(tmp_path / "artifacts")},
        address=CLUSTER_ADDRESS,
    )


def _submit(backend: RaySimpleJobBackend) -> RaySimpleJob:
    return backend.submit_capability(TinyCapability(), config=TinyConfig(text="reconnect"), use_cache=False)


def _wait_until(condition: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + GATE_TIMEOUT
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting until {what}"
        time.sleep(0.01)


def _in_thread(fn: Callable[[], Any]) -> tuple[threading.Thread, dict[str, Any]]:
    """Run ``fn`` in a daemon thread; its return value or exception lands in the dict."""
    out: dict[str, Any] = {}

    def run() -> None:
        try:
            out["value"] = fn()
        except BaseException as exc:  # noqa: BLE001
            out["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, out


def _joined(thread: threading.Thread, out: dict[str, Any]) -> Any:
    thread.join(GATE_TIMEOUT)
    assert not thread.is_alive(), "thread did not finish"
    if "error" in out:
        raise out["error"]
    return out["value"]


CONNECTED_ONCE = [("init", CLUSTER_ADDRESS)]
RECONNECTED = [("init", CLUSTER_ADDRESS), ("shutdown",), ("init", CLUSTER_ADDRESS)]


def test_submit_reconnects_after_ray_client_connection_is_lost(fake_ray: FakeRayClient, tmp_path: Path) -> None:
    """Submissions after a lost connection succeed, after one reconnect to the configured address."""
    backend = _backend(tmp_path)
    fake_ray.lose_connection()

    # Several submissions, so the dead connection must be cleared, not just worked around once.
    jobs = [_submit(backend) for _ in range(3)]

    assert len({job.job_id for job in jobs}) == 3
    assert len(fake_ray.submitted) == 3
    # One reconnect, to the configured cluster rather than whatever RAY_ADDRESS says.
    assert fake_ray.calls == RECONNECTED


def test_submit_does_not_reconnect_while_connected(fake_ray: FakeRayClient, tmp_path: Path) -> None:
    """Submissions on a healthy connection leave it alone: no shutdown, no new init."""
    backend = _backend(tmp_path)

    _submit(backend)
    _submit(backend)

    assert fake_ray.calls == CONNECTED_ONCE
    assert len(fake_ray.submitted) == 2


def test_submit_raises_submit_error_when_cluster_is_still_unreachable(fake_ray: FakeRayClient, tmp_path: Path) -> None:
    """A failed reconnect raises the usual submit error, naming the connection failure, and submits nothing."""
    backend = _backend(tmp_path)
    fake_ray.lose_connection()
    fake_ray.head_reachable = False

    with pytest.raises(RuntimeError, match=r"Failed to submit capability job \w+: ray client connection timeout"):
        _submit(backend)

    assert fake_ray.submitted == []


def test_concurrent_submissions_after_outage_reconnect_once(fake_ray: FakeRayClient, tmp_path: Path) -> None:
    """Two submissions that both see the outage reconnect once, and both return their own results."""
    backend = _backend(tmp_path)
    fake_ray.lose_connection()
    fake_ray.init_gate = threading.Event()

    first = _in_thread(lambda: _submit(backend))
    _wait_until(lambda: len(fake_ray.calls) == 3, "the first submission is reconnecting")
    second = _in_thread(lambda: _submit(backend))
    # The first submission saw the outage twice (before and after taking the lock);
    # a third answer means the second one saw it too and is waiting for the lock.
    _wait_until(lambda: fake_ray.reported_disconnected >= 3, "the second submission sees the outage")
    fake_ray.init_gate.set()
    jobs = [_joined(*first), _joined(*second)]
    fake_ray.finish_all()

    assert fake_ray.calls == RECONNECTED
    assert [job.status for job in jobs] == [JobStatus.COMPLETED, JobStatus.COMPLETED]
    assert sorted(job.result().run_uid for job in jobs) == ["run-0", "run-1"]


@pytest.mark.parametrize("operation", ["status", "result", "cancel"])
def test_job_operations_never_reconnect(fake_ray: FakeRayClient, tmp_path: Path, operation: str) -> None:
    """After an outage, status, result and cancel on an old job fail it without reconnecting or contacting Ray."""
    job = _submit(_backend(tmp_path))
    fake_ray.lose_connection()

    if operation == "status":
        assert job.status is JobStatus.FAILED
    elif operation == "result":
        with pytest.raises(JobFailedError, match="Ray connection was lost"):
            job.result()
    else:
        assert job.cancel() is False

    assert fake_ray.calls == CONNECTED_ONCE
    assert (fake_ray.waited, fake_ray.fetched, fake_ray.cancelled) == ([], [], [])
    assert "Ray connection was lost" in str(job.exception())


def test_old_job_fails_promptly_while_a_reconnect_is_in_progress(fake_ray: FakeRayClient, tmp_path: Path) -> None:
    """While a submission is reconnecting, an unresolved old job reports FAILED at once and cancel() never reaches Ray."""
    backend = _backend(tmp_path)
    old = _submit(backend)
    fake_ray.lose_connection()
    fake_ray.init_gate = threading.Event()
    reconnecting = _in_thread(lambda: _submit(backend))
    _wait_until(lambda: len(fake_ray.calls) == 3, "the submission is reconnecting")

    started = time.monotonic()
    assert old.status is JobStatus.FAILED
    assert old.cancel() is False
    assert time.monotonic() - started < 1.0

    fake_ray.init_gate.set()
    _joined(*reconnecting)
    assert (fake_ray.waited, fake_ray.cancelled) == ([], [])


def test_result_observed_by_status_survives_outage(fake_ray: FakeRayClient, tmp_path: Path) -> None:
    """If status saw COMPLETED before the outage, result() afterwards returns that result without contacting Ray."""
    job = _submit(_backend(tmp_path))
    fake_ray.finish_all()
    assert job.status is JobStatus.COMPLETED
    fetched_before_outage = list(fake_ray.fetched)

    fake_ray.lose_connection()

    assert job.result().run_uid == "run-0"
    assert job.status is JobStatus.COMPLETED
    assert fake_ray.fetched == fetched_before_outage
    assert fake_ray.calls == CONNECTED_ONCE


def test_result_waiting_on_ray_does_not_block_a_reconnecting_submission(
    fake_ray: FakeRayClient, tmp_path: Path
) -> None:
    """A thread blocked in result() does not stop another submission from reconnecting and submitting."""
    backend = _backend(tmp_path)
    waiting_job = _submit(backend)
    fake_ray.get_gates[fake_ray.submitted[0]] = threading.Event()
    waiting = _in_thread(lambda: waiting_job.result())
    _wait_until(lambda: fake_ray.fetched == fake_ray.submitted[:1], "result() is waiting on Ray")
    fake_ray.lose_connection()

    submitted = _joined(*_in_thread(lambda: _submit(backend)))

    assert submitted.job_id != waiting_job.job_id
    assert fake_ray.calls == RECONNECTED
    fake_ray.finish_all()
    fake_ray.get_gates[fake_ray.submitted[0]].set()
    assert _joined(*waiting).run_uid == "run-0"


def test_job_submitted_after_reconnect_completes(fake_ray: FakeRayClient, tmp_path: Path) -> None:
    """A job submitted in the new session reports COMPLETED and returns its own result."""
    backend = _backend(tmp_path)
    _submit(backend)
    fake_ray.lose_connection()

    job = _submit(backend)
    fake_ray.finish_all()

    assert job.status is JobStatus.COMPLETED
    assert job.result().run_uid == "run-1"  # the second task, not the first job's
    assert job.cancel() is False
    assert fake_ray.calls == RECONNECTED


def test_session_loss_does_not_overwrite_a_result_another_call_recorded(
    fake_ray: FakeRayClient, tmp_path: Path
) -> None:
    """A status call that finds the session lost keeps the COMPLETED result another call recorded meanwhile."""
    job = _submit(_backend(tmp_path))
    fake_ray.finish_all()
    checks: list[int] = []

    def session_is_current(_session: int) -> bool:
        # Called by this status call, between its own checks. The first time, another
        # request's status call resolves the job (and sees the session as current);
        # then the connection is reported lost to this call.
        checks.append(1)
        if len(checks) == 1:
            assert job.status is JobStatus.COMPLETED
            return False
        return True

    job._session_is_current = session_is_current

    assert job.status is JobStatus.COMPLETED
    assert job.result().run_uid == "run-0"
    assert job.exception() is None


def test_cancel_does_not_overwrite_a_job_that_finished_meanwhile(fake_ray: FakeRayClient, tmp_path: Path) -> None:
    """If the job finishes and another call records COMPLETED while cancel() is in flight, cancel() returns False."""
    job = _submit(_backend(tmp_path))
    assert job.status is JobStatus.PENDING

    def finish_and_poll() -> None:
        fake_ray.finish_all()
        assert job.status is JobStatus.COMPLETED

    fake_ray.during_cancel = finish_and_poll

    assert job.cancel() is False
    assert job.status is JobStatus.COMPLETED
    assert job.result().run_uid == "run-0"
