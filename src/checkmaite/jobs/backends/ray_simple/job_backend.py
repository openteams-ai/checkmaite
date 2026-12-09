from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any

import ray
from ray.exceptions import GetTimeoutError, TaskCancelledError

from checkmaite.core.analytics_store import Provenance, get_provenance_defaults
from checkmaite.jobs._store import AnalyticsStoreConfig, ArtifactStoreConfig, resolve_artifact_store_config
from checkmaite.jobs._submission import prepare_job_submission_run_kwargs, resolve_job_name
from checkmaite.jobs._worker import execute_capability_and_build_ref
from checkmaite.jobs.protocol import (
    CapabilityRunRef,
    CapabilityType,
    Job,
    JobCancelledError,
    JobFailedError,
    JobStatus,
    JobTimeoutError,
)

logger = logging.getLogger(__name__)


def _ray_simple_job_provenance(job_id: str, submitted_at: datetime) -> Provenance:
    return get_provenance_defaults().merge(
        {
            "job_id": job_id,
            "backend": "ray-simple",
            "submitted_at": submitted_at,
            "run_event_id": job_id,
        }
    )


def _execute_capability_ref(capability: CapabilityType, run_kwargs: dict[str, Any]) -> CapabilityRunRef:
    """Execute one capability submission inside a Ray worker process.

    This function is serialized by the client and submitted via
    ``ray.remote(...)(_execute_capability_ref).remote(...)``. Ray then executes
    it on a worker, where it runs the capability, writes analytics-store data,
    and returns a lightweight :class:`CapabilityRunRef` to the client.
    """
    return execute_capability_and_build_ref(capability, run_kwargs)


_CONNECTION_LOST_MESSAGE = "The Ray connection was lost while this job was running"


class RaySimpleJob(Job[CapabilityRunRef]):
    """Thin CheckMAITE wrapper over Ray ObjectRef lifecycle primitives.

    ``session`` is the Ray session this job was submitted in, and
    ``session_is_current`` reports whether a session is still the live one. A job
    never reconnects to Ray. If its session has been lost, an unresolved job
    reports FAILED without contacting Ray: Ray ObjectRefs cannot be used across
    sessions, and after a reconnect an old ref can hang or name another job's
    task. Without ``session_is_current``, the job uses its ref as is.

    A job's final state (COMPLETED with its result, FAILED with its error, or
    CANCELLED) is recorded once and then kept: callers in several threads can
    poll the same job, and a later observation never overwrites an earlier one.
    """

    def __init__(
        self,
        job_id: str,
        created_at: datetime,
        obj_ref: ray.ObjectRef[CapabilityRunRef],
        job_name: str = "unknown",
        *,
        session: int = 0,
        session_is_current: Callable[[int], bool] | None = None,
    ) -> None:
        self._job_id = job_id
        self._created_at = created_at
        self._obj_ref = obj_ref
        self._job_name = job_name
        self._session = session
        self._session_is_current = session_is_current

        self._terminal_status: JobStatus | None = None
        self._resolved_exception: BaseException | None = None
        self._result: CapabilityRunRef | None = None
        self._has_been_polled = False
        # Guards recording the final state only; never held during a Ray call.
        self._final_state_lock = threading.Lock()

    @property
    def job_id(self) -> str:
        return self._job_id

    @property
    def created_at(self) -> datetime:
        return self._created_at

    @property
    def job_name(self) -> str:
        return self._job_name

    def _session_lost(self) -> bool:
        """Whether this job's Ray session has been lost.

        Best effort: a session can still be lost during a Ray call already in flight.
        """
        return self._session_is_current is not None and not self._session_is_current(self._session)

    def _finish(
        self,
        status: JobStatus,
        *,
        exception: BaseException | None = None,
        result: CapabilityRunRef | None = None,
    ) -> JobStatus:
        """Record a final state unless one is already recorded; return the recorded one."""
        with self._final_state_lock:
            if self._terminal_status is None:
                self._terminal_status = status
                self._resolved_exception = exception
                self._result = result
            return self._terminal_status

    def _finish_with_value(self, value: Any) -> JobStatus:
        """Record the value Ray returned: COMPLETED if it is a valid result, otherwise FAILED."""
        try:
            result = value if isinstance(value, CapabilityRunRef) else CapabilityRunRef.model_validate(value)
        except Exception as exc:  # noqa: BLE001
            return self._finish(JobStatus.FAILED, exception=exc)
        return self._finish(JobStatus.COMPLETED, result=result)

    def _not_ready_status(self) -> JobStatus:
        if not self._has_been_polled:
            self._has_been_polled = True
            return JobStatus.PENDING
        return JobStatus.RUNNING

    @property
    def status(self) -> JobStatus:
        if self._terminal_status is not None:
            return self._terminal_status
        if self._session_lost():
            return self._finish(JobStatus.FAILED, exception=RuntimeError(_CONNECTION_LOST_MESSAGE))

        try:
            ready, _ = ray.wait([self._obj_ref], timeout=0)
            if not ready:
                return self._not_ready_status()
            value = ray.get(self._obj_ref, timeout=0)
        except GetTimeoutError:
            # Rare race: object reported ready but fetch timed out.
            return self._not_ready_status()
        except TaskCancelledError:
            return self._finish(JobStatus.CANCELLED)
        except Exception as exc:  # noqa: BLE001
            return self._finish(JobStatus.FAILED, exception=exc)
        return self._finish_with_value(value)

    def result(self, timeout: float | None = None) -> CapabilityRunRef:
        if self._terminal_status is None:
            if self._session_lost():
                self._finish(JobStatus.FAILED, exception=RuntimeError(_CONNECTION_LOST_MESSAGE))
            else:
                try:
                    value = ray.get(self._obj_ref, timeout=timeout)
                except GetTimeoutError:
                    raise JobTimeoutError(self._job_id, timeout or 0.0) from None
                except TaskCancelledError:
                    self._finish(JobStatus.CANCELLED)
                except Exception as exc:  # noqa: BLE001
                    self._finish(JobStatus.FAILED, exception=exc)
                else:
                    self._finish_with_value(value)

        if self._terminal_status is JobStatus.CANCELLED:
            raise JobCancelledError(self._job_id)
        if self._terminal_status is JobStatus.FAILED or self._result is None:
            raise JobFailedError(self._job_id, self._resolved_exception or "no result recorded")
        return self._result

    def wait(self, timeout: float | None = None) -> JobStatus:
        deadline = None if timeout is None else time.time() + timeout

        while True:
            st = self.status
            if st.is_terminal:
                return st

            if deadline is not None and time.time() >= deadline:
                return st

            time.sleep(0.2)

    def cancel(self) -> bool:
        if self.status.is_terminal:
            return False

        # status just confirmed the session is current; a lost one reports FAILED above.
        ray.cancel(self._obj_ref)
        # Ray cancellation is best-effort at the scheduler/worker boundary. Once a
        # cancel request is accepted, this handle is treated as cancelled, unless
        # another caller recorded the job's outcome first (it finished meanwhile).
        return self._finish(JobStatus.CANCELLED) is JobStatus.CANCELLED

    def exception(self) -> BaseException | None:
        if self.status is JobStatus.FAILED:
            return self._resolved_exception
        return None


class RaySimpleJobBackend:
    """Ray Core backend for asynchronous capability execution."""

    def __init__(
        self,
        analytics_store: AnalyticsStoreConfig | dict[str, Any],
        address: str | None = None,
        runtime_env: dict[str, Any] | None = None,
        max_retries: int = 0,
        force_reinit: bool = False,
        *,
        artifact_store: ArtifactStoreConfig | dict[str, Any],
    ) -> None:
        self._analytics_store = AnalyticsStoreConfig.model_validate(analytics_store)
        self._artifact_store = resolve_artifact_store_config(artifact_store)

        if force_reinit and ray.is_initialized():
            ray.shutdown()

        if not ray.is_initialized():
            ray.init(address=address, runtime_env=runtime_env)
        elif address is not None or runtime_env is not None:
            logger.warning(
                "Ray runtime already initialized; new address/runtime_env were ignored. "
                "Pass force_reinit=True to reconnect (may interrupt in-flight jobs)."
            )

        self._address = address
        self._runtime_env = runtime_env
        self._session = 0
        self._reconnect_lock = threading.Lock()
        self._max_retries = max_retries
        self._jobs: dict[str, RaySimpleJob] = {}

    def _ensure_connected(self) -> int:
        """Reconnect to Ray if the connection has been lost, and return the session number.

        A Ray Client connection (``ray://...``) is dropped for good when the head is
        unreachable for longer than ``RAY_CLIENT_RECONNECT_GRACE_PERIOD``. Ray then
        reports ``is_initialized() == False`` but keeps the dead connection
        registered, so the auto-init inside every Ray call fails with an
        ``allow_multiple`` ValueError. ``ray.shutdown()`` clears the dead connection
        so ``ray.init()`` can open a new one.

        Only submission calls this. The lock makes concurrent callers reconnect
        once: a caller that waited for it finds the connection already back and
        uses it, instead of shutting down the connection another caller just
        opened. The lock covers only the reconnect, never a wait on a job.

        The session number goes up by one on each reconnect, before the old
        connection is shut down, so jobs from the old session stop using it at once.
        """
        if ray.is_initialized():
            return self._session
        with self._reconnect_lock:
            if not ray.is_initialized():
                self._session += 1
                logger.warning("Ray connection lost; reconnecting to %s", self._address or "a local Ray runtime")
                ray.shutdown()
                ray.init(address=self._address, runtime_env=self._runtime_env)
            return self._session

    def _session_is_current(self, session: int) -> bool:
        """Whether ``session`` is the live Ray session. Never reconnects."""
        return session == self._session and ray.is_initialized()

    def _resolve_resources(self, capability: CapabilityType, run_kwargs: dict[str, Any]) -> dict[str, float | int]:
        resources = run_kwargs.get("resources") or {}
        config = run_kwargs.get("config")

        num_gpus = resources.get("num_gpus")
        num_cpus = resources.get("num_cpus")

        if num_gpus is None and config is not None:
            num_gpus = getattr(config, "num_gpus", None)
        if num_cpus is None and config is not None:
            num_cpus = getattr(config, "num_cpus", None)

        if num_gpus is None:
            num_gpus = getattr(capability, "default_num_gpus", 0)
        if num_cpus is None:
            num_cpus = getattr(capability, "default_num_cpus", 1)

        return {"num_gpus": float(num_gpus), "num_cpus": int(num_cpus)}

    def submit_capability(self, capability: CapabilityType, **kwargs: Any) -> RaySimpleJob:
        job_name = resolve_job_name(kwargs.pop("job_name", None), capability.id)
        run_kwargs = prepare_job_submission_run_kwargs(kwargs)
        job_id = uuid.uuid4().hex
        created_at = datetime.now(UTC)

        resources = self._resolve_resources(capability, run_kwargs)
        run_kwargs.pop("resources", None)

        remote_fn = ray.remote(
            num_gpus=resources["num_gpus"],
            num_cpus=resources["num_cpus"],
            max_retries=self._max_retries,
        )(_execute_capability_ref)

        run_kwargs["_analytics_store"] = self._analytics_store.model_dump(mode="python")
        run_kwargs["_artifact_store"] = self._artifact_store.model_dump(mode="python")
        run_kwargs["_provenance"] = _ray_simple_job_provenance(job_id, created_at).model_dump(mode="python")

        try:
            session = self._ensure_connected()
            obj_ref = remote_fn.remote(capability, run_kwargs)
        except Exception as exc:
            raise RuntimeError(f"Failed to submit capability job {job_id}: {exc}") from exc

        job = RaySimpleJob(
            job_id=job_id,
            created_at=created_at,
            obj_ref=obj_ref,
            job_name=job_name,
            session=session,
            session_is_current=self._session_is_current,
        )

        self._jobs[job_id] = job
        return job

    @staticmethod
    def _status_filter_values(status_filter: JobStatus | Sequence[JobStatus]) -> set[JobStatus]:
        """Normalize a non-None status filter into a set of JobStatus values."""
        if isinstance(status_filter, JobStatus):
            return {status_filter}

        try:
            statuses = set(status_filter)
        except TypeError as exc:
            raise TypeError("status_filter must be a JobStatus or a sequence of JobStatus values") from exc

        if not all(isinstance(status, JobStatus) for status in statuses):
            raise TypeError("status_filter must be a JobStatus or a sequence of JobStatus values")
        return statuses

    def list_jobs(
        self,
        limit: int | None = None,
        status_filter: JobStatus | Sequence[JobStatus] | None = None,
        submitted_before_ts: float | None = None,
    ) -> list[RaySimpleJob]:
        jobs = list(self._jobs.values())
        if status_filter is not None:
            statuses = self._status_filter_values(status_filter)
            jobs = [job for job in jobs if job.status in statuses]
        if submitted_before_ts is not None:
            jobs = [job for job in jobs if job.created_at.timestamp() < submitted_before_ts]
        jobs.sort(key=lambda job: (job.created_at, job.job_id), reverse=True)
        return jobs if limit is None else jobs[: max(0, int(limit))]

    def get_job(self, job_id: str) -> RaySimpleJob:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise KeyError(f"No job with ID {job_id!r}") from None

    def shutdown(self, wait: bool = True) -> None:
        if not wait:
            return

        for job in self._jobs.values():
            with suppress(Exception):
                job.wait(timeout=None)

        if ray.is_initialized():
            ray.shutdown()
