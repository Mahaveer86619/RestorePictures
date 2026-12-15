from __future__ import annotations

import threading
import time
import traceback
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..config import Options
from ..finish import restore_one

QUEUED = "queued"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"
OPEN_STATES = (QUEUED, RUNNING)


@dataclass
class Job:
    """One photograph, which is not the same thing as one scanned file.

    Two prints on one sheet become two items sharing a source and differing by
    crop, so the key is the item name rather than the filename.
    """

    name: str
    source: str
    state: str = QUEUED
    stage: str = "waiting"
    steps: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    final: str | None = None
    width: int = 0
    height: int = 0
    queued_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    @property
    def seconds(self) -> float | None:
        if self.started_at is None:
            return None
        return round((self.finished_at or time.time()) - self.started_at, 1)


class Queue:
    """One worker, because the GPU is the bottleneck and serial is easier to follow.

    The queue stays open: anything submitted while it is working joins the back of
    the line, so scanning and preparing can continue during processing.
    """

    def __init__(self, options: Options, out_dir: Path, final_dir: Path):
        self.options = options
        self.out_dir = out_dir
        self.final_dir = final_dir

        self._lock = threading.Lock()
        self._pending: deque[str] = deque()
        self._jobs: dict[str, Job] = {}
        self._cancelled: set[str] = set()
        self._wake = threading.Event()
        self._stop = False
        self._worker: threading.Thread | None = None
        self._ensure_worker()

    def _ensure_worker(self) -> None:
        """Keep exactly one live worker, restarting it if it ever died.

        The worker catches its own exceptions, but an interpreter-level failure
        (a C extension aborting a thread) would otherwise leave the queue filling
        up with jobs nothing will ever pick up.
        """
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._run, daemon=True, name="restore-worker")
        self._worker.start()

    def submit(self, name: str, source: Path) -> tuple[Job, bool]:
        self._ensure_worker()
        with self._lock:
            existing = self._jobs.get(name)
            if existing and existing.state in OPEN_STATES:
                return existing, False
            job = Job(name=name, source=str(source))
            self._jobs[name] = job
            self._cancelled.discard(name)
            self._pending.append(name)
        self._wake.set()
        return job, True

    def cancel(self, name: str) -> bool:
        with self._lock:
            job = self._jobs.get(name)
            if job is None or job.state not in OPEN_STATES:
                return False
            self._cancelled.add(name)
            if job.state == QUEUED:
                job.state = CANCELLED
                job.stage = "cancelled before it started"
                job.finished_at = time.time()
            return True

    def forget(self, name: str) -> None:
        with self._lock:
            job = self._jobs.get(name)
            if job and job.state not in OPEN_STATES:
                del self._jobs[name]

    def clear_finished(self) -> int:
        with self._lock:
            gone = [n for n, j in self._jobs.items() if j.state not in OPEN_STATES]
            for name in gone:
                del self._jobs[name]
            return len(gone)

    def state_of(self, name: str) -> Job | None:
        with self._lock:
            return self._jobs.get(name)

    def snapshot(self) -> dict:
        with self._lock:
            jobs = [asdict(j) | {"seconds": j.seconds} for j in self._jobs.values()]
        counts = {s: sum(1 for j in jobs if j["state"] == s) for s in
                  (QUEUED, RUNNING, DONE, FAILED, CANCELLED)}
        running = next((j["name"] for j in jobs if j["state"] == RUNNING), None)
        return {
            "jobs": sorted(jobs, key=lambda j: j["queued_at"]),
            "counts": counts,
            "running": running,
            "busy": counts[RUNNING] + counts[QUEUED] > 0,
        }

    def _take(self) -> Job | None:
        with self._lock:
            while self._pending:
                name = self._pending.popleft()
                job = self._jobs.get(name)
                if job is None or name in self._cancelled or job.state != QUEUED:
                    continue
                job.state = RUNNING
                job.stage = "starting"
                job.started_at = time.time()
                return job
        return None

    def _run(self) -> None:
        while not self._stop:
            job = self._take()
            if job is None:
                self._wake.wait(timeout=0.4)
                self._wake.clear()
                continue

            try:
                job.stage = "finding damage and faces"
                result = restore_one(
                    Path(job.source), self.options, self.out_dir, self.final_dir, name=job.name
                )
                job.steps = list(result.steps)
                job.notes = list(result.warnings)

                with self._lock:
                    if job.name in self._cancelled:
                        job.state, job.stage = CANCELLED, "cancelled"
                    elif result.final is None:
                        # Only "no picture came out" is a failure. A skipped GPU
                        # stage still leaves a usable photograph, and calling that
                        # failed hid perfectly good results behind a red border.
                        job.state, job.stage = FAILED, "failed"
                        job.error = "; ".join(result.warnings) or "nothing came out"
                    else:
                        job.state = DONE
                        job.stage = "finished with limits" if result.warnings else "finished"
                        job.final = str(result.final) if result.final else None
                        job.width, job.height = result.width, result.height
            except Exception as exc:  # one bad scan must not kill the worker
                job.state, job.stage = FAILED, "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            finally:
                job.finished_at = time.time()
