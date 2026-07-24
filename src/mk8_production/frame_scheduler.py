from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

PostLockPolicy = Literal["drop", "reuse"]
SubmitStatus = Literal["queued", "dropped_stale_then_queued", "ignored_post_lock", "reused_post_lock", "stopped"]


@dataclass(frozen=True)
class FrameSchedulerConfig:
    post_lock_policy: PostLockPolicy = "drop"
    worker_name: str = "mk8-heavy-ocr-worker"
    queue_size: int = 1
    """Pending-frame buffer depth.

    The default of 1 keeps the latest-frame-wins behavior used for live video
    (a fresh frame replaces a stale unprocessed one). A deliberate phone burst
    sets this to the burst length so every tapped frame reaches consensus
    instead of being dropped as stale.
    """


@dataclass(frozen=True)
class FrameJob:
    frame_id: str
    payload: Any
    submitted_at: float


@dataclass(frozen=True)
class FrameSubmitResult:
    status: SubmitStatus
    frame_id: str
    queue_depth: int
    dropped_frame_id: str = ""
    reused_result: Any | None = None


@dataclass(frozen=True)
class FrameSchedulerStats:
    submitted: int
    processed: int
    dropped_stale: int
    ignored_post_lock: int
    reused_post_lock: int
    preview_frames: int
    max_queue_depth: int
    worker_count: int


ProcessFn = Callable[[FrameJob], Any]
ResultFn = Callable[[FrameJob, Any], None]


class FrameScheduler:
    """Single-heavy-worker frame scheduler with latest-frame-wins queuing."""

    def __init__(
        self,
        process_fn: ProcessFn,
        *,
        on_result: ResultFn | None = None,
        config: FrameSchedulerConfig | None = None,
    ) -> None:
        self.config = config or FrameSchedulerConfig()
        self._process_fn = process_fn
        self._on_result = on_result
        self._queue: queue.Queue[FrameJob | None] = queue.Queue(maxsize=max(1, int(self.config.queue_size)))
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._locked_result: Any | None = None
        self._submitted = 0
        self._processed = 0
        self._dropped_stale = 0
        self._ignored_post_lock = 0
        self._reused_post_lock = 0
        self._preview_frames = 0
        self._max_queue_depth = 0

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    @property
    def worker_count(self) -> int:
        return 1 if self._worker is not None and self._worker.is_alive() else 0

    def start(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop_event.clear()
            self._worker = threading.Thread(target=self._worker_loop, name=self.config.worker_name, daemon=True)
            self._worker.start()

    def stop(self, *, drain: bool = True, timeout: float = 5.0) -> None:
        worker = self._worker
        if worker is None or not worker.is_alive():
            self._stop_event.set()
            self._drop_pending_items()
            with self._lock:
                self._worker = None
            return
        if drain:
            self._queue.join()
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            try:
                dropped = self._queue.get_nowait()
                self._queue.task_done()
                if dropped is not None:
                    with self._lock:
                        self._dropped_stale += 1
                self._queue.put_nowait(None)
            except queue.Empty:
                pass
        worker.join(timeout=max(0.0, float(timeout)))
        if not worker.is_alive():
            self._drop_pending_items()
            with self._lock:
                self._worker = None

    def _drop_pending_items(self) -> None:
        dropped = 0
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            try:
                if item is not None:
                    dropped += 1
            finally:
                self._queue.task_done()
        if dropped:
            with self._lock:
                self._dropped_stale += dropped

    def submit_preview_frame(self) -> None:
        with self._lock:
            self._preview_frames += 1

    def submit(self, frame_id: str, payload: Any) -> FrameSubmitResult:
        with self._lock:
            if self._stop_event.is_set():
                return FrameSubmitResult("stopped", str(frame_id), self._queue.qsize())
            if self._locked_result is not None:
                if self.config.post_lock_policy == "reuse":
                    self._reused_post_lock += 1
                    return FrameSubmitResult("reused_post_lock", str(frame_id), self._queue.qsize(), reused_result=self._locked_result)
                self._ignored_post_lock += 1
                return FrameSubmitResult("ignored_post_lock", str(frame_id), self._queue.qsize())
            self._submitted += 1

        job = FrameJob(frame_id=str(frame_id), payload=payload, submitted_at=time.time())
        dropped_frame_id = ""
        status: SubmitStatus = "queued"
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            try:
                dropped = self._queue.get_nowait()
                self._queue.task_done()
                if dropped is not None:
                    dropped_frame_id = dropped.frame_id
                    status = "dropped_stale_then_queued"
                    with self._lock:
                        self._dropped_stale += 1
                self._queue.put_nowait(job)
            except queue.Empty:
                self._queue.put_nowait(job)
        with self._lock:
            self._max_queue_depth = max(self._max_queue_depth, self._queue.qsize())
        return FrameSubmitResult(status, str(frame_id), self._queue.qsize(), dropped_frame_id=dropped_frame_id)

    def set_locked(self, result: Any) -> None:
        with self._lock:
            self._locked_result = result

    def clear_locked(self) -> None:
        with self._lock:
            self._locked_result = None

    def join(self, timeout: float = 5.0) -> bool:
        deadline = time.time() + max(0.0, float(timeout))
        while time.time() < deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.01)
        return self._queue.unfinished_tasks == 0

    def stats(self) -> FrameSchedulerStats:
        with self._lock:
            return FrameSchedulerStats(
                submitted=self._submitted,
                processed=self._processed,
                dropped_stale=self._dropped_stale,
                ignored_post_lock=self._ignored_post_lock,
                reused_post_lock=self._reused_post_lock,
                preview_frames=self._preview_frames,
                max_queue_depth=self._max_queue_depth,
                worker_count=self.worker_count,
            )

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            job = self._queue.get()
            try:
                if job is None:
                    return
                result = self._process_fn(job)
                with self._lock:
                    self._processed += 1
                if self._on_result is not None:
                    self._on_result(job, result)
            finally:
                self._queue.task_done()
