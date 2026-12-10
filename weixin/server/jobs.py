"""任务存储与单 worker 队列。

GPU 推理天然串行，所以队列只开一个 worker：提交立即返回 task_id，
前端轮询 /api/v1/tasks/{id} 拿状态，彻底规避小程序约 60s 的请求超时。
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
import uuid
from typing import Callable, Dict, Optional

QUEUE_MAX = 5                       # 排队上限：8GB 显存并发能力为 1，宁可拒绝也不雪崩

TERMINAL = ("done", "failed", "canceled")


class QueueFull(Exception):
    """排队已满，映射为 HTTP 429。"""


class JobStore:
    def __init__(self, runner: Callable[[dict], None], queue_max: int = QUEUE_MAX):
        self._runner = runner
        self._queue_max = queue_max
        self._jobs: Dict[str, dict] = {}
        self._lock = threading.RLock()
        self._q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._queued = 0
        self._worker: Optional[threading.Thread] = None
        self._busy = False

    # ------------------------------------------------------------------ 对外
    def submit(self, payload: dict) -> dict:
        with self._lock:
            if self._queued >= self._queue_max:
                raise QueueFull(f"当前排队已达上限 {self._queue_max}，请稍后再试")
            task_id = uuid.uuid4().hex[:16]
            job = {
                "task_id": task_id,
                "status": "queued",
                "stage": "queued",
                "created": time.time(),
                "started": None,
                "finished": None,
                "result_url": None,
                "meta": None,
                "error": None,
                "error_code": None,
            }
            job.update(payload)
            self._jobs[task_id] = job
            self._queued += 1
            self._ensure_worker()
            self._q.put(task_id)
            return self.view(task_id)

    def get(self, task_id: str) -> Optional[dict]:
        with self._lock:
            return dict(self._jobs[task_id]) if task_id in self._jobs else None

    def view(self, task_id: str) -> Optional[dict]:
        """对外可见字段（顺带补上排队位置与已用时）。"""
        with self._lock:
            job = self._jobs.get(task_id)
            if job is None:
                return None
            out = {
                "task_id": job["task_id"],
                "status": job["status"],
                "stage": job["stage"],
                "queue_position": self._position_of(job),
                "elapsed": round((job["finished"] or time.time()) - (job["started"] or job["created"]), 1),
                "result_url": job["result_url"],
                "meta": job["meta"],
                "error": job["error"],
                "error_code": job["error_code"],
                "garment_type": job.get("garment_type"),
                "n_steps": job.get("n_steps"),
                "image_scale": job.get("image_scale"),
                "created": job["created"],
            }
            return out

    def update(self, task_id: str, **fields) -> None:
        with self._lock:
            job = self._jobs.get(task_id)
            if job is not None:
                job.update(fields)

    def cancel(self, task_id: str) -> dict:
        with self._lock:
            job = self._jobs.get(task_id)
            if job is None:
                return {"ok": False, "reason": "not_found"}
            if job["status"] == "queued":
                job.update(status="canceled", stage="canceled",
                           finished=time.time(), error="已取消", error_code="canceled")
                # 取消后立即释放排队名额，否则 worker 要等很久才取到这条任务，
                # 期间新提交会被误判为“队列已满”。
                self._queued = max(0, self._queued - 1)
                return {"ok": True}
            if job["status"] == "running":
                # 扩散正在跑，无法安全中断，只能等它结束
                return {"ok": False, "reason": "running", "message": "任务已在生成中，无法取消"}
            return {"ok": False, "reason": job["status"]}

    def stats(self) -> dict:
        with self._lock:
            counts = {}
            for job in self._jobs.values():
                counts[job["status"]] = counts.get(job["status"], 0) + 1
            return {"queued": self._queued, "busy": self._busy, "counts": counts}

    def prune(self, keep: int = 200) -> None:
        """内存里只保留最近的若干条已完成任务，避免长时间运行无限增长。"""
        with self._lock:
            done = [(j["created"], tid) for tid, j in self._jobs.items()
                    if j["status"] in TERMINAL]
            for _, tid in sorted(done)[:-keep]:
                self._jobs.pop(tid, None)

    # ------------------------------------------------------------------ 内部
    def _position_of(self, job: dict) -> int:
        if job["status"] != "queued":
            return 0
        return sum(1 for j in self._jobs.values()
                   if j["status"] == "queued" and j["created"] < job["created"]) + 1

    def _ensure_worker(self) -> None:
        if self._worker is None:
            self._worker = threading.Thread(
                target=self._loop, daemon=True, name="tryon-worker")
            self._worker.start()

    def _loop(self) -> None:
        while True:
            task_id = self._q.get()
            if task_id is None:
                self._q.task_done()
                break
            with self._lock:
                job = self._jobs.get(task_id)
                if job is None or job["status"] == "canceled":
                    # 已取消任务的排队名额在 cancel() 里已经释放，这里不能再减，
                    # 否则会把其他正常排队任务的名额吃掉。
                    self._q.task_done()
                    continue
                job["status"] = "running"
                job["stage"] = "loading"
                job["started"] = time.time()
                self._queued = max(0, self._queued - 1)
                self._busy = True
            try:
                self._runner(job)
            except Exception as e:                              # noqa: BLE001
                traceback.print_exc()
                self.update(task_id,
                            status="failed", stage="failed", finished=time.time(),
                            error=f"服务异常: {e}", error_code="internal")
            finally:
                with self._lock:
                    self._busy = False
                    self._prune_locked()
                self._q.task_done()

    def _prune_locked(self) -> None:
        if len(self._jobs) <= 400:
            return
        done = [(j["created"], tid) for tid, j in self._jobs.items()
                if j["status"] in TERMINAL]
        for _, tid in sorted(done)[:-200]:
            self._jobs.pop(tid, None)
