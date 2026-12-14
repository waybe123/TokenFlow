import asyncio as a
import logging
import shutil
import subprocess
import uuid
from collections import Counter, deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from time import monotonic as now

import numpy as np
import psutil

from .backends import (
    Backend,
    Capabilities,
    LlamaBackend,
    MockBackend,
    TransformersBackend,
)

__all__ = [
    "Backend",
    "Capabilities",
    "EngineConfig",
    "InferenceEngine",
    "LlamaBackend",
    "MockBackend",
    "Request",
    "TransformersBackend",
    "resources",
]


def resources() -> dict:
    free = None
    if shutil.which("nvidia-smi"):
        try:
            free = int(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.free",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=3,
                ).splitlines()[0]
            )
        except (OSError, ValueError, subprocess.SubprocessError, IndexError):
            pass
    mem = psutil.virtual_memory().available
    return {
        "cpu": psutil.cpu_count(),
        "idle_percent": 100 - psutil.cpu_percent(0.05),
        "ram": mem,
        "nvidia_free_mib": free,
        "recommended_batch": 1
        if mem < 4 * 2**30 or (free is not None and free < 2048)
        else 2,
    }


@dataclass(frozen=True)
class EngineConfig:
    max_batch_size: int = 4
    max_concurrent: int = 4
    max_queue: int = 64
    max_prompt: int = 2048
    budget: int = 4096
    wait: float = 0.003
    aging: float = 1
    scheduling_policy: str = "fifo"
    padding: str = "longest"

    def __post_init__(self):
        if (
            min(
                self.max_batch_size,
                self.max_concurrent,
                self.max_queue,
                self.max_prompt,
                self.budget,
                self.aging,
            )
            <= 0
            or self.wait < 0
            or self.padding not in ("longest", "bucket", "equal")
            or self.scheduling_policy
            not in ("fifo", "priority", "shortest", "deadline", "fair")
        ):
            raise ValueError("invalid scheduling configuration")


@dataclass
class Request:
    prompt: str
    count: int
    limit: int
    priority: int
    deadline: float
    future: a.Future
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    arrival: float = field(default_factory=now)
    status: str = "queued"
    parts: list = field(default_factory=list)
    events: a.Queue | None = None
    tokens: int = 0
    last: float = 0
    timers: list = field(default_factory=list)

    async def result(self) -> str:
        return await a.shield(self.future)

    async def stream(self) -> AsyncIterator[str]:
        if self.events is None:
            raise ValueError("submit with streaming=True")
        while (x := await self.events.get()) is not None:
            yield x
        await self.result()


class InferenceEngine:
    def __init__(self, backend: Backend, config: EngineConfig | None = None):
        self.backend = backend
        self.c = config or EngineConfig(max_batch_size=resources()["recommended_batch"])
        self.size = (
            min(self.c.max_batch_size, self.c.max_concurrent)
            if backend.caps.batch
            else 1
        )
        self.q = []
        self.live = {}
        self.worker = None
        self.closed = False
        self.start = now()
        self.m = Counter()
        self.samples = {
            k: deque(maxlen=8192)
            for k in ("queue", "latency", "ttft", "gap", "output_tps")
        }
        self.previous = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.shutdown()

    def inspect(self) -> list[Request]:
        return list(self.live.values())

    def submit(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        *,
        priority: int = 0,
        deadline: float = float("inf"),
        queue_timeout: float | None = None,
        timeout: float | None = None,
        streaming: bool = False,
    ) -> Request:
        if self.closed:
            raise RuntimeError("closed")
        if len(self.q) >= self.c.max_queue:
            raise a.QueueFull
        caps = self.backend.caps
        if streaming and not caps.streaming:
            raise NotImplementedError("streaming unavailable")
        if not caps.counting:
            raise NotImplementedError("token counting required")
        count = self.backend.count(prompt)
        if (
            not prompt.strip()
            or count <= 0
            or max_new_tokens < 1
            or count > self.c.max_prompt
            or count + max_new_tokens > min(caps.context, self.c.budget)
        ):
            raise ValueError("invalid prompt or token budget exceeded")
        loop = a.get_running_loop()
        r = Request(
            prompt, count, max_new_tokens, priority, deadline, loop.create_future()
        )
        if streaming:
            r.events = a.Queue(max_new_tokens + 3)
        self.q.append(r)
        self.live[r.id] = r
        self.m["submitted"] += 1
        for duration, queued in [(queue_timeout, True), (timeout, False)]:
            if duration is not None:
                r.timers.append(loop.call_later(duration, self._expire, r, queued))
        if self.worker is None or self.worker.done():
            self.worker = loop.create_task(self._work())
        return r

    def _expire(self, r, queued):
        if not queued or r.status == "queued":
            self._finish(r, TimeoutError("request expired"))

    def _finish(self, r, error=None):
        if not self.live.pop(r.id, None):
            return
        if r in self.q:
            self.q.remove(r)
        for timer in r.timers:
            timer.cancel()
        r.status = (
            "cancelled"
            if isinstance(error, a.CancelledError)
            else "failed"
            if error
            else "completed"
        )
        self.m[r.status] += 1
        if r.events is not None:
            r.events.put_nowait(None)
        if error:
            if r.status == "cancelled":
                r.future.cancel()
            else:
                r.future.set_exception(error)
                r.future.exception()
        else:
            elapsed = now() - r.arrival
            self.samples["latency"].append(elapsed)
            self.samples["output_tps"].append(r.tokens / max(elapsed, 1e-9))
            self.m["tokens"] += r.tokens
            r.future.set_result("".join(r.parts))
        logging.getLogger(__name__).debug("%s %s", r.id, r.status)

    def cancel(self, request_id: str) -> bool:
        if request_id not in self.live:
            return False
        self._finish(self.live[request_id], a.CancelledError())
        return True

    async def generate(self, prompt: str, max_new_tokens: int = 32, **kw) -> str:
        r = self.submit(prompt, max_new_tokens, **kw)
        try:
            return await r.result()
        finally:
            self.cancel(r.id)

    async def batch(self, prompts: list[str], **kw) -> list[str]:
        return await a.gather(*(self.generate(p, **kw) for p in prompts))

    async def stream(
        self, prompt: str, max_new_tokens: int = 32, **kw
    ) -> AsyncIterator[str]:
        r = self.submit(prompt, max_new_tokens, streaming=True, **kw)
        try:
            async for token in r.stream():
                yield token
        finally:
            self.cancel(r.id)

    def _take(self):
        t = now()

        def key(r):
            age = t - r.arrival
            return (
                age < self.c.aging,
                r.arrival
                if age >= self.c.aging
                else {
                    "fifo": r.arrival,
                    "shortest": r.count + r.limit,
                    "deadline": r.deadline,
                    "priority": -r.priority,
                    "fair": int(self.previous == r.priority),
                }[self.c.scheduling_policy],
            )

        group = []
        for r in sorted(self.q, key=key):
            if group:
                first = group[0].count
                if self.c.padding == "equal" and first != r.count:
                    continue
                if (
                    self.c.padding == "bucket"
                    and first.bit_length() != r.count.bit_length()
                ):
                    continue
            trial = group + [r]
            cost = max(x.count for x in trial) + max(x.limit for x in trial)
            if cost > self.backend.caps.context or cost * len(trial) > self.c.budget:
                continue
            self.q.remove(r)
            r.status = "running"
            self.previous = r.priority
            self.samples["queue"].append(t - r.arrival)
            group.append(r)
            if len(group) >= self.size:
                break
        return group

    async def _work(self):
        while self.q:
            if self.size > 1 and len(self.q) < self.size:
                await a.sleep(max(0, self.c.wait - now() + self.q[0].arrival))
            if self.q:
                await self._run(self._take())

    async def _run(self, g):
        self.m["batches"] += 1
        self.m["slots"] += len(g)
        self.m["padding"] += len(g) * max(r.count for r in g) - sum(r.count for r in g)
        try:
            it = iter(self.backend.run([(r.prompt, r.limit) for r in g]))
            try:
                while any(r.id in self.live for r in g):
                    row = await a.to_thread(next, it, None)
                    if row is None:
                        break
                    self.m["peak_rss"] = max(
                        self.m["peak_rss"], psutil.Process().memory_info().rss
                    )
                    for r, x in zip(g, row, strict=True):
                        if x is None or r.id not in self.live:
                            continue
                        if self.backend.caps.streaming and x.tokens:
                            t = now()
                            self.samples["gap" if r.last else "ttft"].append(
                                t - (r.last or r.arrival)
                            )
                            r.last = t
                        r.parts.append(x.text)
                        r.tokens += x.tokens
                        if r.events is not None:
                            r.events.put_nowait(x.text)
            finally:
                if hasattr(it, "close"):
                    it.close()
            for r in g:
                self._finish(r)
        except Exception as e:  # noqa: BLE001 - isolate third-party backend errors
            if (
                (isinstance(e, MemoryError) or "out of memory" in str(e).lower())
                and len(g) > 1
                and not any(r.parts for r in g)
            ):
                half = len(g) // 2
                for sub in (g[:half], g[half:]):
                    await self._run(sub)
            else:
                for r in g:
                    self._finish(r, e)

    async def shutdown(self) -> None:
        self.closed = True
        if self.worker:
            await a.shield(self.worker)

    def stats(self) -> dict:
        m = self.m
        return dict(
            m,
            **{
                k: np.percentile(v, [50, 95, 99]).tolist() if v else None
                for k, v in self.samples.items()
            },
            aggregate_tps=m["tokens"] / max(now() - self.start, 1e-9),
            utilization=m["slots"] / max(1, m["batches"] * self.size),
            completion_rate=m["completed"] / max(1, m["submitted"]),
            cancellation_rate=m["cancelled"] / max(1, m["submitted"]),
            peak_vram=None,
        )
