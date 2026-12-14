import asyncio as a
import os

import pytest

from tokenflow import (
    Capabilities,
    EngineConfig,
    InferenceEngine,
    LlamaBackend,
    MockBackend,
)


@pytest.mark.parametrize(
    "policy,first",
    [("fifo", 0), ("priority", 1), ("shortest", 1), ("deadline", 1), ("fair", 0)],
)
def test_order(policy, first):
    async def run():
        e = InferenceEngine(
            MockBackend(0), EngineConfig(scheduling_policy=policy, max_batch_size=1)
        )
        jobs = [e.submit("a b", 2), e.submit("a", 1, priority=5, deadline=2)]
        assert e.inspect() == jobs
        await jobs[first].result()
        assert jobs[1 - first].status != "completed"
        await e.shutdown()
        assert e.worker.done() and not e.inspect()
        with pytest.raises(RuntimeError):
            e.submit("x")

    a.run(run())


def test_aging():
    async def run():
        e = InferenceEngine(
            MockBackend(),
            EngineConfig(aging=0.01, scheduling_policy="priority", max_batch_size=1),
        )
        x = e.submit("a", 1)
        x.arrival -= 1
        y = e.submit("a", 4, priority=10)
        await x.result()
        assert y.status != "completed"
        await e.shutdown()

    a.run(run())


def test_queue():
    async def run():
        async with InferenceEngine(
            MockBackend(), EngineConfig(max_queue=2, budget=10, wait=0.03)
        ) as e:
            with pytest.raises(ValueError):
                e.submit("a", 10)
            x = e.submit("a", 2, queue_timeout=0.001)
            y = e.submit("b", 1)
            with pytest.raises(a.QueueFull):
                e.submit("c", 1)
            assert e.cancel(y.id)
            with pytest.raises(a.CancelledError):
                await y.result()
            with pytest.raises(TimeoutError):
                await x.result()

    a.run(run())


def test_events():
    async def run():
        async with InferenceEngine(MockBackend(), EngineConfig()) as e:
            x, y = [e.submit(p, n, streaming=True) for p, n in [("a", 2), ("b c", 3)]]
            assert [v async for v in x.stream()] == ["0 ", "1 "]
            assert len([v async for v in y.stream()]) == 3
            assert e.stats()["padding"] == 1 and e.stats()["batches"] == 1
            z = e.submit("z", 50, streaming=True)
            async for token in z.stream():
                e.cancel(z.id)
                break
            assert z.status == "cancelled"

    a.run(run())


def test_failure():
    class Broken(MockBackend):
        caps = Capabilities(False, False, False, 32)

        def run(self, items):
            raise RuntimeError("bad")

    async def run():
        async with InferenceEngine(Broken(), EngineConfig()) as e:
            assert e.size == 1
            with pytest.raises(NotImplementedError):
                e.submit("x", 1, streaming=True)
            with pytest.raises(RuntimeError):
                await e.generate("x", 1)

    a.run(run())


def test_retry():
    class Limited(MockBackend):
        def run(self, items):
            if len(items) > 1:
                raise MemoryError
            return super().run(items)

    async def run():
        async with InferenceEngine(Limited(), EngineConfig()) as e:
            assert await e.batch(["x", "y"], max_new_tokens=1) == ["0 ", "0 "]

    a.run(run())


@pytest.mark.skipif("MODEL" not in os.environ, reason="local GGUF required")
def test_real():
    async def run():
        async with InferenceEngine(
            LlamaBackend(os.environ["MODEL"]), EngineConfig()
        ) as e:
            assert (await e.generate("The sky is", 8)).strip()
            assert e.stats()["ttft"]

    a.run(run())
