import argparse
import asyncio
import json
import time

from . import EngineConfig, InferenceEngine, LlamaBackend, MockBackend, resources


async def measure(backend, real: bool) -> list:
    rows = []
    for workload in (
        ["mixed"] if real else ["short", "long", "mixed", "burst", "steady", "priority"]
    ):
        prompts = [
            f"Question {i}: "
            + "Describe the sky. "
            * (24 if workload == "long" or workload == "mixed" and i % 2 else 1)
            for i in range(8)
        ]
        list(backend.run([("Warm up", 8)]))
        start = time.perf_counter()
        tokens = sum(row[0].tokens for p in prompts for row in backend.run([(p, 8)]))
        rows.append(
            {
                "mode": "direct",
                "workload": workload,
                "aggregate_tps": tokens / (time.perf_counter() - start),
            }
        )
        for concurrency in (1, 2, 4, 8):
            for mode in (
                ["fifo", "priority"]
                if real
                else ["fifo", "priority", "dynamic", "bucket"]
            ):
                config = EngineConfig(
                    max_batch_size=4 if mode in ("dynamic", "bucket") else 1,
                    padding="bucket" if mode == "bucket" else "longest",
                    scheduling_policy="priority" if mode == "priority" else "fifo",
                )
                async with InferenceEngine(backend, config) as engine:
                    for i in range(0, len(prompts), concurrency):
                        jobs = []
                        for j, p in enumerate(prompts[i : i + concurrency]):
                            jobs.append(engine.submit(p, 8, priority=j % 3))
                            if workload == "steady":
                                await asyncio.sleep(0.003)
                        await asyncio.gather(*(r.result() for r in jobs))
                    rows.append(
                        dict(
                            mode=mode,
                            workload=workload,
                            concurrency=concurrency,
                            **engine.stats(),
                        )
                    )
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--version", action="version", version="1.0.0")
    sub = p.add_subparsers(required=True, dest="cmd")
    sub.add_parser("inspect")
    sub.add_parser("simulate")
    sub.add_parser("benchmark").add_argument("model")
    args = p.parse_args()
    if args.cmd == "inspect":
        print(json.dumps(resources()))
    else:
        real = args.cmd == "benchmark"
        print(
            json.dumps(
                {
                    args.cmd: asyncio.run(
                        measure(
                            LlamaBackend(args.model) if real else MockBackend(), real
                        )
                    )
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
