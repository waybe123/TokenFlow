import asyncio

from tokenflow import EngineConfig, InferenceEngine, MockBackend


async def demo():
    async with InferenceEngine(MockBackend(), EngineConfig(max_batch_size=4)) as engine:
        print(await engine.generate("Explain neural networks.", max_new_tokens=10))
        async for piece in engine.stream("Hello", 3):
            print(piece)


asyncio.run(demo())
