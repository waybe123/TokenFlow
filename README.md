# TokenFlow

A lightweight LLM inference orchestration engine with resource-aware scheduling, dynamic batching, streaming generation, and reproducible performance benchmarks.

```text
submit -> bounded queue -> policy + padded budget -> one worker -> backend
   ^                                                               |
   +---------------- future or per-request stream <----------------+
```

## Install

Use a fresh environment. An unrelated PyPI project uses the tokenflow name.
```sh
pip install git+https://github.com/waybe123/TokenFlow.git@v1.0.0
tokenflow inspect
tokenflow simulate
pip install llama-cpp-python==0.3.2 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
tokenflow benchmark model.gguf
```

```python
from tokenflow import InferenceEngine, LlamaBackend, EngineConfig


async def answer(path):
    async with InferenceEngine(
        LlamaBackend(path), EngineConfig(scheduling_policy="priority")
    ) as engine:
        return await engine.generate("What is rain?", max_new_tokens=32, priority=4)
```

FIFO preserves arrival order among compatible jobs. Priority favors higher values, shortest uses prompt plus output cap, deadline uses earliest monotonic timestamp and fair alternates priority classes when possible. Aging promotes old jobs. See [API and scheduling](docs/API.md).

## CPU measurements

Windows 11 x64, i7-12700H, Python 3.12.16, llama-cpp-python 0.3.2, three threads, bartowski/SmolLM2-135M-Instruct-GGUF Q4_K_M (Apache-2.0). One warm-up, eight mixed prompts, greedy decoding up to eight tokens each. Direct sequential generation reached 48.87 tokens/s. FIFO reached 40.97 at concurrency one and 32.77 at eight. Priority reached 32.50 at eight. Scheduling and instrumentation added overhead in this run. Small samples, fixed run order and backend prefix reuse limit generalization.

[Real measurements](benchmarks/real.json) and [simulated traffic](benchmarks/mock.json) are separate. The mock models batched token steps. llama.cpp streams single requests on CPU. The optional local Transformers adapter (install the hf extra) uses one padded generate call per batch with a common maximum and trims shorter outputs. It has no live streaming or native interruption and was not validated with weights here. No continuous batching, GPU execution, KV management or inference parallelism claim. No model files included. NumPy and psutil use BSD licenses, llama-cpp-python and PyTorch use MIT and BSD-style terms respectively, Transformers uses Apache-2.0.

