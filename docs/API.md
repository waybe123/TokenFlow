# Engine reference

Use one engine per event loop and one model per engine. Omitting config samples free RAM and NVIDIA memory to choose one or two slots. Explicit EngineConfig overrides this. max_concurrent and max_batch_size bound active slots in one batch. wait (seconds) is the coalescing window. max_queue overflow raises asyncio.QueueFull. max_prompt caps input tokens. budget bounds batch size times (longest prompt + largest output cap). This is a token estimate, not a VRAM bound. padding accepts longest, equal or bucket (powers of two). Incompatible rows can be bypassed. aging is seconds to FIFO promotion.

submit(prompt, max_new_tokens, priority=0, deadline=..., queue_timeout=..., timeout=..., streaming=True) returns a Request with id, arrival, count, limit and status. Await result() or consume stream() once. Iterator completion marks EOS. Deadlines affect order only. Timeouts are relative seconds and raise TimeoutError. cancel(id) stops delivery and interrupts cooperative generation between steps when the whole batch is cancelled. Native calls must return before shutdown can drain. Memory errors before output trigger split retries. Keep prompts small since counting runs synchronously.

generate returns text, batch accepts a list of prompts, stream yields decoded fragments, inspect lists live handles and shutdown drains and closes admission. Configure Python logging for tokenflow at DEBUG. Custom Backend.run yields aligned Piece rows with None for inactive slots. Token counting is mandatory.

stats gives lifetime counts, throughput since engine creation, estimated input padding tokens and slot utilization. Percentiles are p50/p95/p99 of up to 8192 observations in seconds (output_tps uses tokens/s). TTFT includes queue time and is only recorded on streaming backends. Peak RSS samples process bytes at generation steps. VRAM is null on these CPU adapters. Simulation timings measure synthetic delays.

