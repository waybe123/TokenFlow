import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Capabilities:
    streaming: bool
    batch: bool
    cancellation: bool
    context: int
    counting: bool = True
    device: str = "cpu"


@dataclass
class Piece:
    text: str
    tokens: int = 1


class Backend(Protocol):
    caps: Capabilities

    def count(self, prompt: str) -> int: ...
    def run(self, items: list[tuple[str, int]]) -> Iterator[list[Piece | None]]: ...


class MockBackend:
    caps = Capabilities(True, True, True, 4096)

    def __init__(self, delay: float = 0.001):
        self.delay = delay

    def count(self, prompt: str) -> int:
        return len(prompt.split())

    def run(self, items: list) -> Iterator:
        for i in range(max(n for _, n in items)):
            time.sleep(self.delay)
            yield [Piece(str(i) + " ") if i < n else None for _, n in items]


class LlamaBackend:
    def __init__(self, path: str, context: int = 512):
        from llama_cpp import Llama

        self.model = Llama(
            model_path=path, n_ctx=context, n_gpu_layers=0, n_threads=3, verbose=False
        )
        self.caps = Capabilities(True, False, True, self.model.n_ctx())

    def encode(self, prompt: str) -> list[int]:
        return self.model.tokenize(prompt.encode(), special=True)

    def count(self, prompt: str) -> int:
        return len(self.encode(prompt))

    def run(self, items: list) -> Iterator:
        import codecs

        prompt, n = items[0]
        decoder = codecs.getincrementaldecoder("utf8")("replace")
        tokens = self.encode(prompt)
        for i, t in enumerate(self.model.generate(tokens, temp=0.0, reset=True)):
            if t == self.model.token_eos():
                break
            yield [Piece(decoder.decode(self.model.detokenize([t])))]
            if i + 1 >= n:
                break
        tail = decoder.decode(b"", final=True)
        if tail:
            yield [Piece(tail, 0)]


class TransformersBackend:
    def __init__(self, path: str, context: int = 512):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(
            path, local_files_only=True, padding_side="left"
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True
        ).eval()
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.caps = Capabilities(
            False,
            self.tok.pad_token is not None,
            False,
            min(
                context,
                getattr(self.model.config, "max_position_embeddings", context),
                self.tok.model_max_length,
            ),
        )

    def count(self, prompt: str) -> int:
        return len(self.tok.encode(prompt))

    def run(self, items: list) -> Iterator:
        batch = self.tok(
            [p for p, _ in items], padding=len(items) > 1, return_tensors="pt"
        )
        ids = self.model.generate(
            **batch,
            max_new_tokens=max(n for _, n in items),
            do_sample=False,
            pad_token_id=self.tok.pad_token_id,
        )
        out = []
        for row, (_, limit) in zip(ids, items):
            seq = np.asarray(row[batch.input_ids.shape[1] :][:limit]).tolist()
            if self.tok.eos_token_id in seq:
                seq = seq[: seq.index(self.tok.eos_token_id)]
            out.append(Piece(self.tok.decode(seq, skip_special_tokens=True), len(seq)))
        yield out
