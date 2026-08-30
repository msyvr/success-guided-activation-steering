"""Activation storage (Track C3, interface 1).

Track B produces these; Probes and the gate arms consume them. The point of
the interface is that the consumers can be written and tested now, against
`InMemoryActivationStore`, before any real cache exists.

The vectors themselves never go in git -- see .gitignore. They live in a
Hugging Face dataset repo or a release artifact, and the JSONL index says
where.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Protocol, runtime_checkable

import numpy as np

from .schemas import READOUTS, ActivationRecord, D_MODEL, N_LAYERS


@runtime_checkable
class ActivationStore(Protocol):
    """Read-only access to cached hidden states.

    Three implementations satisfy this: `InMemoryActivationStore` for tests
    and stubs, `NpyActivationStore` for the real cache on disk, and whatever
    Track B eventually writes for the Hugging Face dataset repo. Consumers
    depend on this shape and none of those.
    """

    def get(self, prompt_id: str, layer: int, readout: str) -> np.ndarray:
        """Return one fp16 vector of length d_model. KeyError if absent."""
        ...

    def has(self, prompt_id: str, layer: int, readout: str) -> bool:
        """Whether this (prompt, layer, readout) is cached."""
        ...

    def prompt_ids(self) -> list[str]:
        """Every prompt with at least one cached vector, sorted."""
        ...


def _key(prompt_id: str, layer: int, readout: str) -> tuple[str, int, str]:
    """Build and validate a cache key.

    Validation lives here rather than at each call site so that a typo'd
    readout or an out-of-range layer fails immediately with a clear message,
    instead of silently missing and looking like absent data.
    """
    if readout not in READOUTS:
        raise ValueError(f"readout {readout!r} not in {READOUTS}")
    if not 0 <= layer < N_LAYERS:
        raise ValueError(f"layer {layer} outside [0, {N_LAYERS})")
    return (prompt_id, layer, readout)


class InMemoryActivationStore:
    """Stub store. Use for tests and for building arms before the cache lands."""

    def __init__(self, d_model: int = D_MODEL) -> None:
        self._data: dict[tuple[str, int, str], np.ndarray] = {}
        self.d_model = d_model

    def put(
        self, prompt_id: str, layer: int, readout: str, vector: np.ndarray
    ) -> None:
        vector = np.asarray(vector, dtype=np.float16)
        if vector.shape != (self.d_model,):
            raise ValueError(
                f"{prompt_id}: expected shape ({self.d_model},), got {vector.shape}"
            )
        self._data[_key(prompt_id, layer, readout)] = vector

    def get(self, prompt_id: str, layer: int, readout: str) -> np.ndarray:
        try:
            return self._data[_key(prompt_id, layer, readout)]
        except KeyError:
            raise KeyError(
                f"no activation for ({prompt_id}, layer={layer}, {readout})"
            ) from None

    def has(self, prompt_id: str, layer: int, readout: str) -> bool:
        return _key(prompt_id, layer, readout) in self._data

    def prompt_ids(self) -> list[str]:
        return sorted({pid for pid, _, _ in self._data})

    @classmethod
    def random(
        cls,
        prompt_ids: Iterable[str],
        layers: Iterable[int],
        seed: int = 0,
        d_model: int = D_MODEL,
    ) -> "InMemoryActivationStore":
        """A store full of noise, for exercising arms before real data.

        Deliberately noise: anything that appears to work on this store is
        reading its own wiring, not signal.
        """
        rng = np.random.default_rng(seed)
        store = cls(d_model=d_model)
        for pid in prompt_ids:
            for layer in layers:
                for readout in READOUTS:
                    store.put(pid, layer, readout, rng.standard_normal(d_model))
        return store


class NpyActivationStore:
    """Reads the real cache: a JSONL index of ActivationRecord + .npy files.

    The index is small and can live in git; `cache_root` holds the vectors
    and must not.
    """

    def __init__(self, index_path: str | Path, cache_root: str | Path) -> None:
        self.cache_root = Path(cache_root)
        self._index: dict[tuple[str, int, str], str] = {}
        with Path(index_path).open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                rec = ActivationRecord(**row)
                key = _key(rec.prompt_id, rec.layer, rec.readout)
                if key in self._index:
                    raise ValueError(f"{index_path}:{lineno}: duplicate {key}")
                self._index[key] = rec.vector_ref

    def get(self, prompt_id: str, layer: int, readout: str) -> np.ndarray:
        key = _key(prompt_id, layer, readout)
        try:
            ref = self._index[key]
        except KeyError:
            raise KeyError(
                f"no activation for ({prompt_id}, layer={layer}, {readout})"
            ) from None
        return np.load(self.cache_root / ref).astype(np.float16, copy=False)

    def has(self, prompt_id: str, layer: int, readout: str) -> bool:
        return _key(prompt_id, layer, readout) in self._index

    def prompt_ids(self) -> list[str]:
        return sorted({pid for pid, _, _ in self._index})
