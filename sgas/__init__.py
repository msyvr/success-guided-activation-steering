"""SGAS — success-guided activation steering.

Shared interfaces so the tracks can build against stubs rather than against
each other. Nothing here loads a model.
"""

from .gate import Gate, GateLegalityError, ProbeGate
from .schemas import (
    D_MODEL,
    N_LAYERS,
    NON_TRAINING_SPLITS,
    READOUTS,
    SPLITS,
    ActivationRecord,
    LabelRecord,
    PromptRecord,
    read_jsonl,
    write_jsonl,
)
from .store import ActivationStore, InMemoryActivationStore, NpyActivationStore

__all__ = [
    "ActivationRecord",
    "ActivationStore",
    "D_MODEL",
    "Gate",
    "GateLegalityError",
    "InMemoryActivationStore",
    "LabelRecord",
    "N_LAYERS",
    "NON_TRAINING_SPLITS",
    "NpyActivationStore",
    "ProbeGate",
    "PromptRecord",
    "READOUTS",
    "SPLITS",
    "read_jsonl",
    "write_jsonl",
]
