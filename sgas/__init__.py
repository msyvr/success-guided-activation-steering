"""SGAS — success-guided activation steering.

Shared interfaces so the tracks can build against stubs rather than against
each other. Nothing here loads a model.
"""

from .gate import (
    ActivationGate,
    AlwaysOnGate,
    CASTGate,
    Gate,
    GateLegalityError,
    NeverGate,
    OracleGate,
    ProbeGate,
    ScoringGate,
    steering_rate,
    successful_steering_rate,
    sweep_thresholds,
)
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
    "ActivationGate",
    "ActivationRecord",
    "ActivationStore",
    "AlwaysOnGate",
    "CASTGate",
    "D_MODEL",
    "Gate",
    "GateLegalityError",
    "InMemoryActivationStore",
    "LabelRecord",
    "N_LAYERS",
    "NON_TRAINING_SPLITS",
    "NeverGate",
    "NpyActivationStore",
    "OracleGate",
    "ProbeGate",
    "PromptRecord",
    "READOUTS",
    "SPLITS",
    "ScoringGate",
    "read_jsonl",
    "steering_rate",
    "successful_steering_rate",
    "sweep_thresholds",
    "write_jsonl",
]
