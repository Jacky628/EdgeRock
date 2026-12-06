from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Mapping, Set

import torch
from torch import Tensor, nn


@dataclass
class MemoryInterventionSpec:
    """Specification for 4-way causal interventions on Rock Memory Anchor (RMA) layers.

    Attributes:
        force_retain_positions: Set of global token positions whose admission scores are boosted to +1e6
            so they are deterministically retained across commit boundaries (Oracle diagnostic only).
        mask_source_positions: Set of global token positions whose written (K, V) representations are zeroed.
        inject_records: Optional mapping `position -> (key_tensor, value_tensor)` overriding written KV.
        ablate_layers: Set of layer indices where RMA read output is zeroed before residual addition.
        override_rma_output: Optional mapping `layer_idx -> Tensor` replacing the RMA output.
    """

    force_retain_positions: Set[int] = field(default_factory=set)
    mask_source_positions: Set[int] = field(default_factory=set)
    inject_records: Mapping[int, tuple[Tensor, Tensor]] = field(default_factory=dict)
    ablate_layers: Set[int] = field(default_factory=set)
    override_rma_output: Mapping[int, Tensor] = field(default_factory=dict)

    # Layer -> (source position, KV group) omitted from the read softmax.
    exclude_read_records: Mapping[int, tuple[int, int]] = field(default_factory=dict)

    @property
    def is_oracle_diagnostic(self) -> bool:
        """True whenever oracle ground-truth positions or externally injected records are used."""
        return bool(self.force_retain_positions or self.inject_records or self.override_rma_output)


def format_binding_refresh_hint(bindings: Mapping[str, Any]) -> str:
    """Format an explicit intermediate state-refresh hint for reasoning-chain variable tracking."""
    if not bindings:
        return ""
    items = ", ".join(f"{k} = {v}" for k, v in bindings.items())
    return f"[State Refresh: {items}]"


@contextmanager
def apply_memory_interventions(model: nn.Module, spec: MemoryInterventionSpec):
    """Context manager attaching `MemoryInterventionSpec` to all RMA modules in `model`."""
    base_model = getattr(model, "model", model)
    attached = []
    for layer in getattr(base_model, "layers", ()):
        if hasattr(layer, "memory"):
            attached.append((layer.memory, layer.memory._intervention_spec))
            layer.memory._intervention_spec = spec
    try:
        yield spec
    finally:
        for mem, previous in attached:
            mem._intervention_spec = previous
