from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass
import importlib
import os
from typing import Any

from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

if os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE") == "sglang_models":
    Qwen3_5TextConfig = importlib.import_module("sglang.srt.configs.qwen3_5").Qwen3_5TextConfig


DEFAULT_INDEPENDENT_MEMORY: dict[str, Any] = {
    "enabled": True,
    "capacity": 1024,
    "max_commit_chunk": 256,
    "admission_rank": 256,
    "writer_intermediate_size": 2560,
    # P0 training & ablation controls
    "detach_scorer_input": True,
    "writer_mode": "swiglu",
    "admission_policy": "learned",
    "random_admission_seed": 20260923,
    "param_match_ffn_intermediate": 0,
    "param_match_target_params": 0,
    # P1 memory mechanism controls
    "null_logit_mode": "zero",
    "quota_recent_slots": 0,
    "quota_recent_blocks": 1,
    "age_decay_lambda": 0.0,
    "feedback_enabled": False,
    "feedback_rho": 0.9,
    "feedback_lambda": 0.5,
    "age_penalty_mu": 0.1,
    "admission_timing": "arrival",
    "per_layer_capacities": None,
    "allow_vllm_max_window_envelope": False,
    # P2 conditional two-hop read controls
    "two_hop_enabled": False,
    "two_hop_rank": 256,
    "two_hop_init_eta": 0.1,
    "two_hop_init_gamma": 0.0,
    "two_hop_layers": None,
}


@dataclass(frozen=True)
class LayerMemorySpec:
    window: int
    capacity: int
    max_commit_chunk: int
    enabled: bool = True
    two_hop: bool = False


class EdgeRockConfig(Qwen3_5TextConfig):
    model_type = "edgerock"

    def __init__(self, backend="torch", prefill_chunk_size=1024, **kwargs):
        super().__init__(**kwargs)
        self.backend = backend
        self.prefill_chunk_size = prefill_chunk_size
        if os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE") == "sglang_models":
            self.sliding_window = getattr(self, 'fixed_memory_swa_window', 1024)
            self.is_hybrid_swa = True
            layers = getattr(self, 'fixed_memory_swa_layers', range(3, self.num_hidden_layers, 4))
            self.hybrid_layer_pattern = [1 if i in layers else -1 for i in range(self.num_hidden_layers)]

    def get_memory_settings(self) -> dict[str, Any]:
        merged = deepcopy(DEFAULT_INDEPENDENT_MEMORY)
        raw = getattr(self, "independent_memory", None)
        if isinstance(raw, dict):
            merged.update(raw)
        return merged

    def get_layer_memory_spec(self, layer_idx: int | None = None) -> LayerMemorySpec:
        settings = self.get_memory_settings()
        window = int(getattr(self, "fixed_memory_swa_window", 1024))
        capacity = int(settings["capacity"])
        chunk = int(settings["max_commit_chunk"])
        enabled = bool(settings["enabled"])
        two_hop = bool(settings["two_hop_enabled"])
        two_hop_layers = settings.get("two_hop_layers")
        if layer_idx is not None:
            per_layer = settings.get("per_layer_capacities")
            if isinstance(per_layer, dict):
                override = per_layer.get(layer_idx, per_layer.get(str(layer_idx)))
                if isinstance(override, dict):
                    window = int(override.get("window", window))
                    capacity = int(override.get("capacity", capacity))
                    chunk = int(override.get("max_commit_chunk", chunk))
                    if "enabled" in override:
                        enabled = bool(override["enabled"])
                    if "two_hop" in override:
                        two_hop = bool(override["two_hop"])
            if two_hop_layers is not None:
                allowed = {int(i) for i in two_hop_layers}
                two_hop = two_hop and (int(layer_idx) in allowed)
        if chunk <= 0 or window < chunk:
            raise ValueError(f"Invalid layer memory spec (layer={layer_idx}): require window ({window}) >= max_commit_chunk ({chunk}) > 0")
        if enabled and capacity <= 0:
            raise ValueError(f"Invalid layer memory capacity ({capacity}) for layer {layer_idx}")
        quota = int(settings.get("quota_recent_slots", 0))
        if enabled and (quota < 0 or quota > capacity):
            raise ValueError(f"Invalid quota_recent_slots ({quota}) for capacity ({capacity})")
        return LayerMemorySpec(
            window=window,
            capacity=capacity,
            max_commit_chunk=chunk,
            enabled=enabled,
            two_hop=two_hop and enabled,
        )

    def has_experimental_memory_features(self) -> bool:
        settings = self.get_memory_settings()
        for key in (
            "enabled",
            "detach_scorer_input",
            "writer_mode",
            "admission_policy",
            "param_match_ffn_intermediate",
            "param_match_target_params",
            "null_logit_mode",
            "quota_recent_slots",
            "age_decay_lambda",
            "feedback_enabled",
            "admission_timing",
            "per_layer_capacities",
            "two_hop_enabled",
        ):
            val = settings.get(key)
            if key == "admission_timing" and val in {"arrival", "write_time"}:
                continue
            if val != DEFAULT_INDEPENDENT_MEMORY[key]:
                return True
        if bool(settings.get("param_match_target_by_layer")):
            return True
        if getattr(self, "num_hidden_layers", 32) == 32 and len(tuple(getattr(self, "fixed_memory_swa_layers", ()))) != 8:
            return True
        return False
