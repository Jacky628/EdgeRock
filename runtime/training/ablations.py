from __future__ import annotations
from copy import deepcopy
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from configuration_edgerock import EdgeRockConfig
from modeling_edgerock import EdgeRockForCausalLM, ParameterMatchedSidecarMLP, Qwen3_5RMSNorm


def _analytical_rma_layer_params(config: EdgeRockConfig, layer_idx: int | None = None) -> dict[str, int]:
    settings = config.get_memory_settings()
    spec = config.get_layer_memory_spec(layer_idx) if hasattr(config, "get_layer_memory_spec") else None
    enabled = bool(spec.enabled) if spec is not None else bool(settings.get("enabled", True))
    if not enabled:
        return {
            "q_k_v_o": 0,
            "writer": 0,
            "scorer": 0,
            "norms_and_gates": 0,
            "two_hop": 0,
            "total": 0,
        }
    hidden = int(config.hidden_size)
    heads = int(config.num_attention_heads)
    groups = int(config.num_key_value_heads)
    dim = int(config.head_dim)
    rank = int(settings["admission_rank"])
    inter = int(settings["writer_intermediate_size"])
    writer_mode = str(settings.get("writer_mode", "swiglu"))

    q_proj = hidden * (heads * dim)
    o_proj = (heads * dim) * hidden
    k_proj = 0 if writer_mode == "shared_swa_kv" else hidden * (groups * dim)
    v_proj = 0 if writer_mode == "shared_swa_kv" else hidden * (groups * dim)
    q_k_v_o = q_proj + k_proj + v_proj + o_proj

    writer = 3 * hidden * inter if writer_mode == "swiglu" else 0
    scorer = hidden * rank + rank * groups
    input_norm = hidden
    q_norm = dim
    k_norm = 0 if writer_mode == "shared_swa_kv" else dim
    gates = heads + (heads * dim) + heads
    norms_and_gates = input_norm + q_norm + k_norm + gates
    if settings.get("null_logit_mode") == "capacity_aware":
        norms_and_gates += heads

    two_hop_enabled = bool(spec.two_hop) if spec is not None else bool(settings.get("two_hop_enabled", False))
    two_hop = 0
    if two_hop_enabled:
        th_rank = int(settings.get("two_hop_rank", 256) or 256)
        two_hop = 2 * (heads * dim) * th_rank + dim + 2 * heads

    total = q_k_v_o + writer + scorer + norms_and_gates + two_hop
    return {
        "q_k_v_o": q_k_v_o,
        "writer": writer,
        "scorer": scorer,
        "norms_and_gates": norms_and_gates,
        "two_hop": two_hop,
        "total": total,
    }


def audit_architecture_and_state(config: EdgeRockConfig, batch_size: int = 1) -> dict[str, Any]:
    swa_layers = tuple(int(i) for i in config.fixed_memory_swa_layers)
    n_rma = len(swa_layers)
    n_gdn = int(config.num_hidden_layers) - n_rma

    per_layer_list = [_analytical_rma_layer_params(config, idx) for idx in swa_layers]
    keys = ("q_k_v_o", "writer", "scorer", "norms_and_gates", "two_hop", "total")
    rma_parameters: dict[str, Any] = {k: sum(item[k] for item in per_layer_list) for k in keys}
    active_rma_layers = sum(1 for item in per_layer_list if item["total"] > 0)
    rma_parameters["per_layer"] = per_layer_list[0] if per_layer_list else {k: 0 for k in keys}
    rma_parameters["by_layer"] = {idx: item for idx, item in zip(swa_layers, per_layer_list)}
    rma_parameters["num_rma_layers"] = active_rma_layers

    groups = int(config.num_key_value_heads)
    dim = int(config.head_dim)
    kv_bytes_per_pos = 2 * groups * dim * 2  # K and V in BF16 (2 bytes)

    config_kv_bytes = 0
    decode_kv_bytes = 0
    committed_kv_bytes = 0
    pending_kv_bytes = 0
    local_window_config_bytes = 0
    local_window_decode_bytes = 0
    metadata_bytes = 0
    feedback_bytes = 0
    pending_hidden_bytes = 0
    settings = config.get_memory_settings()

    for layer_idx in swa_layers:
        spec = config.get_layer_memory_spec(layer_idx)
        w_cfg = spec.window * kv_bytes_per_pos
        w_dec = max(spec.window - 1, 0) * kv_bytes_per_pos
        local_window_config_bytes += w_cfg
        local_window_decode_bytes += w_dec
        if spec.enabled:
            if settings['feedback_enabled']:
                # The original admission score and the current read EMA are FP32.
                feedback_bytes += 2 * groups * spec.capacity * 4
            if settings['admission_timing'] == 'block_end':
                pending_hidden_bytes += spec.max_commit_chunk * int(config.hidden_size) * 2
            c_kv = spec.capacity * kv_bytes_per_pos
            p_kv = spec.max_commit_chunk * kv_bytes_per_pos
            committed_kv_bytes += c_kv
            pending_kv_bytes += p_kv
            config_kv_bytes += w_cfg + c_kv + p_kv
            decode_kv_bytes += w_dec + c_kv + p_kv
            metadata_bytes += (
                groups * spec.capacity * 4
                + groups * spec.capacity * 4
                + groups * spec.max_commit_chunk * 4
                + max(spec.window - 1, 0) * 1
                + 3 * 8
            )
        else:
            config_kv_bytes += w_cfg
            decode_kv_bytes += w_dec
            metadata_bytes += max(spec.window - 1, 0) * 1 + 8

    # GDN recurrent state (24 layers in 4B config)
    v_heads = int(config.linear_num_value_heads)
    k_heads = int(config.linear_num_key_heads)
    k_dim = int(config.linear_key_head_dim)
    v_dim = int(config.linear_value_head_dim)
    conv_kernel = int(config.linear_conv_kernel_dim)
    conv_channels = 2 * k_heads * k_dim + v_heads * v_dim

    recurrent_matrix_bf16_bytes = n_gdn * v_heads * k_dim * v_dim * 2
    recurrent_matrix_fp32_bytes = n_gdn * v_heads * k_dim * v_dim * 4
    conv_state_bf16_bytes = n_gdn * conv_channels * conv_kernel * 2
    recurrent_total_bf16_bytes = recurrent_matrix_bf16_bytes + conv_state_bf16_bytes

    persistent_history_bytes = decode_kv_bytes + recurrent_total_bf16_bytes + metadata_bytes + feedback_bytes + pending_hidden_bytes
    mib = float(1024 * 1024)

    return {
        "batch_size": int(batch_size),
        "rma_parameters": rma_parameters,
        "memory_ledger": {
            "attention_kv_config_bound_bytes": config_kv_bytes * batch_size,
            "attention_kv_config_bound_mib": (config_kv_bytes * batch_size) / mib,
            "decode_kv_payload_bytes": decode_kv_bytes * batch_size,
            "decode_kv_payload_mib": (decode_kv_bytes * batch_size) / mib,
            "local_window_decode_mib": (local_window_decode_bytes * batch_size) / mib,
            "committed_anchor_kv_mib": (committed_kv_bytes * batch_size) / mib,
            "pending_candidate_kv_mib": (pending_kv_bytes * batch_size) / mib,
            "recurrent_matrices_bf16_mib": (recurrent_matrix_bf16_bytes * batch_size) / mib,
            "recurrent_matrices_fp32_mib": (recurrent_matrix_fp32_bytes * batch_size) / mib,
            "conv_state_bf16_mib": (conv_state_bf16_bytes * batch_size) / mib,
            "recurrent_state_total_mib": (recurrent_total_bf16_bytes * batch_size) / mib,
            "feedback_state_bytes": feedback_bytes * batch_size,
            "pending_block_hidden_bf16_bytes": pending_hidden_bytes * batch_size,
            "metadata_bytes": metadata_bytes * batch_size,
            "metadata_mib": (metadata_bytes * batch_size) / mib,
            "persistent_history_bytes": persistent_history_bytes * batch_size,
            "persistent_history_mib": (persistent_history_bytes * batch_size) / mib,
        },
        "precision_contracts": {
            "native_cuda_all_batches": {
                "weights": "bfloat16",
                "attention_kv": "bfloat16",
                "gdn_recurrent_storage": "bfloat16 (bf16_non_anchor)",
                "gdn_state_updates": "float32",
            },
            "historical_paper_report": {
                "b1_gdn_recurrent_storage": "float32",
                "batch_gt1_gdn_recurrent_storage": "float16",
                "gdn_state_updates": "float32",
            },
            "serving_adapters_vllm_sglang": {
                "gdn_recurrent_storage": "float32 (via --mamba-ssm-cache-dtype / --mamba-ssm-dtype)",
                "attention_and_rma_kv": "bfloat16",
            },
        },
    }


def build_ablation_config(base_config: EdgeRockConfig, variant: str, **overrides: Any) -> EdgeRockConfig:
    cfg = deepcopy(base_config)
    mem = cfg.get_memory_settings()
    mem.update(deepcopy(overrides))
    cfg.independent_memory = mem
    mem["param_match_target_params"] = 0
    mem.pop("param_match_target_by_layer", None)
    if variant == "edgerock_full":
        mem["enabled"] = True
    elif variant in {"source_full_attention", "gdn_swa_no_rma", "gdn_swa_param_matched"}:
        if variant == "gdn_swa_param_matched":
            # Match the effective full counterpart, including disabled layers and two-hop selection.
            mem["enabled"] = True
            mem["param_match_target_by_layer"] = {
                str(idx): _analytical_rma_layer_params(cfg, idx)["total"]
                for idx in cfg.fixed_memory_swa_layers
            }
        mem["enabled"] = False
        if variant == "source_full_attention":
            cfg.fixed_memory_swa_window = int(cfg.max_position_embeddings)
        for layer in (mem.get("per_layer_capacities") or {}).values():
            layer["enabled"] = False
            if variant == "source_full_attention":
                layer["window"] = cfg.fixed_memory_swa_window
    else:
        raise ValueError(f"Unknown ablation variant: {variant!r}")
    return cfg


def build_ablation_model(base_config: EdgeRockConfig, variant: str = "edgerock_full", **overrides: Any) -> EdgeRockForCausalLM:
    cfg = build_ablation_config(base_config, variant, **overrides)
    return EdgeRockForCausalLM(cfg)


@torch.no_grad()
def convert_qwen35_to_edgerock(
    source_model_or_state_dict: Any,
    target_config: EdgeRockConfig,
    *,
    variant: str | None = None,
    **overrides: Any,
) -> EdgeRockForCausalLM:
    raw_state = (
        source_model_or_state_dict.state_dict()
        if hasattr(source_model_or_state_dict, "state_dict")
        else dict(source_model_or_state_dict)
    )
    if variant is None:
        target_model = EdgeRockForCausalLM(target_config)
    else:
        target_model = build_ablation_model(target_config, variant=variant, **overrides)

    target_keys = set(target_model.state_dict().keys())
    mapped_state: dict[str, torch.Tensor] = {}
    for k, v in raw_state.items():
        if k in target_keys:
            mapped_state[k] = v
            continue
        # Map standard `.mlp.{proj}` <-> `.mlp.base_mlp.{proj}` when ParameterMatchedSidecarMLP is active
        if ".mlp." in k and ".mlp.base_mlp." not in k:
            alt = k.replace(".mlp.", ".mlp.base_mlp.", 1)
            if alt in target_keys:
                mapped_state[alt] = v
                continue
        if ".mlp.base_mlp." in k:
            alt = k.replace(".mlp.base_mlp.", ".mlp.", 1)
            if alt in target_keys:
                mapped_state[alt] = v
                continue
        # Ignore source RMA / sidecar keys if converting to a reduced ablation variant
        if ".memory." in k or ".sidecar_" in k or k.endswith(".residual_pad"):
            continue
        mapped_state[k] = v

    missing, unexpected = target_model.load_state_dict(mapped_state, strict=False)
    for key in unexpected:
        raise RuntimeError(f"Unexpected source key during Qwen3.5 -> EdgeRock conversion: {key}")
    for key in missing:
        if ".memory." not in key and ".sidecar_" not in key and "residual_pad" not in key:
            if not (target_config.tie_word_embeddings and key == "lm_head.weight"):
                raise RuntimeError(f"Missing backbone key during Qwen3.5 -> EdgeRock conversion: {key}")
    if target_config.tie_word_embeddings and "lm_head.weight" in missing:
        target_model.tie_weights()
    for layer in target_model.model.layers:
        if hasattr(layer.mlp, "sidecar_down") and layer.mlp.sidecar_down is not None:
            nn.init.zeros_(layer.mlp.sidecar_down.weight)
        if hasattr(layer, "memory"):
            mem = layer.memory
            if hasattr(mem, "write_down_proj") and mem.write_down_proj is not None:
                nn.init.zeros_(mem.write_down_proj.weight)
            nn.init.zeros_(mem.admission_up.weight)
            nn.init.zeros_(mem.read_scale)
            nn.init.zeros_(mem.read_gate_weight)
            nn.init.zeros_(mem.read_gate_bias)
    return target_model
