import hashlib
import inspect
import json
import textwrap
from dataclasses import fields
from pathlib import Path

import pytest
import torch

from configuration_edgerock import EdgeRockConfig, LayerMemorySpec
import modeling_edgerock
from modeling_edgerock import (
    EdgeRockForCausalLM,
    IndependentMemoryState,
    Qwen3_5FixedMemoryDecoderLayer,
    Qwen3_5FixedMemoryTextModel,
    Qwen3_5FixedWindowAttention,
)

ROOT = Path(__file__).resolve().parents[1]


def make_tiny_config(**memory_overrides) -> EdgeRockConfig:
    raw = json.loads((ROOT / "config.json").read_text())
    raw.update(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        vocab_size=256,
        fixed_memory_swa_layers=[3, 7],
        fixed_memory_swa_window=16,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 2],
            "partial_rotary_factor": 0.5,
            "rope_theta": 10000.0,
            "rope_type": "default",
        },
        partial_rotary_factor=0.5,
    )
    mem = {
        "admission_rank": 16,
        "capacity": 8,
        "max_commit_chunk": 4,
        "writer_intermediate_size": 64,
    }
    mem.update(memory_overrides)
    raw["independent_memory"] = mem
    return EdgeRockConfig(**raw)


def test_default_config_backward_compatibility_and_frozen_optimizations():
    source_meta = json.loads((ROOT / "runtime/optimizations/SOURCE.json").read_text())
    for filename, hashes in source_meta["components"].items():
        path = ROOT / "runtime/optimizations" / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == hashes["release_sha256"], f"Modified frozen optimization file: {filename}"

    decoder_src = textwrap.dedent(inspect.getsource(Qwen3_5FixedMemoryDecoderLayer.forward))
    assert "        raise RuntimeError('precomputed input norm requires cross-layer fusion')" in decoder_src
    assert "    hidden_states = self.mlp(hidden_states)\n    hidden_states = residual + hidden_states\n" in decoder_src

    text_src = textwrap.dedent(inspect.getsource(Qwen3_5FixedMemoryTextModel.forward))
    assert "        raise RuntimeError('unexpected precomputed final RMSNorm')" in text_src
    assert "            all_hidden_states += (hidden_states,)" in text_src

    swa_src = textwrap.dedent(inspect.getsource(Qwen3_5FixedWindowAttention.forward))
    assert "    query, gate = torch.chunk(q_projected.view(" in swa_src
    assert "    window = int(" in swa_src

    state_field_names = tuple(f.name for f in fields(IndependentMemoryState))
    assert state_field_names == (
        "keys",
        "values",
        "scores",
        "positions",
        "pending_keys",
        "pending_values",
        "pending_scores",
        "count",
        "total",
    )

    cfg = EdgeRockConfig.from_json_file(str(ROOT / "config.json"))
    assert not cfg.has_experimental_memory_features()
    spec = cfg.get_layer_memory_spec(3)
    assert spec == LayerMemorySpec(
        window=1024,
        capacity=1024,
        max_commit_chunk=256,
        enabled=True,
        two_hop=False,
    )


def test_4b_parameter_and_memory_ledger_exact_numbers():
    from training.ablations import audit_architecture_and_state

    cfg = EdgeRockConfig.from_json_file(str(ROOT / "config.json"))
    report = audit_architecture_and_state(cfg, batch_size=1)

    params = report["rma_parameters"]
    assert params["q_k_v_o"] == 209_715_200
    assert params["writer"] == 157_286_400
    assert params["scorer"] == 5_251_072
    assert params["norms_and_gates"] == 57_600
    assert params["total"] == 372_310_272

    mem = report["memory_ledger"]
    assert mem["attention_kv_config_bound_bytes"] == 72 * 1024 * 1024
    assert mem["attention_kv_config_bound_mib"] == pytest.approx(72.00, abs=1e-6)
    assert mem["decode_kv_payload_bytes"] == 4096 * 8 * (1023 + 1024 + 256)
    assert mem["decode_kv_payload_mib"] == pytest.approx(71.96875, abs=1e-5)
    assert mem["persistent_history_mib"] == pytest.approx(97.76, abs=0.01)


def test_ablation_variants_and_exact_param_matching():
    from training.ablations import build_ablation_model

    cfg_4b = EdgeRockConfig.from_json_file(str(ROOT / "config.json"))
    with torch.device("meta"):
        full_4b = build_ablation_model(cfg_4b, "edgerock_full")
        no_rma_4b = build_ablation_model(cfg_4b, "gdn_swa_no_rma")
        matched_4b = build_ablation_model(cfg_4b, "gdn_swa_param_matched")

    full_params = sum(p.numel() for p in full_4b.parameters())
    no_rma_params = sum(p.numel() for p in no_rma_4b.parameters())
    matched_params = sum(p.numel() for p in matched_4b.parameters())
    assert full_params - no_rma_params == 372_310_272
    assert matched_params == full_params
    assert not any(hasattr(layer, "memory") for layer in matched_4b.model.layers)

    tiny_cfg = make_tiny_config()
    input_ids = torch.randint(0, tiny_cfg.vocab_size, (2, 20))
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :3] = 0

    for variant in ("edgerock_full", "source_full_attention", "gdn_swa_no_rma", "gdn_swa_param_matched"):
        model = build_ablation_model(tiny_cfg, variant).eval()
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        assert out.logits.shape == (2, 20, tiny_cfg.vocab_size)
        assert torch.isfinite(out.logits).all()
        next_tok = out.logits[:, -1:].argmax(-1)
        next_mask = torch.ones((2, 21), dtype=torch.long)
        next_mask[1, :3] = 0
        dec = model(input_ids=next_tok, attention_mask=next_mask, past_key_values=out.past_key_values, use_cache=True)
        assert dec.logits.shape == (2, 1, tiny_cfg.vocab_size)
        assert torch.isfinite(dec.logits).all()

    for writer_mode in ("swiglu", "identity", "shared_swa_kv"):
        for policy in ("learned", "recency", "random", "heuristic_norm"):
            cfg = make_tiny_config(writer_mode=writer_mode, admission_policy=policy)
            model = EdgeRockForCausalLM(cfg).eval()
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
            assert torch.isfinite(out.logits).all()
            dec = model(
                input_ids=input_ids[:, :1],
                attention_mask=torch.ones((2, 21), dtype=torch.long),
                past_key_values=out.past_key_values,
                use_cache=True,
            )
            assert torch.isfinite(dec.logits).all()


def test_convert_qwen35_to_edgerock():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    from training.ablations import build_ablation_model, convert_qwen35_to_edgerock

    tiny_cfg = make_tiny_config()
    qwen_model = Qwen3_5ForCausalLM(tiny_cfg).eval()
    edgerock_model = convert_qwen35_to_edgerock(qwen_model, tiny_cfg).eval()
    no_rma_model = convert_qwen35_to_edgerock(qwen_model, tiny_cfg, variant="gdn_swa_no_rma").eval()

    for idx in tiny_cfg.fixed_memory_swa_layers:
        mem = edgerock_model.model.layers[idx].memory
        assert torch.count_nonzero(mem.write_down_proj.weight) == 0
        assert torch.count_nonzero(mem.admission_up.weight) == 0
        assert torch.count_nonzero(mem.read_scale) == 0

    ids = torch.randint(0, tiny_cfg.vocab_size, (1, 12))
    with torch.no_grad():
        logits_full = edgerock_model(input_ids=ids, use_cache=False).logits
        logits_no_rma = no_rma_model(input_ids=ids, use_cache=False).logits
    assert torch.allclose(logits_full, logits_no_rma, atol=1e-6)


def test_scorer_zero_grad_under_lm_loss_and_nonzero_under_auxiliary_ranking_loss():
    from training.losses import (
        compute_posthoc_utility,
        edgerock_training_loss,
        pairwise_admission_ranking_loss,
    )

    cfg = make_tiny_config()
    model = EdgeRockForCausalLM(cfg).train()
    for idx in cfg.fixed_memory_swa_layers:
        torch.nn.init.normal_(model.model.layers[idx].memory.admission_up.weight, std=0.02)

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    labels = input_ids.clone()
    attention_mask = torch.ones_like(input_ids)

    model.zero_grad()
    lm_only = edgerock_training_loss(
        model,
        input_ids=input_ids,
        labels=labels,
        attention_mask=attention_mask,
        lambda_rank=0.0,
    )
    lm_only["total_loss"].backward()
    for idx in cfg.fixed_memory_swa_layers:
        mem = model.model.layers[idx].memory
        down_grad = mem.admission_down.weight.grad
        up_grad = mem.admission_up.weight.grad
        assert down_grad is None or torch.count_nonzero(down_grad) == 0
        assert up_grad is None or torch.count_nonzero(up_grad) == 0

    utilities = compute_posthoc_utility(
        model,
        input_ids=input_ids,
        labels=labels,
        attention_mask=attention_mask,
        mode="attention_mass",
    )
    assert set(utilities.keys()) == set(cfg.fixed_memory_swa_layers)

    model.zero_grad()
    joint = edgerock_training_loss(
        model,
        input_ids=input_ids,
        labels=labels,
        attention_mask=attention_mask,
        utilities=utilities,
        lambda_rank=0.5,
        chunk_size=4,
    )
    joint["total_loss"].backward()
    for idx in cfg.fixed_memory_swa_layers:
        mem = model.model.layers[idx].memory
        assert mem.admission_down.weight.grad is not None
        assert mem.admission_up.weight.grad is not None
        assert torch.count_nonzero(mem.admission_down.weight.grad) > 0
        assert torch.count_nonzero(mem.admission_up.weight.grad) > 0


def test_four_stage_recipes_and_minimal_scorer_repro():
    from training.minimal_case import run_minimal_scorer_repro
    from training.stages import STAGE_RECIPES, StageTrainer, configure_stage_trainable_params

    assert set(STAGE_RECIPES.keys()) == {"M0", "R", "S", "RLVR"}
    cfg = make_tiny_config()
    model = EdgeRockForCausalLM(cfg)

    for stage_name in ("M0", "R", "S", "RLVR"):
        summary = configure_stage_trainable_params(model, stage_name)
        assert summary["stage"] == stage_name
        assert summary["trainable_parameters"] > 0

    trainer = StageTrainer(model, stage="M0", lr=1e-2)
    batch_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    step_metrics = trainer.train_step(batch_ids, labels=batch_ids)
    assert "total_loss" in step_metrics and step_metrics["total_loss"] > 0.0

    repro = run_minimal_scorer_repro(steps=25, seed=42)
    assert repro["initial_ranking_accuracy"] <= 0.60
    assert repro["final_ranking_accuracy"] >= 0.85
    assert repro["final_anchor_hit_rate"] > repro["initial_anchor_hit_rate"]
    assert repro["final_rank_loss"] < repro["initial_rank_loss"]
