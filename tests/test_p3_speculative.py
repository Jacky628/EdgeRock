from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from configuration_edgerock import EdgeRockConfig
from modeling_edgerock import (
    EdgeRockForCausalLM,
    FixedMemoryHybridDynamicCache,
    FixedMemoryLinearAttentionLayer,
    FixedMemorySlidingWindowLayer,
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
        vocab_size=64,
        fixed_memory_swa_layers=[3, 7],
        fixed_memory_swa_window=8,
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
        "capacity": 4,
        "max_commit_chunk": 4,
        "writer_intermediate_size": 64,
    }
    mem.update(memory_overrides)
    raw["independent_memory"] = mem
    return EdgeRockConfig(**raw)


def _ordinary_greedy_decode(
    model: EdgeRockForCausalLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_ids: tuple[int, ...] = (),
):
    cache = FixedMemoryHybridDynamicCache(model.config)
    out = model(input_ids=prompt_ids, past_key_values=cache, use_cache=True)
    logits = out.logits[:, -1:]
    generated: list[int] = []
    for _ in range(max_new_tokens):
        next_tok = int(logits[0, -1].argmax(-1).item())
        generated.append(next_tok)
        if next_tok in eos_token_ids:
            break
        tok_tensor = torch.tensor([[next_tok]], dtype=torch.long, device=prompt_ids.device)
        out = model(input_ids=tok_tensor, past_key_values=cache, use_cache=True)
        logits = out.logits[:, -1:]
    return generated, cache


def test_audit_speculative_draft_support_honest_reporting():
    from serving.speculative import audit_speculative_draft_support

    cfg = make_tiny_config()
    model = EdgeRockForCausalLM(cfg).eval()
    report = audit_speculative_draft_support(model)
    assert report["mtp_config_declared"] is True
    assert report["mtp_num_hidden_layers"] == 1
    assert report["mtp_weights_present"] is False
    assert report["usable_builtin_mtp"] is False
    assert "ngram_prompt_lookup" in report["supported_proposers"]
    assert "external_draft_model" in report["supported_proposers"]


def test_greedy_speculative_decoding_bitwise_equivalence_across_commit_boundaries():
    from serving.speculative import (
        ModelDraftProposer,
        NGramPromptLookupProposer,
        TransactionalSpeculativeDecoder,
    )

    torch.manual_seed(2026)
    cfg = make_tiny_config()
    target_model = EdgeRockForCausalLM(cfg).eval()
    for idx in cfg.fixed_memory_swa_layers:
        m = target_model.model.layers[idx].memory
        torch.nn.init.normal_(m.write_down_proj.weight, std=0.05)
        torch.nn.init.normal_(m.admission_up.weight, std=0.05)
        torch.nn.init.constant_(m.read_scale, 0.75)

    # Prompt length 6; generating 10 tokens crosses commit boundaries at t=8 and t=12 (chunk=4)
    prompt_ids = torch.tensor([[3, 7, 11, 3, 7, 11]], dtype=torch.long)

    with torch.no_grad():
        ref_tokens, ref_cache = _ordinary_greedy_decode(target_model, prompt_ids, max_new_tokens=10)

        # Case 1: Imperfect draft model (causes mix of acceptances and rejections across C=4 boundary)
        draft_model = EdgeRockForCausalLM(cfg).eval()
        draft_model.load_state_dict(target_model.state_dict())
        with torch.no_grad():
            draft_model.lm_head.weight.add_(torch.randn_like(draft_model.lm_head.weight) * 0.08)

        proposer_model = ModelDraftProposer(draft_model)
        decoder = TransactionalSpeculativeDecoder(target_model, proposer_model, draft_k=4)
        spec_res = decoder.generate(prompt_ids, max_new_tokens=10, temperature=0.0)
        assert spec_res["tokens"] == ref_tokens

        spec_cache = spec_res["cache"]
        for layer_ref, layer_spec in zip(ref_cache.layers, spec_cache.layers):
            if isinstance(layer_ref, FixedMemoryLinearAttentionLayer):
                assert torch.allclose(layer_ref.conv_states, layer_spec.conv_states, atol=1e-5)
                assert torch.allclose(layer_ref.recurrent_states, layer_spec.recurrent_states, atol=1e-5)
            elif isinstance(layer_ref, FixedMemorySlidingWindowLayer):
                assert torch.allclose(layer_ref.keys, layer_spec.keys, atol=1e-5)
                assert torch.allclose(layer_ref.values, layer_spec.values, atol=1e-5)
                assert torch.equal(layer_ref.valid, layer_spec.valid)
                assert torch.allclose(layer_ref.memory_state.keys, layer_spec.memory_state.keys, atol=1e-5)
                assert torch.allclose(layer_ref.memory_state.values, layer_spec.memory_state.values, atol=1e-5)
                assert torch.equal(layer_ref.memory_state.positions, layer_spec.memory_state.positions)
                assert torch.equal(layer_ref.memory_state.count, layer_spec.memory_state.count)
                assert torch.equal(layer_ref.memory_state.total, layer_spec.memory_state.total)

        # Case 2: Exact self-draft (100% acceptance fast path across boundaries) + early EOS stop
        eos_tok = ref_tokens[5]
        ref_eos_tokens, _ = _ordinary_greedy_decode(
            target_model, prompt_ids, max_new_tokens=10, eos_token_ids=(eos_tok,)
        )
        exact_proposer = ModelDraftProposer(target_model)
        exact_decoder = TransactionalSpeculativeDecoder(target_model, exact_proposer, draft_k=3)
        exact_res = exact_decoder.generate(
            prompt_ids, max_new_tokens=10, temperature=0.0, eos_token_ids=(eos_tok,)
        )
        assert exact_res["tokens"] == ref_eos_tokens
        assert exact_res["metrics"].acceptance_rate == pytest.approx(1.0)

        # Case 3: NGramPromptLookupProposer deterministic equivalence
        ngram_proposer = NGramPromptLookupProposer(ngram_n=2)
        ngram_decoder = TransactionalSpeculativeDecoder(target_model, ngram_proposer, draft_k=3)
        ngram_res = ngram_decoder.generate(prompt_ids, max_new_tokens=10, temperature=0.0)
        assert ngram_res["tokens"] == ref_tokens
        metrics = ngram_res["metrics"]
        assert metrics.total_steps >= 1
        assert metrics.workspace_bytes > 0
        assert hasattr(metrics, "net_speedup_achieved")


def test_stochastic_speculative_rejection_sampling_distribution_and_non_repeating_rng():
    from serving.speculative import DraftProposer, TransactionalSpeculativeDecoder

    class FixedDistributionProposer(DraftProposer):
        def __init__(self, probs: torch.Tensor):
            self.probs = probs

        def reset(self, prompt_ids: torch.Tensor) -> None:
            pass

        def propose(self, token_history: list[int], k: int, temperature: float, top_k: int, top_p: float, rng: torch.Generator):
            tokens = []
            dists = []
            for _ in range(k):
                tok = int(torch.multinomial(self.probs, num_samples=1, generator=rng).item())
                tokens.append(tok)
                dists.append(self.probs.clone())
            return tokens, torch.stack(dists, dim=0)

    torch.manual_seed(99)
    cfg = make_tiny_config()
    cfg.vocab_size = 6
    target_model = EdgeRockForCausalLM(cfg).eval()
    prompt_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    with torch.no_grad():
        out = target_model(input_ids=prompt_ids, use_cache=False)
        target_probs = torch.softmax(out.logits[0, -1].float(), dim=-1)

        # Skewed draft distribution q != p
        draft_probs = torch.tensor([0.35, 0.25, 0.15, 0.10, 0.10, 0.05], dtype=torch.float32)
        proposer = FixedDistributionProposer(draft_probs)
        decoder = TransactionalSpeculativeDecoder(target_model, proposer, draft_k=1)

        counts = torch.zeros(cfg.vocab_size, dtype=torch.float64)
        n_trials = 200
        seen_uniforms = []
        for trial in range(n_trials):
            res = decoder.generate(
                prompt_ids,
                max_new_tokens=1,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                seed=10000 + trial,
            )
            counts[res["tokens"][0]] += 1.0
            seen_uniforms.extend(res["metrics"].uniform_draws)

        emp_probs = counts / n_trials
        tv_distance = 0.5 * torch.abs(emp_probs - target_probs.double()).sum().item()
        assert tv_distance < 0.12
        # Verify RNG draws are non-degenerate across trials
        assert len(set(round(u, 6) for u in seen_uniforms)) > n_trials // 2


def test_cli_subcommands_audit_train_demo_and_stress_gen(tmp_path: Path):
    import subprocess
    import sys

    # 1. audit subcommand
    audit_out = tmp_path / "audit.json"
    proc_audit = subprocess.run(
        [sys.executable, "-I", str(ROOT / "run.py"), "audit", "--output", str(audit_out)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert audit_out.exists()
    audit_data = json.loads(audit_out.read_text())
    assert audit_data["architecture"]["rma_parameters"]["total"] == 372_310_272
    assert audit_data["speculative_draft"]["usable_builtin_mtp"] is False

    # 2. train-demo subcommand
    train_out = tmp_path / "train_demo.json"
    subprocess.run(
        [sys.executable, "-I", str(ROOT / "run.py"), "train-demo", "--steps", "8", "--output", str(train_out)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert train_out.exists()
    train_data = json.loads(train_out.read_text())
    assert train_data["lm_only_scorer_grad_norm"] == 0.0
    assert train_data["joint_loss_scorer_grad_norm"] > 0.0

    # 3. stress-gen subcommand
    stress_out = tmp_path / "stress.jsonl"
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROOT / "run.py"),
            "stress-gen",
            "--samples-per-track",
            "2",
            "--output",
            str(stress_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert stress_out.exists()
    lines = [json.loads(line) for line in stress_out.read_text().splitlines() if line.strip()]
    assert len({row["sample_id"] for row in lines}) == len(lines) == 16
    abstention = [row for row in lines if row["track"] == "unanswerable_abstention"]
    contexts = {row["context_id"] for row in abstention}
    assert len(contexts) == 2
    for context in contexts:
        pair = [row for row in abstention if row["context_id"] == context]
        assert {row["metadata"]["answerable"] for row in pair} == {False, True}
        assert {row["reference_answer"] == "UNANSWERABLE" for row in pair} == {False, True}
