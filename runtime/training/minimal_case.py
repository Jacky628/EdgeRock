from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from configuration_edgerock import EdgeRockConfig
from modeling_edgerock import EdgeRockForCausalLM
from .losses import edgerock_training_loss, pairwise_admission_ranking_loss
from .stages import configure_stage_trainable_params


def _make_repro_config() -> EdgeRockConfig:
    root = Path(__file__).resolve().parents[2]
    raw = json.loads((root / "config.json").read_text())
    raw.update(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        vocab_size=128,
        fixed_memory_swa_layers=[3],
        fixed_memory_swa_window=8,
        layer_types=[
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
        independent_memory={
            "admission_rank": 16,
            "capacity": 4,
            "max_commit_chunk": 4,
            "writer_intermediate_size": 64,
        },
    )
    return EdgeRockConfig(**raw)


def _generate_synthetic_binding_batch(
    batch_size: int,
    seq_len: int,
    chunk_size: int,
    *,
    anchor_tokens: tuple[int, ...],
    distractor_min: int,
    vocab_size: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate synthetic variable-binding sequences where 1 token per commit block is a true fact anchor."""
    input_ids = torch.randint(
        distractor_min,
        vocab_size,
        (batch_size, seq_len),
        generator=generator,
        device=device,
    )
    utility = torch.zeros((batch_size, seq_len), dtype=torch.float32, device=device)
    blocks = seq_len // chunk_size
    for b in range(batch_size):
        for blk in range(max(1, blocks - 1)):
            pos_in_blk = int(torch.randint(0, chunk_size, (1,), generator=generator).item())
            tok_idx = int(torch.randint(0, len(anchor_tokens), (1,), generator=generator).item())
            pos = blk * chunk_size + pos_in_blk
            input_ids[b, pos] = anchor_tokens[tok_idx]
            utility[b, pos] = 1.0
    labels = input_ids.clone()
    return input_ids, labels, utility


@torch.no_grad()
def _evaluate_scorer(
    model: EdgeRockForCausalLM,
    input_ids: torch.Tensor,
    utility: torch.Tensor,
    *,
    layer_idx: int = 3,
    chunk_size: int = 4,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    mem = model.model.layers[layer_idx].memory
    mem._capture_admission_scores = True
    out = model(input_ids=input_ids, use_cache=True)
    raw_scores = mem._last_raw_scores  # (B, T, G)
    state = out.past_key_values.layers[layer_idx].memory_state

    batch, seq_len, groups = raw_scores.shape
    blocks = max(1, (seq_len // chunk_size) - 1)

    correct_pairs = 0
    total_pairs = 0
    for b in range(batch):
        for blk in range(blocks):
            start = blk * chunk_size
            stop = start + chunk_size
            u_blk = utility[b, start:stop]
            s_blk = raw_scores[b, start:stop].mean(dim=-1)
            pos_mask = u_blk > 0.5
            neg_mask = ~pos_mask
            if pos_mask.any() and neg_mask.any():
                pos_scores = s_blk[pos_mask][:, None]
                neg_scores = s_blk[neg_mask][None, :]
                correct_pairs += int((pos_scores > neg_scores).sum().item())
                total_pairs += int(pos_scores.numel() * neg_scores.numel())

    ranking_acc = correct_pairs / max(1, total_pairs)

    # Check how many true anchor positions were retained in committed memory state
    anchor_hits = 0
    anchor_total = 0
    committed_pos = state.positions  # (B, G, K)
    for b in range(batch):
        true_positions = (utility[b] > 0.5).nonzero(as_tuple=False).flatten()
        for pos in true_positions.tolist():
            anchor_total += groups
            for g in range(groups):
                if (committed_pos[b, g] == int(pos)).any():
                    anchor_hits += 1

    rank_loss = float(
        pairwise_admission_ranking_loss(
            raw_scores,
            utility.unsqueeze(-1).expand_as(raw_scores),
            torch.ones_like(input_ids, dtype=torch.bool),
            chunk_size=chunk_size,
        ).item()
    )
    model.train(was_training)
    return {
        "ranking_accuracy": float(ranking_acc),
        "anchor_hit_rate": float(anchor_hits / max(1, anchor_total)),
        "rank_loss": rank_loss,
    }


def run_minimal_scorer_repro(
    *,
    steps: int = 25,
    batch_size: int = 8,
    seq_len: int = 24,
    lr: float = 2e-2,
    seed: int = 42,
) -> dict[str, Any]:
    """Minimal reproducible CPU verification of RMA admission scorer gradient & ranking convergence."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    device = torch.device("cpu")

    cfg = _make_repro_config()
    model = EdgeRockForCausalLM(cfg).to(device)
    configure_stage_trainable_params(model, "M0")

    anchor_tokens = (5, 6, 7, 8)
    chunk_size = 4

    val_ids, _, val_util = _generate_synthetic_binding_batch(
        batch_size=16,
        seq_len=seq_len,
        chunk_size=chunk_size,
        anchor_tokens=anchor_tokens,
        distractor_min=20,
        vocab_size=cfg.vocab_size,
        generator=gen,
        device=device,
    )

    initial_eval = _evaluate_scorer(model, val_ids, val_util, layer_idx=3, chunk_size=chunk_size)

    # Break exact zero symmetry on admission_up while keeping initial eval recorded from zero-init
    mem = model.model.layers[3].memory
    with torch.no_grad():
        torch.nn.init.normal_(mem.admission_up.weight, std=1e-3, generator=gen)

    # Measure LM-only scorer gradient norm (must be 0.0 because top-k admission is non-differentiable)
    model.train()
    model.zero_grad()
    lm_only_dict = edgerock_training_loss(
        model,
        input_ids=val_ids[:4],
        labels=val_ids[:4],
        utilities=None,
        lambda_rank=0.0,
        chunk_size=chunk_size,
    )
    lm_only_dict["total_loss"].backward()
    lm_only_grad = 0.0 if mem.admission_up.weight.grad is None else float(mem.admission_up.weight.grad.norm().item())
    model.zero_grad()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )

    history: list[dict[str, float]] = []
    joint_grad = 0.0
    for step in range(int(steps)):
        train_ids, train_labels, train_util = _generate_synthetic_binding_batch(
            batch_size=batch_size,
            seq_len=seq_len,
            chunk_size=chunk_size,
            anchor_tokens=anchor_tokens,
            distractor_min=20,
            vocab_size=cfg.vocab_size,
            generator=gen,
            device=device,
        )
        model.train()
        optimizer.zero_grad()
        utilities = {3: train_util.unsqueeze(-1).expand(batch_size, seq_len, cfg.num_key_value_heads)}
        loss_dict = edgerock_training_loss(
            model,
            input_ids=train_ids,
            labels=train_labels,
            utilities=utilities,
            lambda_rank=1.0,
            chunk_size=chunk_size,
        )
        loss_dict["total_loss"].backward()
        if step == 0 and mem.admission_up.weight.grad is not None:
            joint_grad = float(mem.admission_up.weight.grad.norm().item())
        optimizer.step()
        history.append(
            {
                "step": float(step),
                "total_loss": float(loss_dict["total_loss"].detach().item()),
                "rank_loss": float(loss_dict["rank_loss"].detach().item()),
            }
        )

    final_eval = _evaluate_scorer(model, val_ids, val_util, layer_idx=3, chunk_size=chunk_size)
    return {
        "steps": int(steps),
        "lm_only_scorer_grad_norm": lm_only_grad,
        "joint_loss_scorer_grad_norm": joint_grad,
        "initial_ranking_accuracy": initial_eval["ranking_accuracy"],
        "final_ranking_accuracy": final_eval["ranking_accuracy"],
        "initial_anchor_hit_rate": initial_eval["anchor_hit_rate"],
        "final_anchor_hit_rate": final_eval["anchor_hit_rate"],
        "initial_rank_loss": initial_eval["rank_loss"],
        "final_rank_loss": final_eval["rank_loss"],
        "history": history,
    }
