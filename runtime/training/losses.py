from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from modeling_edgerock import _memory_rope
from runtime.diagnostics.interventions import MemoryInterventionSpec, apply_memory_interventions


def pairwise_admission_ranking_loss(
    raw_scores: Tensor,
    utility: Tensor,
    valid_mask: Tensor | None,
    *,
    chunk_size: int = 256,
    margin: float = 0.25,
    utility_eps: float = 1e-4,
) -> Tensor:
    """Block-local pairwise margin + soft-ranking loss for RMA admission scorer."""
    if utility.ndim == 2:
        utility = utility.unsqueeze(-1).expand_as(raw_scores)
    batch, length, groups = raw_scores.shape
    scores = raw_scores.float()
    targets = utility.detach().float()
    mask = torch.ones_like(scores[:, :, 0], dtype=torch.bool) if valid_mask is None else valid_mask[:, -length:].bool()
    mask = mask.to(scores.device)
    # Pack each row in physical order, as the writer does before forming commit blocks.
    order = mask.to(torch.uint8).argsort(dim=1, descending=True, stable=True)
    length = int(mask.sum(1).max().item())
    if length == 0:
        return scores.flatten()[:0].sum()
    order = order[:, :length]
    indices = order[:, :, None].expand(-1, -1, groups)
    scores = scores.gather(1, indices)
    targets = targets.gather(1, indices)
    mask = mask.gather(1, order)
    chunk = max(1, min(int(chunk_size), length))
    pad = (-length) % chunk
    scores = F.pad(scores, (0, 0, 0, pad))
    targets = F.pad(targets, (0, 0, 0, pad))
    mask = F.pad(mask, (0, pad))
    blocks = (length + pad) // chunk
    s_blk = scores.reshape(batch, blocks, chunk, groups).transpose(2, 3)
    y_blk = targets.reshape(batch, blocks, chunk, groups).transpose(2, 3)
    m_blk = mask.reshape(batch, blocks, 1, chunk).expand_as(s_blk)
    diff_y = y_blk.unsqueeze(-1) - y_blk.unsqueeze(-2)
    valid_pairs = m_blk.unsqueeze(-1) & m_blk.unsqueeze(-2) & (diff_y > float(utility_eps))
    if valid_pairs.any():
        diff_s = (s_blk.unsqueeze(-1) - s_blk.unsqueeze(-2))[valid_pairs]
        return (F.softplus(float(margin) - diff_s) * diff_y[valid_pairs]).mean()
    mean = y_blk.masked_fill(~m_blk, 0).sum(-1, keepdim=True) / m_blk.sum(-1, keepdim=True).clamp_min(1)
    return F.mse_loss(s_blk[m_blk], (y_blk - mean)[m_blk])


def _output_kl_targets(model, ids, labels, indices, row, utilities, horizon_blocks):
    """Sum KL(p_full || p_without_record) at eligible future prediction positions."""
    baseline = model.model(input_ids=ids, use_cache=False).last_hidden_state
    length = ids.shape[1]
    for idx, target in utilities.items():
        mem = model.model.layers[idx].memory
        chunk = mem.max_chunk
        for source in range(length - mem.window):
            block = source // chunk
            start = max((block + 1) * chunk, source + mem.window)
            stop = min(length, source + mem.window + horizon_blocks * chunk) if horizon_blocks > 0 else length
            queries = torch.arange(start, max(start, stop), device=ids.device)
            if labels is not None:
                queries = queries[labels[0, queries] != -100]
            if queries.numel() == 0:
                continue
            for group in range(mem.groups):
                spec = MemoryInterventionSpec(exclude_read_records={idx: (source, group)})
                with apply_memory_interventions(model, spec):
                    removed = model.model(input_ids=ids, use_cache=False).last_hidden_state
                # Project only supervised query positions, in bounded vocabulary-logit tiles.
                kl = baseline.new_zeros((), dtype=torch.float64)
                for tile in queries.split(16):
                    log_p = F.log_softmax(model.lm_head(baseline[0, tile]).double(), dim=-1)
                    log_q = F.log_softmax(model.lm_head(removed[0, tile]).double(), dim=-1)
                    kl += (log_p.exp() * (log_p - log_q)).sum()
                target[row, indices[source], group] = kl.clamp_min(0)


@torch.no_grad()
def compute_posthoc_utility(
    model: nn.Module,
    input_ids: Tensor,
    labels: Tensor | None = None,
    attention_mask: Tensor | None = None,
    *,
    mode: str = "attention_mass",
    horizon_blocks: int = 4,
) -> dict[int, Tensor]:
    """Compute post-hoc non-local utility targets y_{b,i,g} for each SWA+RMA layer.

    Modes:
        - "attention_mass": Gate-weighted non-local attention weight from future blocks onto candidate keys.
        - "value_norm_weighted_attention": Gate-weighted attention multiplied by candidate value norm ||v_i||_2.
        - "read_vector_sensitivity": Gate-weighted change in the candidate-pool read vector.
        - "counterfactual_kl" (alias "true_counterfactual_kl"): Exact output KL under per-record, per-group
          removal from one layer's read bank. Intended for short calibration sequences.
    Labels, when supplied, select query positions. Distances and commit blocks use valid token ordinals.
    """
    if mode not in {"attention_mass", "value_norm_weighted_attention", "read_vector_sensitivity",
                    "counterfactual_kl", "true_counterfactual_kl"}:
        raise ValueError(f"Unknown utility mode: {mode!r}")
    was_training = model.training
    model.eval()
    try:
        base_model = getattr(model, "model", model)
        swa_layers = [int(i) for i in getattr(model.config, "fixed_memory_swa_layers", ())]
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        valid_mask = attention_mask.to(device=input_ids.device, dtype=torch.bool)
        batch, seq_len = input_ids.shape
        utilities: dict[int, Tensor] = {
            idx: torch.zeros((batch, seq_len, int(model.config.num_key_value_heads)), dtype=torch.float32, device=input_ids.device)
            for idx in swa_layers
            if hasattr(base_model.layers[idx], "memory")
        }
        if not utilities:
            return utilities

        # Process each batch row over its valid tokens only so left/right padding never contaminates positions or softmax
        for b in range(batch):
            valid_pos = valid_mask[b].nonzero(as_tuple=False).flatten()
            v_len = int(valid_pos.numel())
            if v_len <= 1:
                continue
            v_ids = input_ids[b : b + 1, valid_pos]
            v_labels = None if labels is None else labels[b : b + 1, valid_pos]

            if mode in {"counterfactual_kl", "true_counterfactual_kl"}:
                _output_kl_targets(model, v_ids, v_labels, valid_pos, b, utilities, horizon_blocks)
                continue
            captured_u: dict[int, Tensor] = {}
            hooks = []
            for idx in utilities:
                layer = base_model.layers[idx]

                def _make_hook(layer_idx: int):
                    def _hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any):
                        captured_u[layer_idx] = module.input_norm(args[0].detach())
                    return _hook

                hooks.append(layer.memory.register_forward_hook(_make_hook(idx), with_kwargs=True))

            try:
                pos_ids = torch.arange(v_len, device=input_ids.device).view(1, 1, -1).expand(4, 1, -1)
                embeds = base_model.embed_tokens(v_ids)
                pos_emb = base_model.rotary_emb(embeds, pos_ids[1:])
                base_model(inputs_embeds=embeds, use_cache=False)
            finally:
                for h in hooks:
                    h.remove()

            cos, sin = pos_emb
            for idx, u in captured_u.items():
                mem = base_model.layers[idx].memory
                q_unrot = mem.q_norm(mem.q_proj(u).unflatten(-1, (mem.heads, mem.dim)))
                gate = (
                    mem.read_scale.tanh()
                    * 2.0
                    * torch.sigmoid((q_unrot * mem.read_gate_weight).sum(-1) / math.sqrt(mem.dim) + mem.read_gate_bias)
                ).float()  # (1, v_len, H)
                if float(gate.abs().max().item()) <= 1e-8:
                    # Read gate is completely closed -> candidate utility is identically zero
                    continue

                q = _memory_rope(q_unrot, cos[:, :, None], sin[:, :, None])
                flat_u = u.reshape(-1, mem.hidden_size)
                flat_cos = cos.expand(1, -1, -1).reshape(-1, cos.shape[-1])
                flat_sin = sin.expand(1, -1, -1).reshape(-1, sin.shape[-1])
                k, v = mem._write_kv(flat_u, (flat_cos, flat_sin))
                k = k.reshape(1, v_len, mem.groups, mem.dim).float()
                v = v.reshape(1, v_len, mem.groups, mem.dim).float()

                heads_per_group = mem.heads // mem.groups
                q_grp = q.reshape(1, v_len, mem.groups, heads_per_group, mem.dim).permute(0, 2, 3, 1, 4).float()
                gate_grp = gate.reshape(1, v_len, mem.groups, heads_per_group).permute(0, 2, 3, 1).abs()  # (1, G, H_g, v_len)

                chunk = max(1, min(int(mem.max_chunk), v_len))
                num_blocks = math.ceil(v_len / chunk)
                row_util = torch.zeros((v_len, mem.groups), dtype=torch.float32, device=input_ids.device)

                # Chunked block-horizon evaluation (avoids O(T^2) full matrix allocation)
                win_blocks = math.ceil(mem.window / chunk)
                for q_blk in range(1, num_blocks):
                    q_start = q_blk * chunk
                    q_stop = min(v_len, (q_blk + 1) * chunk)
                    k_start = max(0, (q_blk - win_blocks - horizon_blocks) * chunk) if horizon_blocks > 0 else 0
                    k_stop = q_start
                    q_pos = torch.arange(q_start, q_stop, device=u.device)[:, None]
                    k_pos = torch.arange(k_start, k_stop, device=u.device)[None, :]
                    dist = q_pos - k_pos
                    if horizon_blocks > 0:
                        nonlocal_pair = (dist >= mem.window) & (dist < mem.window + horizon_blocks * chunk)
                    else:
                        nonlocal_pair = dist >= mem.window
                    if not nonlocal_pair.any():
                        continue

                    q_slice = q_grp[:, :, :, q_start:q_stop, :]  # (1, G, H_g, L_q, D)
                    k_slice = k[:, k_start:k_stop, :, :].permute(0, 2, 1, 3).unsqueeze(2)  # (1, G, 1, L_k, D)
                    v_slice = v[:, k_start:k_stop, :, :].permute(0, 2, 1, 3).unsqueeze(2)  # (1, G, 1, L_k, D)

                    logits = torch.matmul(q_slice, k_slice.transpose(-1, -2)) / math.sqrt(mem.dim)
                    if mem.null_logit_mode == "capacity_aware":
                        null = mem.null_bias.float().reshape(1, mem.groups, heads_per_group, 1, 1) + math.log(k_stop - k_start)
                        null_added = torch.cat((logits, null.expand_as(logits[..., :1])), dim=-1)
                    else:
                        null_added = F.pad(logits, (0, 1), value=0.0)
                    attn_probs = torch.softmax(null_added, dim=-1)[..., :-1]
                    g_slice = gate_grp[:, :, :, q_start:q_stop].unsqueeze(-1) * nonlocal_pair
                    if v_labels is not None:
                        lbl_valid = (v_labels[:, q_start:q_stop] != -100).float()[:, None, None, :, None]
                        g_slice = g_slice * lbl_valid

                    if mode == "attention_mass":
                        contrib = (attn_probs * g_slice).mean(dim=2).sum(dim=2)[0].transpose(0, 1)  # (L_k, G)
                    elif mode == "value_norm_weighted_attention":
                        v_norm = v_slice.norm(dim=-1)  # (1, G, 1, L_k)
                        contrib = (attn_probs * g_slice * v_norm.unsqueeze(-2)).amax(dim=2).sum(dim=2)[0].transpose(0, 1)
                    elif mode == "read_vector_sensitivity":
                        # Counterfactual read vector change when candidate k is removed from the normalized softmax:
                        # r - r_{-k} = (w_k / (1 - w_k)) * (v_k - r)
                        r_read = torch.matmul(attn_probs, v_slice)  # (1, G, H_g, L_q, D)
                        # Pairwise squared distance without a query x key x head_dim temporary.
                        squared_distance = (r_read.square().sum(-1, keepdim=True)
                                            + v_slice.square().sum(-1).unsqueeze(-2)
                                            - 2 * (r_read @ v_slice.transpose(-1, -2)))
                        diff_v = squared_distance.clamp_min(0).sqrt()
                        cf_scale = attn_probs / (1.0 - attn_probs).clamp_min(1e-4)
                        contrib = (cf_scale * diff_v * g_slice).amax(dim=2).sum(dim=2)[0].transpose(0, 1)
                    else:
                        raise ValueError(f"Unknown utility mode: {mode!r}")

                    row_util[k_start:k_stop] += contrib

                utilities[idx][b, valid_pos] = row_util
        return utilities
    finally:
        model.train(was_training)


def edgerock_training_loss(
    model: nn.Module,
    input_ids: Tensor,
    labels: Tensor | None = None,
    attention_mask: Tensor | None = None,
    *,
    utilities: dict[int, Tensor] | None = None,
    lambda_rank: float = 0.1,
    chunk_size: int | None = None,
    margin: float = 0.25,
    utility_mode: str = "attention_mass",
) -> dict[str, Any]:
    """Compute joint EdgeRock language modeling + RMA admission ranking loss."""
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    auto_labels = labels is None
    if auto_labels:
        labels = input_ids.masked_fill(~attention_mask.bool(), -100)

    base_model = getattr(model, "model", model)
    swa_layers = [int(i) for i in getattr(model.config, "fixed_memory_swa_layers", ())]

    if lambda_rank > 0.0 and utilities is None:
        utilities = compute_posthoc_utility(
            model,
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
            mode=utility_mode,
        )

    captured_mems = []
    for idx in swa_layers:
        layer = base_model.layers[idx]
        if hasattr(layer, "memory"):
            layer.memory._capture_admission_scores = True
            captured_mems.append(layer.memory)

    try:
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        logits = outputs.logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:]
        if auto_labels:
            shift_labels = shift_labels.masked_fill(~attention_mask[:, :-1].bool(), -100)
        shift_labels = shift_labels.contiguous()
        lm_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

        rank_losses: list[Tensor] = []
        per_layer_rank_loss: dict[int, float] = {}
        if lambda_rank > 0.0 and utilities is not None:
            for idx in swa_layers:
                layer = base_model.layers[idx]
                if not hasattr(layer, "memory"):
                    continue
                mem = layer.memory
                raw_scores = mem._last_raw_scores
                if raw_scores is None or idx not in utilities:
                    continue
                c_size = int(chunk_size) if chunk_size is not None else int(mem.max_chunk)
                l_rank = pairwise_admission_ranking_loss(
                    raw_scores,
                    utilities[idx],
                    attention_mask.bool(),
                    chunk_size=c_size,
                    margin=margin,
                )
                rank_losses.append(l_rank)
                per_layer_rank_loss[idx] = float(l_rank.detach().item())
    finally:
        for mem in captured_mems:
            mem._capture_admission_scores = False
            mem._last_raw_scores = None
            mem._last_hidden_u = None

    if rank_losses:
        rank_loss = torch.stack(rank_losses).mean()
    else:
        rank_loss = lm_loss.new_zeros(())

    total_loss = lm_loss + float(lambda_rank) * rank_loss
    return {
        "total_loss": total_loss,
        "lm_loss": lm_loss,
        "rank_loss": rank_loss,
        "per_layer_rank_loss": per_layer_rank_loss,
        "logits": logits,
    }
