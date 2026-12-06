from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Any, Iterable

import torch
from torch import Tensor, nn


class MemoryDiagnosticsRecorder:
    """Records per-commit-boundary and query-time RMA diagnostics and tracked token lifecycles."""

    def __init__(self, track_positions: Iterable[int] | None = None):
        self.track_positions: set[int] = {int(p) for p in (track_positions or ())}
        self.layers: dict[int, dict[str, Any]] = {}

    def _ensure_layer(self, layer_idx: int) -> dict[str, Any]:
        if layer_idx not in self.layers:
            self.layers[layer_idx] = {
                "commit_events": [],
                "read_events": [],
                "tracked_lifecycle": {
                    pos: {
                        "position": pos,
                        "entered_pending": False,
                        "admitted_committed": False,
                        "evicted_at_block": None,
                        "in_bank_after_commit": False,
                        "survived_to_query": False,
                        "read_at_query": False,
                        "query_attention_weight": 0.0,
                        "max_query_attention_weight": 0.0,
                    }
                    for pos in sorted(self.track_positions)
                },
            }
        return self.layers[layer_idx]

    def record_pending_positions(self, layer_idx: int, positions: Tensor, valid_mask: Tensor | None = None) -> None:
        info = self._ensure_layer(layer_idx)
        pos_flat = positions[valid_mask].flatten() if valid_mask is not None else positions.flatten()
        present = {int(x) for x in pos_flat.detach().cpu().tolist() if int(x) >= 0}
        for pos in self.track_positions:
            if pos in present:
                info["tracked_lifecycle"][pos]["entered_pending"] = True

    def record_commit_boundary(
        self,
        layer_idx: int,
        *,
        block_index: int,
        current_step: int,
        committed_scores: Tensor,
        committed_positions: Tensor,
        candidate_positions: Tensor | None = None,
        chunk_size: int = 256,
    ) -> None:
        """Record a commit boundary event.

        Args:
            committed_scores: (B, G, K) float tensor of committed slot scores.
            committed_positions: (B, G, K) int tensor of committed slot positions (-1 for empty).
            candidate_positions: optional (B, G, C) or (B, C) positions in the just-committed chunk.
        """
        info = self._ensure_layer(layer_idx)
        scores_cpu = committed_scores.detach().float().cpu()
        pos_cpu = committed_positions.detach().long().cpu()
        valid_slots = pos_cpu >= 0

        # Threshold tau_{b,g}: minimum finite score among valid committed slots
        finite_scores = torch.where(valid_slots & torch.isfinite(scores_cpu), scores_cpu, torch.tensor(math.inf))
        min_scores = finite_scores.amin(dim=-1)
        min_scores = torch.where(torch.isfinite(min_scores), min_scores, torch.zeros_like(min_scores))
        threshold_tau = float(min_scores.mean().item())

        # Entry rate: fraction of chunk candidates that entered committed bank at this boundary
        if candidate_positions is not None:
            cand_cpu = candidate_positions.detach().long().cpu()
            if cand_cpu.ndim == 2:
                cand_cpu = cand_cpu[:, None, :].expand(-1, pos_cpu.shape[1], -1)
            in_bank = (pos_cpu.unsqueeze(-1) == cand_cpu.unsqueeze(-2)) & (cand_cpu.unsqueeze(-2) >= 0)
            entered = in_bank.any(dim=-2).float().sum(dim=-1) / max(1, int(chunk_size))
            entry_rate = float(entered.mean().item())
        else:
            recent_start = max(0, int(current_step) - int(chunk_size))
            recent_mask = valid_slots & (pos_cpu >= recent_start) & (pos_cpu < int(current_step))
            entry_rate = float(recent_mask.float().sum(dim=-1).mean().item() / max(1, int(chunk_size)))

        # Anchor age distribution (t - p)
        ages = (int(current_step) - pos_cpu).masked_select(valid_slots).float()
        if ages.numel() > 0:
            mean_age = float(ages.mean().item())
            p90_age = float(torch.quantile(ages, 0.90).item())
        else:
            mean_age = 0.0
            p90_age = 0.0

        # Pairwise KV-group Jaccard position overlap
        groups = pos_cpu.shape[1]
        jaccards: list[float] = []
        for b in range(pos_cpu.shape[0]):
            group_sets = [
                {int(p) for p in pos_cpu[b, g][valid_slots[b, g]].tolist()}
                for g in range(groups)
            ]
            for g1 in range(groups):
                for g2 in range(g1 + 1, groups):
                    union = len(group_sets[g1] | group_sets[g2])
                    inter = len(group_sets[g1] & group_sets[g2])
                    jaccards.append(float(inter / union) if union > 0 else 1.0)
        group_jaccard = float(sum(jaccards) / len(jaccards)) if jaccards else 1.0

        # Update tracked position lifecycles
        committed_set = {int(p) for p in pos_cpu[valid_slots].tolist()}
        for pos, lc in info["tracked_lifecycle"].items():
            if pos < int(current_step):
                lc["entered_pending"] = True
            lc["in_bank_after_commit"] = pos in committed_set
            if pos in committed_set:
                lc["admitted_committed"] = True
            elif lc["admitted_committed"] and lc["evicted_at_block"] is None:
                lc["evicted_at_block"] = int(block_index)

        info["commit_events"].append(
            {
                "block_index": int(block_index),
                "step": int(current_step),
                "threshold_tau": threshold_tau,
                "entry_rate": entry_rate,
                "mean_anchor_age": mean_age,
                "p90_anchor_age": p90_age,
                "group_jaccard_overlap": group_jaccard,
                "valid_slot_count": float(valid_slots.float().sum(dim=-1).mean().item()),
            }
        )

    def record_read_step(
        self,
        layer_idx: int,
        *,
        null_attention_weight: Tensor,
        max_slot_weight: Tensor,
        pre_gate_output: Tensor,
        post_gate_output: Tensor,
        gate_values: Tensor,
        committed_positions: Tensor | None = None,
        slot_weights: Tensor | None = None,
    ) -> None:
        info = self._ensure_layer(layer_idx)
        null_w = float(null_attention_weight.detach().float().mean().item())
        max_w = float(max_slot_weight.detach().float().mean().item())
        pre_norm = float(pre_gate_output.detach().float().norm(dim=-1).mean().item())
        post_norm = float(post_gate_output.detach().float().norm(dim=-1).mean().item())
        gate_mean = float(gate_values.detach().float().mean().item())

        for lc in info["tracked_lifecycle"].values():
            lc.update(survived_to_query=False, read_at_query=False, query_attention_weight=0.0)
        if committed_positions is not None and slot_weights is not None and self.track_positions:
            pos_cpu = committed_positions.detach().long().cpu()  # (B, G, K)
            w_cpu = slot_weights.detach().float().cpu()
            while w_cpu.ndim > 4:
                w_cpu = w_cpu.amax(dim=1)
            w_group = w_cpu.amax(dim=2)  # (B, G, K)
            for pos, lc in info["tracked_lifecycle"].items():
                match = pos_cpu == int(pos)
                if match.any():
                    lc["survived_to_query"] = True
                    weight_val = float(w_group[match].amax().item())
                    lc["query_attention_weight"] = weight_val
                    lc["read_at_query"] = bool(weight_val > 1e-4)
                    lc["max_query_attention_weight"] = max(lc["max_query_attention_weight"], weight_val)
                else:
                    lc["query_attention_weight"] = 0.0
                    lc["read_at_query"] = False

        info["read_events"].append(
            {
                "mean_null_attention_weight": null_w,
                "max_slot_weight": max_w,
                "mean_max_slot_weight": max_w,
                "pre_gate_norm": pre_norm,
                "pre_gate_rms_norm": pre_norm,
                "post_gate_norm": post_norm,
                "post_gate_rms_norm": post_norm,
                "max_abs_gate": float(gate_values.detach().abs().max().item()),
                "mean_gate": gate_mean,
                "gate_mean": gate_mean,
                "read_positions": None if committed_positions is None else committed_positions.detach().long().cpu().tolist(),
            }
        )

    @contextmanager
    def attach(self, model: nn.Module):
        base_model = getattr(model, "model", model)
        attached = []
        for idx, layer in enumerate(getattr(base_model, "layers", ())):
            if hasattr(layer, "memory"):
                layer.memory._diagnostics_recorder = self
                self._ensure_layer(idx)
                attached.append(layer.memory)
        try:
            yield self
        finally:
            for mem in attached:
                mem._diagnostics_recorder = None

    def summary(self) -> dict[str, Any]:
        return {
            "tracked_positions": sorted(self.track_positions),
            "layers": self.layers,
        }
