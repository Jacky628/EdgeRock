from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .losses import compute_posthoc_utility, edgerock_training_loss, pairwise_admission_ranking_loss


@dataclass(frozen=True)
class StageRecipe:
    name: str
    description: str
    max_seq_len: int
    lambda_rank: float
    utility_mode: str
    freeze_backbone: bool
    detach_scorer_input: bool
    default_lr: float


STAGE_RECIPES: dict[str, StageRecipe] = {
    "M0": StageRecipe(
        name="M0",
        description="RMA Warmup & Alignment: freeze Qwen3.5 backbone, train RMA writer/reader/scorer with post-hoc admission supervision.",
        max_seq_len=16384,
        lambda_rank=0.25,
        utility_mode="attention_mass",
        freeze_backbone=True,
        detach_scorer_input=True,
        default_lr=2e-4,
    ),
    "R": StageRecipe(
        name="R",
        description="Long-Context Reasoning Continued Pretraining: unfreeze all layers + RMA up to 64K-256K with pairwise admission ranking loss.",
        max_seq_len=65536,
        lambda_rank=0.10,
        utility_mode="attention_mass",
        freeze_backbone=False,
        detach_scorer_input=True,
        default_lr=5e-5,
    ),
    "S": StageRecipe(
        name="S",
        description="Supervised Reasoning & Multimodal Alignment: assistant <think> protocol + vision alignment + read-vector sensitivity admission supervision.",
        max_seq_len=32768,
        lambda_rank=0.10,
        utility_mode="read_vector_sensitivity",
        freeze_backbone=False,
        detach_scorer_input=True,
        default_lr=2e-5,
    ),
    "RLVR": StageRecipe(
        name="RLVR",
        description="Reinforcement Learning with Verifiable Rewards: reward-weighted policy optimization with auxiliary admission ranking regularization.",
        max_seq_len=32768,
        lambda_rank=0.05,
        utility_mode="attention_mass",
        freeze_backbone=False,
        detach_scorer_input=True,
        default_lr=1e-6,
    ),
}


def configure_stage_trainable_params(model: nn.Module, stage: str) -> dict[str, Any]:
    """Configure parameter `requires_grad` and scorer detachment for a given training stage."""
    if stage not in STAGE_RECIPES:
        raise ValueError(f"Unknown training stage {stage!r}; expected one of {tuple(STAGE_RECIPES)}")
    recipe = STAGE_RECIPES[stage]

    base_model = getattr(model, "model", model)
    for layer in getattr(base_model, "layers", ()):
        if hasattr(layer, "memory"):
            layer.memory.detach_scorer_input = recipe.detach_scorer_input

    total_params = 0
    trainable_params = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total_params += n
        if recipe.freeze_backbone:
            is_branch = (
                ".memory." in name
                or name.startswith("memory.")
                or ".mlp.sidecar_" in name
                or name.endswith(".residual_pad")
            )
            param.requires_grad_(is_branch)
        else:
            param.requires_grad_(True)
        if param.requires_grad:
            trainable_params += n

    return {
        "stage": recipe.name,
        "description": recipe.description,
        "freeze_backbone": recipe.freeze_backbone,
        "detach_scorer_input": recipe.detach_scorer_input,
        "lambda_rank": recipe.lambda_rank,
        "utility_mode": recipe.utility_mode,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
    }


class StageTrainer:
    """Lightweight stage-aware trainer executing joint LM/RLVR + RMA admission ranking updates."""

    def __init__(
        self,
        model: nn.Module,
        *,
        stage: str = "M0",
        lr: float | None = None,
        weight_decay: float = 0.01,
        lambda_rank: float | None = None,
    ):
        if stage not in STAGE_RECIPES:
            raise ValueError(f"Unknown stage {stage!r}")
        self.model = model
        self.recipe = STAGE_RECIPES[stage]
        self.stage_summary = configure_stage_trainable_params(model, stage)
        self.lambda_rank = self.recipe.lambda_rank if lambda_rank is None else float(lambda_rank)
        learning_rate = self.recipe.default_lr if lr is None else float(lr)
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise ValueError(
                f"Stage {stage!r} freezes the backbone and left 0 trainable parameters; "
                "use a model with RMA or sidecar branches or select an unfrozen stage ('R', 'S', 'RLVR')."
            )
        self.optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)

    def train_step(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
        attention_mask: Tensor | None = None,
        utilities: dict[int, Tensor] | None = None,
    ) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad()
        loss_dict = edgerock_training_loss(
            self.model,
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
            utilities=utilities,
            lambda_rank=self.lambda_rank,
            utility_mode=self.recipe.utility_mode,
        )
        loss_dict["total_loss"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad and p.grad is not None],
            max_norm=1.0,
        )
        self.optimizer.step()
        return {
            "total_loss": float(loss_dict["total_loss"].detach().item()),
            "lm_loss": float(loss_dict["lm_loss"].detach().item()),
            "rank_loss": float(loss_dict["rank_loss"].detach().item()),
            "grad_norm": float(grad_norm.detach().item() if isinstance(grad_norm, Tensor) else grad_norm),
        }

    def rlvr_step(
        self,
        sequences: Tensor,
        reward_scores: Tensor,
        *,
        response_mask: Tensor | None = None,
        attention_mask: Tensor | None = None,
    ) -> dict[str, float]:
        """Reward-weighted policy gradient + admission ranking step for RLVR."""
        self.model.train()
        self.optimizer.zero_grad()
        if attention_mask is None:
            attention_mask = torch.ones_like(sequences)
        if response_mask is None:
            response_mask = attention_mask[:, 1:].float()
        else:
            response_mask = response_mask[:, 1:].float()

        rewards = reward_scores.to(device=sequences.device, dtype=torch.float32).view(-1)
        if rewards.numel() > 1 and float(rewards.std().item()) > 1e-6:
            advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
        else:
            advantages = rewards

        base_model = getattr(self.model, "model", self.model)
        swa_layers = [int(i) for i in getattr(self.model.config, "fixed_memory_swa_layers", ())]
        utilities = compute_posthoc_utility(
            self.model,
            input_ids=sequences,
            attention_mask=attention_mask,
            mode=self.recipe.utility_mode,
        )
        for idx in swa_layers:
            layer = base_model.layers[idx]
            if hasattr(layer, "memory"):
                layer.memory._capture_admission_scores = True

        outputs = self.model(input_ids=sequences, attention_mask=attention_mask, use_cache=False)
        logits = outputs.logits[:, :-1, :]
        targets = sequences[:, 1:]
        log_probs = F.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        seq_log_prob = (log_probs * response_mask).sum(dim=-1) / response_mask.sum(dim=-1).clamp_min(1.0)
        policy_loss = -(advantages.detach() * seq_log_prob).mean()

        rank_losses = []
        for idx in swa_layers:
            layer = base_model.layers[idx]
            if hasattr(layer, "memory") and layer.memory._last_raw_scores is not None and idx in utilities:
                rank_losses.append(
                    pairwise_admission_ranking_loss(
                        layer.memory._last_raw_scores,
                        utilities[idx],
                        attention_mask.bool(),
                        chunk_size=int(layer.memory.max_chunk),
                    )
                )
        rank_loss = torch.stack(rank_losses).mean() if rank_losses else policy_loss.new_zeros(())
        total_loss = policy_loss + self.lambda_rank * rank_loss
        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad and p.grad is not None],
            max_norm=1.0,
        )
        self.optimizer.step()
        return {
            "total_loss": float(total_loss.detach().item()),
            "policy_loss": float(policy_loss.detach().item()),
            "rank_loss": float(rank_loss.detach().item()),
            "mean_reward": float(rewards.mean().item()),
            "grad_norm": float(grad_norm.detach().item() if isinstance(grad_norm, Tensor) else grad_norm),
        }
