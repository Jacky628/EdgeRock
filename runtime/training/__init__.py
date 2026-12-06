from .ablations import (
    ParameterMatchedSidecarMLP,
    audit_architecture_and_state,
    build_ablation_config,
    build_ablation_model,
    convert_qwen35_to_edgerock,
)
from .losses import (
    compute_posthoc_utility,
    edgerock_training_loss,
    pairwise_admission_ranking_loss,
)
from .minimal_case import run_minimal_scorer_repro
from .stages import STAGE_RECIPES, StageRecipe, StageTrainer, configure_stage_trainable_params

__all__ = [
    "ParameterMatchedSidecarMLP",
    "STAGE_RECIPES",
    "StageRecipe",
    "StageTrainer",
    "audit_architecture_and_state",
    "build_ablation_config",
    "build_ablation_model",
    "compute_posthoc_utility",
    "configure_stage_trainable_params",
    "convert_qwen35_to_edgerock",
    "edgerock_training_loss",
    "pairwise_admission_ranking_loss",
    "run_minimal_scorer_repro",
]
