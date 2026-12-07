from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from .interventions import MemoryInterventionSpec, apply_memory_interventions
from .recorder import MemoryDiagnosticsRecorder


@dataclass(frozen=True)
class VariableBindingProbe:
    input_ids: Tensor
    refresh_input_ids: Tensor
    binding_positions: tuple[int, ...]
    target_token_id: int
    distractor_token_id: int


def build_variable_binding_probe(
    *,
    vocab_size: int = 256,
    seq_len: int = 16,
    binding_positions: tuple[int, ...] = (1, 2),
    target_token_id: int = 42,
    distractor_token_id: int = 99,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> VariableBindingProbe:
    """Construct a synthetic delayed variable-binding probe with baseline and refresh-hinted variants."""
    gen = torch.Generator(device=device).manual_seed(int(seed))
    ids = torch.randint(10, int(vocab_size), (1, int(seq_len)), generator=gen, device=device)
    for pos in binding_positions:
        if 0 <= int(pos) < seq_len:
            ids[0, int(pos)] = int(target_token_id)

    refresh_ids = ids.clone()
    # Place a local state-refresh echo inside the final sliding window just before the query token
    refresh_pos = max(0, int(seq_len) - 2)
    refresh_ids[0, refresh_pos] = int(target_token_id)
    return VariableBindingProbe(
        input_ids=ids,
        refresh_input_ids=refresh_ids,
        binding_positions=tuple(int(p) for p in binding_positions),
        target_token_id=int(target_token_id),
        distractor_token_id=int(distractor_token_id),
    )


def build_semantic_binding_probe(
    tokenizer,
    *,
    initial_value: str = "red",
    updated_value: str = "blue",
    delay: str = "",
    device: str | torch.device = "cpu",
) -> VariableBindingProbe:
    """Test an assignment, update, copy, and overwrite. The query asks for the saved copy."""
    if not initial_value.strip() or not updated_value.strip() or initial_value == updated_value:
        raise ValueError("The two assigned values must be distinct and nonempty")
    before_update = f"Set source to {initial_value}. Update source to "
    before_copy = before_update + updated_value + ". Copy the current value of "
    context = before_copy + f"source into saved. Reset source to {initial_value}. {delay}"
    query = "\nWhat value does saved hold? Answer:"
    prompt = context + query
    refreshed = context + f"\nState refresh: saved holds {updated_value}." + query
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    spans = [(len(before_update), len(before_update) + len(updated_value)),
             (len(before_copy), len(before_copy) + len("source"))]
    tracked = tuple(i for i, (start, end) in enumerate(encoded["offset_mapping"])
                    if any(start < stop and end > begin for begin, stop in spans))
    if not tracked:
        raise ValueError("The tokenizer must return character offsets for the binding records")

    def answer_id(value):
        completed = tokenizer.encode(prompt + " " + value, add_special_tokens=False)
        if completed[:-1] != ids:
            raise ValueError(f"{value!r} must be a single next token after the query")
        return completed[-1]

    target, distractor = answer_id(updated_value), answer_id(initial_value)
    if target == distractor:
        raise ValueError("The assigned values must encode to distinct answer tokens")
    return VariableBindingProbe(
        input_ids=torch.tensor([ids], device=device),
        refresh_input_ids=torch.tensor([tokenizer.encode(refreshed, add_special_tokens=False)], device=device),
        binding_positions=tracked,
        target_token_id=target,
        distractor_token_id=distractor,
    )


@torch.no_grad()
def run_variable_binding_attribution(
    model: nn.Module,
    probe: VariableBindingProbe,
) -> dict[str, Any]:
    """Compare causal interventions on a variable-binding probe and report the supported failure mode.

    Attribution taxonomy:
        1. `correct`: Baseline already predicts `target_token_id` as its next token.
        2. `admission_failure`: Baseline drops binding positions from committed RMA state, and forcing
           retention (`force_retain_positions`) improves target logit margin.
        3. `read_gate_closed`: RMA read gate is closed (zero post-gate norm / zero gate mean across layers).
        4. `write_representation_failure`: Binding positions are retained, read gate is open, and query attends
           to the slots, yet masking written representations (`mask_source_positions`) causes no degradation.
        5. `read_routing_failure`: Binding positions are retained with non-trivial written representations,
           but query-time RMA read places high weight on the null slot or ablating RMA read changes little,
           whereas local state refresh (`refresh_input_ids`) improves target margin.
        6. `reasoning_utilization_failure`: RMA reads the binding record, yet only explicit intermediate
           state refresh resolves the variable chain.
        7. `insufficient_evidence`: Multiple interventions produce indistinguishable effects without a single
           isolatable causal bottleneck.
    """
    was_training = model.training
    model.eval()
    try:
        swa_layers = [int(i) for i in getattr(model.config, "fixed_memory_swa_layers", ())]
        pos_set = set(probe.binding_positions)

        def _eval_with_spec(ids: Tensor, spec: MemoryInterventionSpec | None = None) -> dict[str, Any]:
            rec = MemoryDiagnosticsRecorder(track_positions=pos_set)
            with rec.attach(model):
                if spec is not None:
                    with apply_memory_interventions(model, spec):
                        out = model(input_ids=ids, use_cache=True)
                else:
                    out = model(input_ids=ids, use_cache=True)
            last_logits = out.logits[0, -1].float()
            target_logit = float(last_logits[probe.target_token_id].item())
            distractor_logit = float(last_logits[probe.distractor_token_id].item())
            margin = target_logit - distractor_logit
            pred_id = int(last_logits.argmax().item())
            diag = rec.summary()
            survived_any = any(
                diag["layers"][l_idx]["tracked_lifecycle"][p]["survived_to_query"]
                for l_idx in swa_layers
                if l_idx in diag["layers"]
                for p in pos_set
            )
            read_any = any(
                diag["layers"][l_idx]["tracked_lifecycle"][p]["read_at_query"]
                for l_idx in swa_layers
                if l_idx in diag["layers"]
                for p in pos_set
            )
            mean_null = 0.0
            max_gate = 0.0
            max_gate_mean = 0.0
            max_pre_norm = 0.0
            max_post_norm = 0.0
            count_null = 0
            for l_idx in swa_layers:
                if l_idx in diag["layers"] and diag["layers"][l_idx]["read_events"]:
                    ev = diag["layers"][l_idx]["read_events"][-1]
                    mean_null += ev["mean_null_attention_weight"]
                    max_gate_mean = max(max_gate_mean, abs(float(ev["gate_mean"])))
                    max_gate = max(max_gate, float(ev["max_abs_gate"]))
                    if ev["max_abs_gate"] > 1e-6:
                        max_pre_norm = max(max_pre_norm, float(ev["pre_gate_rms_norm"]))
                    max_post_norm = max(max_post_norm, float(ev["post_gate_rms_norm"]))
                    count_null += 1
            mean_null = mean_null / max(1, count_null)
            return {
                "target_logit": target_logit,
                "distractor_logit": distractor_logit,
                "margin": margin,
                "predicted_token_id": pred_id,
                "survived_to_query": survived_any,
                "read_at_query": read_any,
                "mean_null_attention_weight": mean_null,
                "max_gate_mean": max_gate_mean,
                "max_abs_gate": max_gate,
                "max_pre_gate_norm": max_pre_norm,
                "max_post_gate_norm": max_post_norm,
                "is_oracle_diagnostic": bool(spec.is_oracle_diagnostic) if spec is not None else False,
                "diagnostics": diag,
            }

        baseline = _eval_with_spec(probe.input_ids, None)
        force_retain = _eval_with_spec(
            probe.input_ids,
            MemoryInterventionSpec(force_retain_positions=pos_set),
        )
        write_masked = _eval_with_spec(
            probe.input_ids,
            MemoryInterventionSpec(force_retain_positions=pos_set, mask_source_positions=pos_set),
        )
        read_ablated = _eval_with_spec(
            probe.input_ids,
            MemoryInterventionSpec(ablate_layers=set(swa_layers)),
        )
        refresh_hint = _eval_with_spec(probe.refresh_input_ids, None)

        category, active_signals = _classify_signatures(
            baseline, force_retain, write_masked, read_ablated, refresh_hint, probe.target_token_id
        )
        return {
            "failure_category": category,
            "active_failure_signals": active_signals,
            "baseline": baseline,
            "interventions": {
                "force_retain": force_retain,
                "write_masked": write_masked,
                "read_ablated": read_ablated,
                "refresh_hint": refresh_hint,
            },
        }
    finally:
        model.train(was_training)


@torch.no_grad()
def verify_attribution_under_injected_faults(
    model: nn.Module,
    probe: VariableBindingProbe,
) -> dict[str, dict[str, Any]]:
    """Inject 4 controlled faults (admission drop, zero gate, KV corruption, routing failure) and verify attribution."""
    from copy import deepcopy

    swa_layers = [int(i) for i in getattr(model.config, "fixed_memory_swa_layers", ())]
    last_swa = swa_layers[-1]
    pos_set = set(probe.binding_positions)

    def _make_base_working_model() -> nn.Module:
        m = deepcopy(model).eval()
        nn.init.zeros_(m.model.embed_tokens.weight)
        m.model.embed_tokens.weight.data[probe.target_token_id].fill_(1.0)
        for idx in swa_layers:
            mem = m.model.layers[idx].memory
            mem.capacity = 2
            mem.admission_policy = "learned"
            nn.init.constant_(mem.read_scale, 0.95 if idx == last_swa else 0.0)
            nn.init.zeros_(mem.read_gate_weight)
            nn.init.constant_(mem.read_gate_bias, 4.0)
            nn.init.zeros_(mem.q_proj.weight)
            nn.init.zeros_(mem.k_proj.weight)
            nn.init.eye_(mem.v_proj.weight[: mem.v_proj.weight.shape[0], : mem.v_proj.weight.shape[1]])
            nn.init.eye_(mem.o_proj.weight[: mem.o_proj.weight.shape[0], : mem.o_proj.weight.shape[1]])
            nn.init.zeros_(mem.admission_down.weight)
            nn.init.zeros_(mem.admission_up.weight)

        with apply_memory_interventions(m, MemoryInterventionSpec(force_retain_positions=pos_set)):
            out_ret = m.model(input_ids=probe.input_ids, use_cache=True)
        with apply_memory_interventions(
            m, MemoryInterventionSpec(force_retain_positions=pos_set, mask_source_positions=pos_set)
        ):
            out_msk = m.model(input_ids=probe.input_ids, use_cache=True)

        h_ret = out_ret.last_hidden_state[0, -1].detach().float()
        h_msk = out_msk.last_hidden_state[0, -1].detach().float()
        delta_h = h_ret - h_msk
        direction = delta_h / delta_h.norm().clamp_min(1e-6)

        m.lm_head.weight.data.zero_()
        m.lm_head.weight.data[probe.target_token_id] = direction.to(m.lm_head.weight.dtype) * 25.0
        m.lm_head.weight.data[probe.distractor_token_id] = -direction.to(m.lm_head.weight.dtype) * 25.0
        return m

    # 1. Admission drop fault: recency evicts (1, 2) in favour of (6, 7), while force_retain recovers (1, 2)
    m_adm = _make_base_working_model()
    for idx in swa_layers:
        m_adm.model.layers[idx].memory.admission_policy = "recency"
    res_adm = run_variable_binding_attribution(m_adm, probe)

    # 2. Zero-gate fault: read_scale == 0.0 -> gate is 0.0
    m_gate = _make_base_working_model()
    for idx in swa_layers:
        nn.init.zeros_(m_gate.model.layers[idx].memory.read_scale)
    res_gate = run_variable_binding_attribution(m_gate, probe)

    # 3. KV corruption fault: v_proj is zeroed so written values are identically zero even when retained and attended
    m_kv = _make_base_working_model()
    for idx in swa_layers:
        nn.init.zeros_(m_kv.model.layers[idx].memory.v_proj.weight)
    res_kv = run_variable_binding_attribution(m_kv, probe)

    # 4. Read routing fault: null_bias is set to +50.0 under capacity_aware mode so null attention weight ~ 1.0
    m_route = _make_base_working_model()
    for idx in swa_layers:
        mem = m_route.model.layers[idx].memory
        mem.null_logit_mode = "capacity_aware"
        mem.null_bias = nn.Parameter(torch.full((mem.heads,), 50.0))
    res_route = run_variable_binding_attribution(m_route, probe)

    return {
        "admission_drop_fault": res_adm,
        "zero_gate_fault": res_gate,
        "kv_corruption_fault": res_kv,
        "read_routing_fault": res_route,
    }


def _classify_signatures(baseline, force_retain, write_masked, read_ablated, refresh_hint, target_token_id):
    """Apply the probe rules to the five recorded outputs without rerunning the model."""
    active_signals: list[str] = []
    if not baseline["survived_to_query"]:
        active_signals.append("admission_dropped")
    if force_retain["max_abs_gate"] <= 1e-6:
        active_signals.append("read_gate_closed")
    if not force_retain["read_at_query"] or force_retain["mean_null_attention_weight"] >= 0.50:
        active_signals.append("read_unattended_or_null_dominated")
    if (force_retain["max_abs_gate"] > 1e-6 and force_retain["max_pre_gate_norm"] > 1e-6
            and force_retain["max_post_gate_norm"] <= 1e-6):
        active_signals.append("downstream_projection_insensitive")
    if (
        force_retain["max_abs_gate"] > 1e-6
        and force_retain["read_at_query"]
        and force_retain["mean_null_attention_weight"] < 0.50
        and "downstream_projection_insensitive" not in active_signals
        and abs(force_retain["margin"] - write_masked["margin"]) <= 1e-5
        and (
            force_retain["max_pre_gate_norm"] <= 1e-6
            or refresh_hint["margin"] > force_retain["margin"] + 1e-4
        )
    ):
        active_signals.append("write_representation_insensitive")

    candidates = []
    if (not baseline["survived_to_query"]) and (force_retain["margin"] > baseline["margin"] + 1e-5):
        candidates.append("admission_failure")
    if "read_gate_closed" in active_signals:
        candidates.append("read_gate_closed")
    if "write_representation_insensitive" in active_signals:
        candidates.append("write_representation_failure")
    if "read_unattended_or_null_dominated" in active_signals and force_retain["survived_to_query"]:
        candidates.append("read_routing_failure")
    if baseline["predicted_token_id"] == target_token_id:
        category = "correct"
    elif len(candidates) == 1 and "downstream_projection_insensitive" not in active_signals:
        category = candidates[0]
    elif (not candidates and baseline["read_at_query"]
          and abs(baseline["margin"] - read_ablated["margin"]) > 1e-4
          and refresh_hint["margin"] > baseline["margin"] + 1e-4):
        category = "reasoning_utilization_failure"
    else:
        category = "insufficient_evidence"
    return category, active_signals
