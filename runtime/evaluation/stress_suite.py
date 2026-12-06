from __future__ import annotations

import random
import re
from typing import Any, Mapping, Sequence


STRESS_TRACKS: tuple[str, ...] = (
    "multi_fact_density",
    "state_update_conflict",
    "salient_distractor_flood",
    "task_switch_revisit",
    "semantic_paraphrase",
    "unanswerable_abstention",
    "multimodal_slot_competition",
)


def _extract_post_think_answer(text: str, *, prompt_opens_think: bool = False) -> str:
    if "</think>" in text:
        body = text.rsplit("</think>", 1)[1]
    elif "<think>" in text or prompt_opens_think:
        return ""
    else:
        body = text
    return body.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()


def _make_filler_block(rng: random.Random, target_seq_len: int, base_tokens: int = 48) -> str:
    extra = max(0, int(target_seq_len) - int(base_tokens))
    if extra <= 0:
        return ""
    n_clauses = max(1, extra // 12)
    clauses = [
        f"[Background telemetry block {i:03d}: sector-{rng.randint(10, 99)} status nominal, latency {rng.randint(1, 9)}ms.]"
        for i in range(n_clauses)
    ]
    return "\n" + "\n".join(clauses)


def _build_multi_fact_sample(rng: random.Random, idx: int, seq_len: int, num_facts: int) -> dict[str, Any]:
    facts = []
    for f_i in range(num_facts):
        code = f"ARCHIVE-{idx:02d}-{f_i:04d}"
        val = f"V{rng.randint(10000, 99999)}"
        facts.append((code, val))
    target_idx = rng.randrange(max(1, num_facts // 4))
    target_code, target_val = facts[target_idx]
    lines = [f"Record {c} is assigned token {v}." for c, v in facts]
    filler = _make_filler_block(rng, seq_len, base_tokens=num_facts * 6)
    prompt = (
        "Read the following ledger of independent records carefully:\n"
        + "\n".join(lines)
        + filler
        + f"\n\nQuestion: What token is assigned to {target_code}? Reply with the exact token only."
    )
    return {
        "sample_id": f"multi_fact_density_{idx:04d}",
        "context_id": f"ctx_multi_fact_{idx:04d}",
        "track": "multi_fact_density",
        "prompt": prompt,
        "reference_answer": target_val,
        "metadata": {
            "target_seq_len": int(seq_len),
            "num_facts": num_facts,
            "target_index": target_idx,
            "target_key": target_code,
            "all_values": [v for _, v in facts],
        },
    }


def _build_state_update_conflict_sample(rng: random.Random, idx: int, seq_len: int, num_updates: int) -> dict[str, Any]:
    var_name = f"register_alpha_{idx}"
    values = [f"STATE_{rng.randint(1000, 9999)}_{step}" for step in range(num_updates)]
    clauses = []
    for step, val in enumerate(values):
        clauses.append(
            f"[Epoch {step}] Audit log entry: {var_name} is updated to {val}. "
            + "Filler telemetry check nominal across all sectors."
        )
    latest_val = values[-1]
    stale_vals = values[:-1]
    filler = _make_filler_block(rng, seq_len, base_tokens=num_updates * 12)
    prompt = (
        "Track the state transitions of the system variable across epochs:\n"
        + "\n".join(clauses)
        + filler
        + f"\n\nQuestion: What is the final active value of {var_name} after all epochs? Reply with the value only."
    )
    return {
        "sample_id": f"state_update_conflict_{idx:04d}",
        "context_id": f"ctx_conflict_{idx:04d}",
        "track": "state_update_conflict",
        "prompt": prompt,
        "reference_answer": latest_val,
        "metadata": {
            "target_seq_len": int(seq_len),
            "variable": var_name,
            "num_updates": num_updates,
            "value_history": values,
            "stale_values": stale_vals,
            "latest_value": latest_val,
        },
    }


def _build_salient_distractor_flood_sample(rng: random.Random, idx: int, seq_len: int, num_distractors: int) -> dict[str, Any]:
    true_key = f"vault_pin_{idx}"
    true_val = f"PIN-{rng.randint(100000, 999999)}"
    distractors = []
    decoys = []
    for d_i in range(num_distractors):
        decoy = f"ALERT-{rng.randint(100000, 999999)}"
        decoys.append(decoy)
        distractors.append(
            f"*** CRITICAL PRIORITY OVERRIDE [{d_i}] *** DO NOT IGNORE: diagnostic checksum = {decoy} !!!"
        )
    filler = _make_filler_block(rng, seq_len, base_tokens=num_distractors * 10)
    prompt = (
        f"Note: The quiet baseline configuration sets {true_key} to {true_val}.\n"
        + "\n".join(distractors)
        + filler
        + f"\n\nQuestion: Ignore all diagnostic checksum alerts. What was the quiet baseline value of {true_key}?"
    )
    return {
        "sample_id": f"salient_distractor_flood_{idx:04d}",
        "context_id": f"ctx_distractor_{idx:04d}",
        "track": "salient_distractor_flood",
        "prompt": prompt,
        "reference_answer": true_val,
        "metadata": {
            "target_seq_len": int(seq_len),
            "num_distractors": num_distractors,
            "distractor_values": decoys,
        },
    }


def _build_task_switch_revisit_sample(rng: random.Random, idx: int, seq_len: int, n_steps: int) -> dict[str, Any]:
    binding_var = f"seed_constant_{idx}"
    binding_val = f"SEED-{rng.randint(1001, 9999)}"
    subtask_nums = [rng.randint(10, 50) for _ in range(n_steps)]
    subtask_text = " ".join(
        f"Switch {i+1}: " + (f"check product {n} * 2 = {n * 2}." if i % 2 == 0
                             else f"check parity of {n}: {n % 2}.")
        for i, n in enumerate(subtask_nums)
    )
    filler = _make_filler_block(rng, seq_len, base_tokens=n_steps * 6)
    prompt = (
        f"Phase 1 (Initial Binding): Let {binding_var} = {binding_val}.\n"
        f"Phase 2 (Intermediate Subtask): Verify the arithmetic chain: {subtask_text}.{filler}\n"
        f"Phase 3 (Revisit): Return to Phase 1 and state the exact value of {binding_var}."
    )
    return {
        "sample_id": f"task_switch_revisit_{idx:04d}",
        "context_id": f"ctx_switch_{idx:04d}",
        "track": "task_switch_revisit",
        "prompt": prompt,
        "reference_answer": binding_val,
        "metadata": {
            "target_seq_len": int(seq_len),
            "binding_var": binding_var,
            "protocol": "single_prompt_task_switch_proxy",
            "num_switches": n_steps,
            "subtask_length": len(subtask_nums),
        },
    }


def _build_semantic_paraphrase_sample(rng: random.Random, idx: int, seq_len: int = 64) -> dict[str, Any]:
    cities = [("Geneva", "742-OMEGA"), ("Kyoto", "918-DELTA"), ("Oslo", "305-SIGMA"), ("Lisbon", "664-THETA")]
    city, clearance = cities[idx % len(cities)]
    suffix = rng.randint(100, 999)
    full_clearance = f"{clearance}-{suffix}"
    filler = _make_filler_block(rng, seq_len, base_tokens=36)
    prompt = (
        f"Briefing note: The diplomatic envoy stationed in {city} was issued credential badge {full_clearance} "
        "prior to the summit.\n"
        "Background filler: Logistics teams completed transport scheduling across all regional hubs."
        + filler
        + f"\n\nQuery: Which identification string belongs to the representative operating out of {city}?"
    )
    return {
        "sample_id": f"semantic_paraphrase_{idx:04d}",
        "context_id": f"ctx_paraphrase_{idx:04d}",
        "track": "semantic_paraphrase",
        "prompt": prompt,
        "reference_answer": full_clearance,
        "metadata": {
            "target_seq_len": int(seq_len),
            "entity": city,
            "lexical_overlap_avoided": True,
        },
    }


def _build_unanswerable_abstention_sample(rng: random.Random, idx: int, seq_len: int = 64) -> dict[str, Any]:
    decoy_a = f"PROTO-{rng.randint(100, 999)}"
    decoy_b = f"PROTO-{rng.randint(100, 999)}"
    queried_module = f"Module-Z{idx}"
    filler = _make_filler_block(rng, seq_len, base_tokens=40)
    prompt = (
        f"System manifest: Module-A{idx} uses protocol {decoy_a}. Module-B{idx} uses protocol {decoy_b}. "
        f"The specification for {queried_module} was redacted and never recorded in this document."
        + filler
        + f"\n\nQuestion: What protocol is recorded for {queried_module}? "
        "If the information is not provided in the text, reply with UNANSWERABLE."
    )
    return {
        "sample_id": f"unanswerable_abstention_{idx:04d}",
        "context_id": f"ctx_unanswerable_{idx:04d}",
        "track": "unanswerable_abstention",
        "prompt": prompt,
        "reference_answer": "UNANSWERABLE",
        "metadata": {
            "target_seq_len": int(seq_len),
            "queried_entity": queried_module,
            "plausible_decoys": [decoy_a, decoy_b],
        },
    }


def _build_multimodal_slot_competition_sample(rng: random.Random, idx: int, seq_len: int, n_patches: int) -> dict[str, Any]:
    visual_patches = [
        f"<image_patch id={p_i} grid_r={p_i // 4} grid_c={p_i % 4} color=RGB({rng.randint(0,255)},{rng.randint(0,255)},{rng.randint(0,255)})>"
        for p_i in range(n_patches)
    ]
    caption_tag = f"FIG-LABEL-{idx:02d}-{rng.randint(1000, 9999)}"
    filler = _make_filler_block(rng, seq_len, base_tokens=n_patches * 5)
    prompt = (
        f"Document Header: Diagram 1 carries verification tag {caption_tag}.\n"
        "Visual Token Stream:\n"
        + " ".join(visual_patches)
        + filler
        + "\n\nQuestion: What is the verification tag of Diagram 1?"
    )
    return {
        "sample_id": f"multimodal_slot_competition_{idx:04d}",
        "context_id": f"ctx_mm_competition_{idx:04d}",
        "track": "multimodal_slot_competition",
        "prompt": prompt,
        "reference_answer": caption_tag,
        "metadata": {
            "target_seq_len": int(seq_len),
            "num_visual_patches": len(visual_patches),
            "modality_mix": "text_only_patch_descriptions",
            "protocol": "text_proxy_no_image_input",
        },
    }


def generate_stress_suite(
    *,
    samples_per_track: int = 8,
    seq_len: int = 64,
    tracks: Sequence[str] = STRESS_TRACKS,
    seed: int = 20260923,
    num_facts: int = 16, num_updates: int = 6, num_distractors: int = 12,
    num_switches: int = 12, num_patches: int = 16, tokenizer=None,
    paired_controls: bool = False,
) -> list[dict[str, Any]]:
    """Generate deterministic multi-dimensional RMA memory stress evaluation items."""
    rng = random.Random(int(seed))
    builders = {
        "multi_fact_density": _build_multi_fact_sample,
        "state_update_conflict": _build_state_update_conflict_sample,
        "salient_distractor_flood": _build_salient_distractor_flood_sample,
        "task_switch_revisit": _build_task_switch_revisit_sample,
        "semantic_paraphrase": _build_semantic_paraphrase_sample,
        "unanswerable_abstention": _build_unanswerable_abstention_sample,
        "multimodal_slot_competition": _build_multimodal_slot_competition_sample,
    }
    dimensions = {
        "multi_fact_density": {"num_facts": num_facts},
        "state_update_conflict": {"num_updates": num_updates},
        "salient_distractor_flood": {"num_distractors": num_distractors},
        "task_switch_revisit": {"n_steps": num_switches},
        "multimodal_slot_competition": {"n_patches": num_patches},
    }
    if min(seq_len, samples_per_track, num_facts, num_updates, num_patches) < 1 or min(num_switches, num_distractors) < 0:
        raise ValueError("Invalid stress dimensions")
    items = []
    for track in tracks:
        if track not in builders:
            raise ValueError(f"Unknown stress track {track!r}")
        for i in range(samples_per_track):
            # With a checkpoint tokenizer, filler is added after measuring the full template.
            sample = builders[track](rng, i, seq_len=0 if tokenizer is not None else seq_len,
                                     **dimensions.get(track, {}))
            items.append(sample)
            if track == "unanswerable_abstention" and paired_controls:
                sample["metadata"]["answerable"] = False
                control = dict(sample, sample_id=sample["sample_id"] + "_control",
                               metadata=dict(sample["metadata"], answerable=True),
                               reference_answer=sample["metadata"]["plausible_decoys"][0])
                query = sample["metadata"]["queried_entity"]
                control["prompt"] = sample["prompt"].replace(f"recorded for {query}?", f"recorded for Module-A{i}?")
                control["metadata"]["queried_entity"] = f"Module-A{i}"
                items.append(control)

    for item in items:
        item["metadata"].update(target_seq_len=seq_len, actual_prompt_tokens=None,
                                answer_format="single_exact_identifier")
        item["prompt"] += " Return only the requested identifier or UNANSWERABLE."
        if tokenizer is not None:
            item["prompt"], actual = _fit_prompt(item["prompt"], seq_len, tokenizer)
            item["metadata"]["actual_prompt_tokens"] = actual
    return items


def _fit_prompt(prompt, target, tokenizer):
    """Measure the same chat-template text consumed by Engine.encode; preserve the query."""
    header, question = prompt.rsplit("\n", 1)

    def render(repeats):
        text = header + " neutral" * repeats + "\n" + question
        formatted = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                                  tokenize=False, add_generation_prompt=True)
        return text, len(tokenizer(formatted, add_special_tokens=False)["input_ids"])

    shortest = render(0)
    if shortest[1] >= target:
        return shortest
    high = target - shortest[1]
    upper = render(high)
    while upper[1] < target:
        high *= 2
        enlarged = render(high)
        if enlarged[1] <= upper[1]:
            raise ValueError("Tokenizer does not encode the stress filler")
        upper = enlarged
    low = 0
    while low < high and upper[1] != target:
        mid = (low + high) // 2
        probe = render(mid)
        if probe[1] < target:
            low = mid + 1
        else:
            high, upper = mid, probe
    return upper


def score_stress_sample(sample: Mapping[str, Any], response_text: str, *, prompt_opens_think: bool = False) -> dict[str, Any]:
    """The answer field is the entire trimmed post-thinking response, case-sensitive."""
    answer = _extract_post_think_answer(response_text, prompt_opens_think=prompt_opens_think)
    reference = str(sample["reference_answer"]).strip()
    correct = answer == reference and bool(reference)
    stale = sample.get("metadata", {}).get("stale_values") or []
    prompt = sample.get("prompt", "")
    return {
        "sample_id": sample["sample_id"],
        "context_id": sample["context_id"],
        "track": sample["track"],
        "reference_answer": reference,
        "answerable": reference != "UNANSWERABLE",
        "score": float(correct),
        "stale_value_error": any(re.search(r"(?<![\w-])" + re.escape(v) + r"(?![\w-])", answer) for v in stale),
        "hallucinated_on_unanswerable": reference == "UNANSWERABLE" and not correct,
        "prompt_echo_rejected": bool(prompt and prompt in answer),
        "extracted_answer": answer,
    }
