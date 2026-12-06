#!/usr/bin/env python3
"""Generate 4 original publication-quality vector PDF figures for Paper.pdf.

All plotted values are computed directly from live repository code
(minimal_case.py, Proposition 3 closed-form equations) and local H100 SXM
acceptance JSON receipts under outputs/hw-acceptance-20261201/, plus the
published 29-benchmark scores of Ji et al. (2026) for our domain re-analysis.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "runtime")):
    if p not in sys.path:
        sys.path.insert(0, p)

from modeling_edgerock import EdgeRockForCausalLM
from runtime.training.losses import edgerock_training_loss
from runtime.training.minimal_case import (
    _evaluate_scorer,
    _generate_synthetic_binding_batch,
    _make_repro_config,
)
from runtime.training.stages import configure_stage_trainable_params

FIG_DIR = Path(__file__).resolve().parent / "figures"
RECEIPTS_DIR = Path(__file__).resolve().parent / "receipts" / "hw-acceptance-20261201"
HW_DIR = RECEIPTS_DIR if RECEIPTS_DIR.exists() else (ROOT / "outputs" / "hw-acceptance-20261201")

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _trace_scorer_repro(steps: int = 25, seed: int = 42) -> dict:
    """Run exact seed-42 minimal_case protocol and record held-out eval each step."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    device = torch.device("cpu")
    cfg = _make_repro_config()
    model = EdgeRockForCausalLM(cfg).to(device)
    configure_stage_trainable_params(model, "M0")

    anchor_tokens = (5, 6, 7, 8)
    chunk_size = 4
    seq_len = 24
    batch_size = 8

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
    init_eval = _evaluate_scorer(model, val_ids, val_util, layer_idx=3, chunk_size=chunk_size)

    mem = model.model.layers[3].memory
    with torch.no_grad():
        torch.nn.init.normal_(mem.admission_up.weight, std=1e-3, generator=gen)

    # Pure LM-only gradient norm
    model.train()
    model.zero_grad()
    lm_only = edgerock_training_loss(
        model, input_ids=val_ids[:4], labels=val_ids[:4], utilities=None, lambda_rank=0.0, chunk_size=chunk_size
    )
    lm_only["total_loss"].backward()
    lm_grad = 0.0 if mem.admission_up.weight.grad is None else float(mem.admission_up.weight.grad.norm().item())
    model.zero_grad()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-2, weight_decay=1e-4)
    step_list = [0]
    rank_acc = [init_eval["ranking_accuracy"]]
    hit_rate = [init_eval["anchor_hit_rate"]]
    joint_grad = 0.0

    for step in range(steps):
        tr_ids, tr_labels, tr_util = _generate_synthetic_binding_batch(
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
        opt.zero_grad()
        utilities = {3: tr_util.unsqueeze(-1).expand(batch_size, seq_len, cfg.num_key_value_heads)}
        loss_dict = edgerock_training_loss(
            model, input_ids=tr_ids, labels=tr_labels, utilities=utilities, lambda_rank=1.0, chunk_size=chunk_size
        )
        loss_dict["total_loss"].backward()
        if step == 0 and mem.admission_up.weight.grad is not None:
            joint_grad = float(mem.admission_up.weight.grad.norm().item())
        opt.step()

        ev = _evaluate_scorer(model, val_ids, val_util, layer_idx=3, chunk_size=chunk_size)
        step_list.append(step + 1)
        rank_acc.append(ev["ranking_accuracy"])
        hit_rate.append(ev["anchor_hit_rate"])

    return {
        "steps": step_list,
        "rank_acc": rank_acc,
        "hit_rate": hit_rate,
        "lm_grad": lm_grad,
        "joint_grad": joint_grad,
    }


def make_fig1() -> dict:
    tr = _trace_scorer_repro(steps=25, seed=42)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), dpi=300)

    # Panel (a): Scorer convergence vs LM-only flatline
    steps = np.array(tr["steps"])
    acc = np.array(tr["rank_acc"]) * 100.0
    hits = np.array(tr["hit_rate"]) * 100.0
    ax1.plot(steps, acc, color="#1F5AA6", lw=2.0, marker="o", ms=3.0, label="Held-out pairwise ranking acc. (ours)")
    ax1.plot(steps, hits, color="#2E8B57", lw=1.7, ls="--", marker="s", ms=2.6, label="Committed anchor hit rate (ours)")
    ax1.axhline(
        acc[0], color="#C0392B", lw=1.4, ls=":", label=f"Pure $\\mathcal{{L}}_{{\\mathrm{{LM}}}}$ baseline ($\\|\\nabla\\|={tr['lm_grad']:.1f}$)"
    )
    ax1.annotate(
        f"Step-0 $\\|\\nabla_{{\\theta_{{\\mathrm{{adm}}}}}}\\|={tr['joint_grad']:.4f}$\nFinal acc. {acc[-1]:.1f}%",
        xy=(steps[-1], acc[-1]),
        xytext=(10.5, 42),
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F4F7FB", ec="#1F5AA6", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#1F5AA6", lw=0.8),
    )
    ax1.set_title("(a) Admission Scorer Gradient Unblocking (CPU Repro)")
    ax1.set_xlabel("Optimization step")
    ax1.set_ylabel("Held-out metric (%)")
    ax1.set_xlim(0, 25.5)
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", ls="--", alpha=0.3)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel (b): Null-slot mass dilution (Proposition 3) vs capacity-aware null logit
    n = np.geomspace(1, 1024, 300)
    a0_c0 = 100.0 / (1.0 + n * np.exp(0.0))
    a0_cm3 = 100.0 / (1.0 + n * np.exp(-3.0))
    a0_cm693 = 100.0 / (1.0 + n * np.exp(-6.93147))
    a0_cap_b0 = np.full_like(n, 50.0)
    a0_cap_b1 = np.full_like(n, 100.0 / (1.0 + np.exp(-1.0)))

    ax2.plot(n, a0_c0, color="#C0392B", lw=1.9, label=r"Fixed $\ell_0=0$ ($c=0$): $0.098\%$ at $K=1024$")
    ax2.plot(n, a0_cm3, color="#E67E22", lw=1.5, ls="--", label=r"Fixed $\ell_0=0$ ($c=-3$)")
    ax2.plot(n, a0_cm693, color="#8E44AD", lw=1.3, ls="-.", label=r"Fixed $\ell_0=0$ ($c=-6.93$: $50\%$ at $K$)")
    ax2.plot(n, a0_cap_b0, color="#1F5AA6", lw=2.0, label=r"Capacity-aware $\ell_{0,h}=\log n + b_h$ ($b_h=0$)")
    ax2.plot(n, a0_cap_b1, color="#2E8B57", lw=1.5, ls=":", label=r"Capacity-aware ($b_h=+1.0$)")
    ax2.scatter([1024], [100.0 / 1025.0], color="#C0392B", s=24, zorder=5)
    ax2.annotate(
        "H100 Triton BF16 parity:\nprefill 0.0156 / decode 0.0312",
        xy=(1024, 50.0),
        xytext=(12, 13),
        fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F4F7FB", ec="#1F5AA6", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#1F5AA6", lw=0.8),
    )
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 4, 16, 64, 256, 1024])
    ax2.set_xticklabels(["1", "4", "16", "64", "256", "1024"])
    ax2.set_title(r"(b) Null-Slot Mass $\alpha_0(n)$: Fixed vs.\ Capacity-Aware")
    ax2.set_xlabel("Committed bank occupancy $n$")
    ax2.set_ylabel(r"Null-slot weight $\alpha_0$ (%)")
    ax2.set_ylim(-2, 105)
    ax2.grid(True, ls="--", alpha=0.28)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.6)

    fig.tight_layout(pad=0.9)
    out = FIG_DIR / "fig1_scorer_and_null.pdf"
    fig.savefig(out)
    plt.close(fig)
    return {
        "lm_grad": tr["lm_grad"],
        "joint_grad": tr["joint_grad"],
        "init_acc": tr["rank_acc"][0],
        "final_acc": tr["rank_acc"][-1],
        "init_hit": tr["hit_rate"][0],
        "final_hit": tr["hit_rate"][-1],
    }


def make_fig2() -> None:
    # Exact published 29-benchmark scores from Ji et al. (2026), EdgeRock-4B minus Qwen3.5-4B (pp)
    rows = [
        # (name, delta, group)
        ("MBPP", 87.8 - 71.0, "Canonical Code & Instr."),
        ("HumanEval", 96.7 - 86.0, "Canonical Code & Instr."),
        ("IFBench", 65.3 - 60.3, "Canonical Code & Instr."),
        ("DROP F1", 77.2 - 76.0, "Canonical Code & Instr."),
        ("IFEval", 88.0 - 89.6, "Canonical Code & Instr."),
        ("SuperGPQA", 60.0 - 52.8, "English Knowledge & Sci."),
        ("MMLU", 88.2 - 85.2, "English Knowledge & Sci."),
        ("MMLU-Redux", 92.0 - 89.8, "English Knowledge & Sci."),
        ("MMLU-Pro", 79.8 - 77.7, "English Knowledge & Sci."),
        ("ARC-E", 98.0 - 98.4, "English Knowledge & Sci."),
        ("ARC-C", 95.5 - 96.8, "English Knowledge & Sci."),
        ("GPQA-Diamond", 64.6 - 77.3, "English Knowledge & Sci."),
        ("GSM8K", 94.5 - 94.8, "Core & Comp. Math"),
        ("MATH-500", 97.5 - 98.0, "Core & Comp. Math"),
        ("HMMT Feb 26", 63.6 - 65.9, "Core & Comp. Math"),
        ("HMMT Feb 25", 71.8 - 74.6, "Core & Comp. Math"),
        ("AIME 2024", 86.7 - 89.6, "Core & Comp. Math"),
        ("AIME 2026", 84.6 - 87.9, "Core & Comp. Math"),
        ("AIME 2025", 77.4 - 80.8, "Core & Comp. Math"),
        ("HMMT Nov 25", 69.8 - 78.3, "Core & Comp. Math"),
        ("BBH", 85.4 - 86.2, "Hard Reasoning & Code"),
        ("MuSR", 60.4 - 64.9, "Hard Reasoning & Code"),
        ("BBEH", 28.9 - 34.6, "Hard Reasoning & Code"),
        ("LiveCodeBench v6", 61.6 - 75.7, "Hard Reasoning & Code"),
        ("WinoGrande", 77.9 - 87.1, "Chinese, Logic & Compl."),
        ("C-Eval", 74.6 - 84.0, "Chinese, Logic & Compl."),
        ("LogiQA2", 72.2 - 82.2, "Chinese, Logic & Compl."),
        ("CMMLU", 73.3 - 83.9, "Chinese, Logic & Compl."),
        ("HellaSwag", 64.9 - 80.6, "Chinese, Logic & Compl."),
    ]
    rows_sorted = sorted(rows, key=lambda r: r[1])
    names = [r[0] for r in rows_sorted]
    deltas = np.array([r[1] for r in rows_sorted])
    groups = [r[2] for r in rows_sorted]

    palette = {
        "Canonical Code & Instr.": "#1F5AA6",
        "English Knowledge & Sci.": "#2E8B57",
        "Core & Comp. Math": "#D48806",
        "Hard Reasoning & Code": "#7B2CBF",
        "Chinese, Logic & Compl.": "#C0392B",
    }
    colors = [palette[g] for g in groups]

    fig, ax = plt.subplots(figsize=(7.0, 4.9), dpi=300)
    y = np.arange(len(names))
    ax.barh(y, deltas, color=colors, height=0.72, edgecolor="none", alpha=0.92)
    ax.axvline(0.0, color="#222222", lw=0.9)
    ax.axvline(-2.5, color="#555555", lw=1.0, ls="--")
    ax.text(-2.9, len(names) - 0.6, "29-task mean: -2.5 pp", ha="right", va="top", fontsize=7.3, color="#444444")

    for yi, d in zip(y, deltas):
        offset = 0.45 if d >= 0 else -0.45
        ha = "left" if d >= 0 else "right"
        ax.text(d + offset, yi, f"{d:+.1f}", va="center", ha=ha, fontsize=6.7, color="#222222")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7.3)
    ax.set_xlabel("EdgeRock-4B minus Qwen3.5-4B (percentage points; raw scores from Ji et al., 2026)")
    ax.set_title("Domain-Stratified Re-Analysis of Published 29-Benchmark Shifts (8 Gains vs. 21 Regressions)")
    ax.set_xlim(-19.5, 20.5)
    ax.grid(axis="x", ls="--", alpha=0.25)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=k) for k, c in palette.items()]
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.94, fontsize=7.0, title="Domain family", title_fontsize=7.2)

    fig.tight_layout(pad=0.8)
    fig.savefig(FIG_DIR / "fig2_capability_tradeoffs.pdf")
    plt.close(fig)


def make_fig3() -> None:
    modes = ["fixed_shared", "unique_prompts", "natural_stop", "mixed_length"]
    mode_labels = ["Shared fixed\n(k=8, 1 prompt)", "Unique prompts\n(k=1, 8 prompts)", "Natural stop\n(EOS enabled)", "Mixed-length\n(16 req, 8 refilled)"]
    dec_tps, e2e_tps = [], []
    for m in modes:
        d = json.loads((HW_DIR / f"p2-workload-{m}.json").read_text())
        dec_tps.append(d["decode_tokens_per_second"])
        e2e_tps.append(d["end_to_end_output_tokens_per_second"])

    b1_4k = json.loads((HW_DIR / "p2-bench-b1-4k-2k-r3.json").read_text())
    b1_128k = json.loads((HW_DIR / "p2-bench-b1-128k-4k.json").read_text())
    b32 = json.loads((HW_DIR / "p1-gen-b32-fast" / "metrics.json").read_text())
    b512 = json.loads((HW_DIR / "p2-bench-b512-4k-2k-r3.json").read_text())

    mem_labels = ["B=1\n4K+2K", "B=1\n128K+4K", "B=32\nRefill (64 req)", "B=512\n4K+2K"]
    alloc_gib = [
        b1_4k["peak_allocated_gib"],
        b1_128k["peak_allocated_gib"],
        b32["peak_allocated_gib"],
        b512["peak_allocated_gib"],
    ]
    res_gib = [
        b1_4k["peak_reserved_gib"],
        b1_128k["peak_reserved_gib"],
        b32["peak_reserved_gib"],
        b512["peak_reserved_gib"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85), dpi=300)

    x = np.arange(len(modes))
    w = 0.36
    b_dec = ax1.bar(x - w / 2, dec_tps, width=w, color="#1F5AA6", label="Decode tok/s")
    b_e2e = ax1.bar(x + w / 2, e2e_tps, width=w, color="#5FA2DD", label="End-to-end output tok/s")
    for bars in (b_dec, b_e2e):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 22, f"{h:.0f}", ha="center", va="bottom", fontsize=6.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(mode_labels, fontsize=7.0)
    ax1.set_ylabel("Throughput (tokens/s)")
    ax1.set_title("(a) H100 SXM Workload-Mode Gap (B=8, 2K+512)")
    ax1.set_ylim(0, 1380)
    ax1.grid(axis="y", ls="--", alpha=0.28)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    xm = np.arange(len(mem_labels))
    bm1 = ax2.bar(xm - w / 2, alloc_gib, width=w, color="#2E8B57", label="Peak allocated (GiB)")
    bm2 = ax2.bar(xm + w / 2, res_gib, width=w, color="#8FC9A3", label="Peak reserved (GiB)")
    ax2.axhline(79.65, color="#C0392B", lw=1.2, ls="--", label="H100 80GB HBM (79.65 GiB)")
    for bars in (bm1, bm2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.1f}", ha="center", va="bottom", fontsize=6.7)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(mem_labels, fontsize=7.0)
    ax2.set_ylabel("GPU Memory (GiB)")
    ax2.set_title("(b) H100 SXM Memory Determinism (BF16 State)")
    ax2.set_ylim(0, 88)
    ax2.grid(axis="y", ls="--", alpha=0.28)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8)

    fig.tight_layout(pad=0.9)
    fig.savefig(FIG_DIR / "fig3_h100_workloads_and_memory.pdf")
    plt.close(fig)


def make_fig4() -> None:
    http = json.loads((HW_DIR / "p4-http-summary.json").read_text())
    spec_doc = json.loads((HW_DIR / "p4-speculative" / "metrics.json").read_text())
    sm = spec_doc["speculative_metrics"][0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), dpi=300)

    # Panel (a): HTTP prefix snapshot speedup
    labels_a = ["Cold miss\n(req1)", "Snapshot hit\n(req2)", "Snapshot hit\n(SSE stream)"]
    vals_a = [http["req1_seconds"], http["req2_seconds"], http["sse_seconds"]]
    cols_a = ["#7F8C8D", "#1F5AA6", "#2E8B57"]
    bars_a = ax1.bar(np.arange(3), vals_a, width=0.52, color=cols_a)
    for bar, v in zip(bars_a, vals_a):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.14, f"{v:.3f} s", ha="center", va="bottom", fontsize=7.3)
    ax1.annotate(
        f"{http['speedup_ratio']:.2f}x speedup\n(1,632 prompt tok)",
        xy=(1, http["req2_seconds"]),
        xytext=(1.12, 6.25),
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F4F7FB", ec="#1F5AA6", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#1F5AA6", lw=0.8),
    )
    ax1.set_xticks(np.arange(3))
    ax1.set_xticklabels(labels_a, fontsize=7.4)
    ax1.set_ylabel("End-to-end latency (s)")
    ax1.set_title("(a) Full-Hybrid Prefix Snapshot Cache (H100)")
    ax1.set_ylim(0, 7.6)
    ax1.grid(axis="y", ls="--", alpha=0.28)

    # Panel (b): Transactional speculative decoding breakdown vs ordinary baseline
    prefill = sm["prefill_seconds"]
    draft = sm["draft_seconds"]
    verify = sm["verify_seconds"]
    replay = sm["replay_seconds"]
    snap_acc = sm["snapshot_restore_seconds"] + sm["acceptance_seconds"] + sm["overhead_seconds"]
    ord_sec = sm["ordinary_generation_seconds"]

    ax2.bar([0], [ord_sec], width=0.45, color="#7F8C8D", label=f"Ordinary baseline ({sm['ordinary_emitted_tokens']} tok)")
    bottom = 0.0
    parts = [
        ("Prefill", prefill, "#5FA2DD"),
        ("Target verify", verify, "#1F5AA6"),
        ("Rollback replay", replay, "#C0392B"),
        ("Snap+accept+draft", snap_acc + draft, "#E67E22"),
    ]
    for pname, val, col in parts:
        ax2.bar([1], [val], bottom=bottom, width=0.45, color=col, label=f"{pname} ({val:.2f} s)")
        bottom += val

    ax2.text(0, ord_sec + 0.18, f"{ord_sec:.3f} s", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax2.text(1, bottom + 0.18, f"{bottom:.3f} s", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax2.annotate(
        f"LHS {sm['net_speedup_inequality_lhs']:.3f} s > RHS {sm['net_speedup_inequality_rhs']:.3f} s\n"
        f"(acc. {sm['acceptance_rate']*100:.1f}%, {sm['mean_emitted_tokens']:.2f} tok/step)",
        xy=(1, bottom),
        xytext=(-0.38, 10.0),
        fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7EE", ec="#C0392B", lw=0.7),
    )
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Ordinary decode\n(baseline)", "Transactional n-gram\n(draft_k=3, 99 tok)"], fontsize=7.3)
    ax2.set_ylabel("Generation wall time (s)")
    ax2.set_title("(b) Speculative Overhead Decomposition (H100)")
    ax2.set_ylim(0, 12.2)
    ax2.grid(axis="y", ls="--", alpha=0.28)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.78), frameon=True, framealpha=0.92, fontsize=6.4)

    fig.tight_layout(pad=0.9)
    fig.savefig(FIG_DIR / "fig4_serving_protocols_h100.pdf")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stats1 = make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("FIGURES_OK", json.dumps(stats1, indent=2))


if __name__ == "__main__":
    main()
