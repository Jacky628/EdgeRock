"""Rebuild the four paper figures from frozen CPU traces and archived receipts."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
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


def make_fig1() -> dict:
    traces = [json.loads((ROOT / "revision/E1" / f"pair-{seed}.json").read_text())
              for seed in range(42, 47)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.25), dpi=300)
    steps = np.arange(26)
    for arm, label, color in (("joint", "LM + ranking", "#1F5AA6"), ("lm", "LM only", "#B04434")):
        values = 100*np.array([[r["ranking_accuracy"] for r in t[arm]] for t in traces])
        mean, sd = values.mean(0), values.std(0, ddof=1)
        ax1.fill_between(steps, mean-sd, mean+sd, alpha=.16, color=color)
        ax1.plot(steps, mean, color=color, lw=1.7, label=label)
    ax1.set(xlim=(0, 25), ylim=(0, 106), xlabel="Completed updates",
            ylabel="Held-out pairwise accuracy (%)", title="(a) Five paired CPU runs")
    ax1.grid(axis="y", alpha=.3)
    ax1.legend(loc="lower right")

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
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 4, 16, 64, 256, 1024])
    ax2.set_xticklabels(["1", "4", "16", "64", "256", "1024"])
    ax2.set_title(r"(b) Null mass $\alpha_0(n)$: Fixed and adaptive")
    ax2.set_xlabel("Committed bank occupancy $n$")
    ax2.set_ylabel(r"Null-slot weight $\alpha_0$ (%)")
    ax2.set_ylim(-2, 105)
    ax2.grid(True, ls="--", alpha=0.28)
    fig.legend(*ax2.get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, fontsize=6.6, columnspacing=1.2)

    fig.tight_layout(pad=0.9, rect=(0, .15, 1, 1))
    out = FIG_DIR / "fig1_scorer_and_null.pdf"
    fig.savefig(out)
    plt.close(fig)
    return {"seeds": [t["seed"] for t in traces]}


def make_fig2() -> None:
    with (ROOT / "revision/benchmarks.csv").open() as fh:
        rows = [(r["task"], float(r["delta_pp"]), r["group"]) for r in csv.DictReader(fh)]
    assert len(rows) == 29 and len({r[0] for r in rows}) == 29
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
        f"{http['speedup_ratio']:.2f}x cold/warm\n(1,632 prompt tok)",
        xy=(1.22, http["req2_seconds"]),
        xytext=(1.30, 6.25),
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

    # Panel (b): Generation wall time including prefill
    prefill = sm["prefill_seconds"]
    draft = sm["draft_seconds"]
    verify = sm["verify_seconds"]
    replay = sm["replay_seconds"]
    snap_acc = sm["snapshot_restore_seconds"] + sm["acceptance_seconds"] + sm["overhead_seconds"]
    ord_sec = sm["ordinary_generation_seconds"]

    ax2.bar([0], [ord_sec], width=0.45, color="#7F8C8D", label="Ordinary")
    bottom = 0.0
    parts = [
        ("Prefill", prefill, "#5FA2DD"),
        ("Target verify", verify, "#1F5AA6"),
        ("Commit/replay", replay, "#C0392B"),
        ("Other incl. draft", snap_acc + draft, "#E67E22"),
    ]
    for pname, val, col in parts:
        ax2.bar([1], [val], bottom=bottom, width=0.45, color=col, label=f"{pname} ({val:.2f} s)")
        bottom += val

    ax2.text(0, ord_sec + 0.18, f"{ord_sec:.3f} s", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax2.text(1, bottom + 0.18, f"{bottom:.3f} s", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels([f"Ordinary\n{sm['ordinary_emitted_tokens']} tokens",
                         f"Speculative\n{sm['emitted_tokens']} tokens"], fontsize=7.5)
    ax2.set_ylabel("Generation wall time (s)")
    ax2.set_title("(b) Unequal output lengths (H100)")
    ax2.set_ylim(0, 15.5)
    ax2.grid(axis="y", ls="--", alpha=0.28)
    ax2.legend(loc="upper center", ncol=2, fontsize=6.1, columnspacing=0.7)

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
