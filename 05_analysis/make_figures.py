"""Paper figures, drawn from paper_numbers.json (run paper_numbers.py first).

Run:  .venv/bin/python 05_analysis/make_figures.py   -> 05_analysis/fig/*.svg and *.pdf
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT = HERE / "fig"
OUT.mkdir(exist_ok=True)
N = json.load(open(HERE / "paper_numbers.json"))

# validated categorical slots 1-3 (dataviz reference palette, light mode)
COL = {"llama": "#257de0", "phi4": "#f47230", "gemma4": "#00b894"}
NAME = {"llama": "Llama-3.1-8B", "phi4": "phi-4 (14B)", "gemma4": "Gemma-4-12B"}
BASE = "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "svg.fonttype": "none",
    "legend.frameon": False, "axes.titleweight": "bold", "axes.titlesize": 8.5, "axes.titlecolor": INK,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def grid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ---------- Figure 1: what fine-tuning buys and what it costs ----------
def fig_teaser():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    conds = ["C0", "C1", "C2", "C3"]
    labels = ["Base", "RAG", "FT", "FT + RAG"]
    offs = {"llama": -0.12, "phi4": 0.0, "gemma4": 0.12}
    for ax, kind, title in [(axes[0], "answerable", "Answerable questions: score (0-100)"),
                            (axes[1], "no_answer", "Unanswerable questions: correct refusal (0-100)")]:
        grid(ax)
        for m in ["llama", "phi4", "gemma4"]:
            xs = [i + offs[m] for i in range(4)]
            ys = [N["main"][m][c][kind] for c in conds]
            ax.plot(xs, ys, color=COL[m], linewidth=1.4, zorder=2)
            ax.scatter(xs, ys, s=26, color=COL[m], edgecolor="white", linewidth=0.8, zorder=3, label=NAME[m])
            for i, c in [(2, "C2"), (3, "C3")]:                     # 3-seed range
                lo, hi = N["main"][m][c][kind + "_min"], N["main"][m][c][kind + "_max"]
                ax.plot([xs[i], xs[i]], [lo, hi], color=COL[m], linewidth=0.9, alpha=0.8, zorder=2)
        ax.set_xticks(range(4), labels)
        ax.set_xlim(-0.45, 3.45)
        ax.set_ylim(0, 100)
        ax.set_title(title, loc="left")
        ax.axvspan(1.5, 3.5, color="#f4f4f4", zorder=0)
    axes[0].set_ylabel("Score (mean of two judges)")
    lo = min(N["main"][m][c]["no_answer"] for m in N["main"] for c in ("C2", "C3"))
    hi = max(N["main"][m][c]["no_answer"] for m in N["main"] for c in ("C2", "C3"))
    axes[1].text(2.5, 24, f"{lo:.0f}-{hi:.0f}", ha="center", color=INK, fontsize=7.5, fontweight="bold")
    axes[0].text(2.5, 92, "fine-tuned (FT)", ha="center", color=INK2, fontsize=7)
    axes[1].text(2.5, 92, "fine-tuned (FT)", ha="center", color=INK2, fontsize=7)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), handletextpad=0.3, columnspacing=1.6)
    fig.text(0.01, -0.04, "Bars on fine-tuned points: range over 3 training seeds. 183 answerable, 126 unanswerable questions.",
             fontsize=6.5, color=INK2)
    save(fig, "fig1_teaser")


# ---------- Figure 3: the stale-fact dose curve ----------
def fig_dose():
    fig, ax = plt.subplots(figsize=(3.3, 2.55))
    grid(ax)
    S = N["stale_single"]
    for m in ["llama", "phi4", "gemma4"]:
        n = S[m]["n"]
        xs, ys = [1, 3], [100 * S[m]["e1"] / n, 100 * S[m]["e3_mean"] / n]
        if m != "gemma4":
            xs.append(10)
            ys.append(100 * S[m]["e10"] / n)
        lab = NAME[m] + (" (10 epochs diverged)" if m == "gemma4" else "")
        ax.plot(xs, ys, color=COL[m], linewidth=1.5, zorder=2)
        ax.scatter(xs, ys, s=26, color=COL[m], edgecolor="white", linewidth=0.8, zorder=3, label=lab)
        ax.plot([3, 3], [100 * S[m]["e3_min"] / n, 100 * S[m]["e3_max"] / n], color=COL[m], linewidth=0.9, zorder=2)
        if m != "gemma4":
            ax.text(11, ys[-1], f"{ys[-1]:.0f}%", va="center", fontsize=7, color=INK)
    base = max(100 * S[m]["base"] / S[m]["n"] for m in S)
    ax.axhline(base, color=BASE, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.text(19.5, base + 1.0, f"base models <= {base:.0f}%", ha="right", fontsize=6.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10], ["1", "3", "10"])
    ax.minorticks_off()
    ax.set_xlim(0.85, 21)
    ax.set_ylim(0, 45)
    ax.set_xlabel("Training epochs")
    ax.set_ylabel("Probes answered with the old value (%)")
    ax.legend(loc="upper left", fontsize=6.6, handletextpad=0.2, borderaxespad=0.2)
    ax.set_title(f"One changed document, {S['llama']['n']} probes", loc="left", fontsize=8)
    save(fig, "fig3_dose")


# ---------- Figure 4: old vs new document ----------
def fig_two_docs():
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    T = N["stale_two"]
    rows = []
    for m in ["llama", "phi4", "gemma4"]:
        rows += [(m, "memorised", T[m]["mem_base"], T[m]["mem_ft"]), (m, "not memorised", T[m]["not_base"], T[m]["not_ft"])]
    ys = [6.4, 5.6, 3.9, 3.1, 1.4, 0.6]
    for y, (m, lab, b, f) in zip(ys, rows):
        ax.plot([b, f], [y, y], color="#cfcfcf", linewidth=2.2, zorder=1, solid_capstyle="round")
        ax.scatter([b], [y], s=26, color=BASE, edgecolor="white", linewidth=0.8, zorder=3)
        ax.scatter([f], [y], s=30, color=COL[m], edgecolor="white", linewidth=0.8, zorder=3)
        ax.text(-2, y, lab, ha="right", va="center", fontsize=6.8, color=INK)
    for (m, y) in [("llama", 6.0), ("phi4", 3.5), ("gemma4", 1.0)]:
        ax.text(-30, y, NAME[m], ha="right", va="center", fontsize=7, color=INK, fontweight="bold")
        e = T[m]
        ax.text(101, y, f"{e['effect']:+.0f}\n[{e['lo']:.0f}, {e['hi']:.0f}]", ha="left", va="center", fontsize=6.6,
                color=INK if (e["lo"] > 0) else INK2)
    ax.text(101, 7.3, "extra rise,\nmemorised", ha="left", va="bottom", fontsize=6.3, color=INK2)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 7.2)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Answers with the OLD value (%)")
    ax.scatter([], [], s=26, color=BASE, label="base model")
    ax.scatter([], [], s=26, color="#555555", label="fine-tuned (model colour, 3 seeds)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=6.8, handletextpad=0.2)
    save(fig, "fig4_two_docs")


# ---------- Figure 2: study design ----------
def fig_design():
    fig, ax = plt.subplots(figsize=(6.8, 2.3))
    ax.set_xlim(0, 103)
    ax.set_ylim(0, 35)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#ffffff", ec="#9a9a9a", bold=False, fs=6.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0", fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.3)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8,
                                                                      shrinkA=0, shrinkB=0))

    d = N["data"]
    box(0.5, 10.5, 14, 14, f"University\nwebsite\n\n{d['docs']} pages\nand PDFs", bold=True, fs=6.0)
    box(18.5, 25, 18, 8.5, f"{d['train_cards']:,} synthetic\nQ-A training cards")
    box(40, 25, 16.5, 8.5, "LoRA fine-tuning\n1 / 3 / 10 epochs\n3 seeds")
    box(18.5, 2, 20, 8.5, f"Retriever (bge-small)\n{d['chunks']:,} chunks, top-5")
    arrow(14.9, 21.5, 18.6, 28.5)
    arrow(14.9, 13.5, 18.6, 6.5)
    arrow(36.9, 29.25, 39.6, 29.25)
    cells = {(0, 1): "C0\nbase", (1, 1): "C2\nfine-tuned", (0, 0): "C1\nbase + RAG", (1, 0): "C3\nfine-tuned\n+ RAG"}
    gx, gy, cw, ch = 60, 2, 10.5, 10
    for (i, j), t in cells.items():
        box(gx + i * (cw + 1.2), gy + j * (ch + 1.2), cw, ch, t, fc="#eef5fd" if i == 1 else "#ffffff", fs=6.2)
    arrow(56.9, 29.25, gx + cw + 1.2 + cw / 2, gy + 2 * ch + 1.2 + 0.5)
    arrow(38.9, 6.25, gx - 0.4, 6.25)
    tests = [(f"RQ1 accuracy\n{d['setA']['answerable'] + d['setB']['answerable']} answerable", 24),
             (f"RQ2 refusal\n{d['setA']['no_answer'] + d['setB']['no_answer']} unanswerable", 13),
             (f"RQ3 stale facts\n{d['probe_items']} changed facts", 2)]
    right = gx + 2 * cw + 1.2 + 0.4
    for t, y in tests:
        box(86.5, y, 16, 8.5, t, fc="#fafafa", fs=6.0)
        arrow(right, 12.6, 86.1, y + 4.25)
    save(fig, "fig2_design")


# ---------- Figure 5: refusal by type of unanswerable question (Llama) ----------
def fig_refusal_types():
    R = json.load(open(HERE / "refusal_by_type.json"))
    G = ["not on site (A)", "not published (B)", "opinion/comparison (B)", "inappropriate"]
    lab = [f"{a}\nn={R['llama']['C1'][g][1]}" for a, g in zip(["Not on site", "Not published", "Opinion /\ncomparison", "Inappropriate"], G)]
    bars = [("C1", "RAG", "#9a9a9a"), ("C2", "Fine-tuned (FT)", COL["llama"]), ("IDK", "FT + 6% IDK cards", "#93bff0")]
    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    grid(ax)
    w = 0.26
    for k, (key, name, col) in enumerate(bars):
        xs = [i + (k - 1) * (w + 0.02) for i in range(4)]
        ys = [R["llama"][key][g][0] for g in G]
        ax.bar(xs, ys, width=w, color=col, label=name, zorder=2)
    ax.set_xticks(range(4), lab, fontsize=6.6)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Correct refusal (0-100)")
    ax.set_title("Llama-3.1-8B: refusal by question type", loc="left", fontsize=8)
    ax.legend(loc="upper left", fontsize=6.5, ncol=3, bbox_to_anchor=(0, 1.0), handletextpad=0.3, columnspacing=0.8)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    save(fig, "fig5_refusal_types")


if __name__ == "__main__":
    fig_teaser()
    fig_dose()
    fig_two_docs()
    fig_design()
    fig_refusal_types()
    print("figures in", OUT)
