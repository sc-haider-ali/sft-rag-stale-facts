"""Paper figures, drawn from paper_numbers.json (run paper_numbers.py first).

Every figure is drawn at its printed size (ACL column 3.03 in, text width 6.30 in), so the font
sizes below are the printed ones. Models differ by colour AND marker shape, bars by colour AND
hatching, so the figures also read in greyscale.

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

MODELS = ["llama", "phi4", "gemma4"]
COL = {"llama": "#257de0", "phi4": "#e8590c", "gemma4": "#00946f"}
MARK = {"llama": "o", "phi4": "s", "gemma4": "^"}
NAME = {"llama": "Llama-3.1-8B", "phi4": "phi-4 (14B)", "gemma4": "Gemma-4-12B"}
INK, INK2, GRID, BASE = "#191919", "#4d4d4d", "#e3e3e3", "#8c8c8c"
COLW, TEXTW = 3.03, 6.30                                   # inches

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 7.5,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "legend.frameon": False,
    "legend.fontsize": 7.5, "axes.titleweight": "bold", "axes.titlesize": 8.5, "axes.titlecolor": INK,
    "pdf.fonttype": 42, "svg.fonttype": "none", "hatch.linewidth": 0.7, "axes.unicode_minus": True,
})


def save(fig, name):
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def grid(ax, axis="y"):
    getattr(ax, f"{axis}axis").grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def model_line(ax, m, xs, ys, **kw):
    ax.plot(xs, ys, color=COL[m], marker=MARK[m], markersize=5.5, markeredgecolor="white", markeredgewidth=0.7,
            linewidth=1.5, label=NAME[m], zorder=3, **kw)


def spread(ys, gap):
    """Move labels apart so that no two are closer than gap."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    shift = (sum(out) - sum(ys)) / len(ys)
    return [y - shift for y in out]


# ---------- Figure 1: accuracy can rise while refusal is lost ----------
def fig_teaser():
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 2.0), sharey=True)
    fig.subplots_adjust(wspace=0.24)
    E = N["evidence_cards"]
    for ax, kind, title in [(axes[0], "answerable", "Correct answers"), (axes[1], "no_answer", "Correct refusals")]:
        grid(ax)
        ends = []
        for m in MODELS:
            ys = [N["main"][m]["C1"][kind], N["main"][m]["C3"][kind], E[m]["mean"]["C3"][kind]]
            model_line(ax, m, range(3), ys)
            ends.append(ys[-1])
        for m, y, t in zip(MODELS, ends, spread(ends, 8.5)):
            ax.text(2.16, t, f"{y:.1f}", va="center", fontsize=7.5, color=INK)
        ax.set_xticks(range(3), ["RAG", "+FT\nshort", "+FT\nevid."])
        ax.set_xlim(-0.25, 2.85)
        ax.set_ylim(0, 100)
        ax.set_title(title, loc="left", pad=4)
    axes[0].set_ylabel("Score (0 to 100)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.11), handletextpad=0.3, columnspacing=0.9,
               handlelength=1.4, fontsize=7.5)
    save(fig, "fig1_teaser")


# ---------- Figure 2: study design ----------
def fig_design():
    fig, ax = plt.subplots(figsize=(TEXTW, 2.15))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")
    d = N["data"]

    def box(x, y, w, h, text, fc="#ffffff", bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=fc, ec=BASE, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=8))

    box(0.5, 9.5, 13, 15, f"University\nwebsite\n{d['docs']} pages\nand PDFs", bold=True)
    box(18.5, 21, 18, 12, f"{d['train_cards']:,} training cards\nshort answer, or\nanswer + evidence")
    box(41, 21, 16, 12, "LoRA fine-tuning\n1, 3, 10 epochs\n3 seeds")
    box(18.5, 1, 18, 12, f"Retriever\n{d['chunks']:,} chunks\ntop 5 passages")
    arrow(13.9, 20.5, 18.1, 27)
    arrow(13.9, 13.5, 18.1, 7)
    arrow(36.9, 27, 40.6, 27)
    gx, cw, ch, gap = 61, 9.6, 12, 1.0
    cells = {(0, 1): "C0\nbase", (1, 1): "C2\nFT", (0, 0): "C1\nRAG", (1, 0): "C3\nFT + RAG"}
    ys = {1: 18.5, 0: 4.2}
    for (i, j), t in cells.items():
        box(gx + i * (cw + gap), ys[j], cw, ch, t, fc="#e3effc" if i == 1 else "#ffffff", bold=True)
    ax.plot([57.4, 59.2, 59.2], [27, 27, 32.3], color=INK2, lw=0.9)
    ax.plot([59.2, gx + cw + gap + cw / 2], [32.3, 32.3], color=INK2, lw=0.9)
    arrow(gx + cw + gap + cw / 2, 32.3, gx + cw + gap + cw / 2, 30.8)
    arrow(36.9, 7, gx - 0.4, 7)
    right = gx + 2 * cw + gap + 0.4
    ans = d["setA"]["answerable"] + d["setB"]["answerable"]
    una = d["setA"]["no_answer"] + d["setB"]["no_answer"]
    for t, y in [(f"RQ1 accuracy\n{ans} answerable", 23.5), (f"RQ2 refusal\n{una} unanswerable", 12.5),
                 (f"RQ3 stale facts\n{d['probe_items']} changed facts", 1.5)]:
        box(84.4, y, 15.2, 9, "", fc="#f5f5f5")
        head, sub = t.split("\n")
        ax.text(92.0, y + 6.1, head, ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK)
        ax.text(92.0, y + 2.9, sub, ha="center", va="center", fontsize=6.8, color=INK)
        arrow(right, 17.3, 84.1, y + 4.5)
    save(fig, "fig2_design")


def grouped_bars(ax, groups, bars, values, w=0.26, labels=True):
    """bars: (key, name, colour, hatch); values[key] is a list with one number per group."""
    for k, (key, name, col, hatch) in enumerate(bars):
        xs = [i + (k - (len(bars) - 1) / 2) * (w + 0.02) for i in range(len(groups))]
        ax.bar(xs, values[key], width=w, color=col, hatch=hatch, edgecolor="white" if hatch else col, linewidth=0,
               label=name, zorder=2)
        if labels:
            for x, v in zip(xs, values[key]):
                ax.text(x, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(groups)), groups)
    ax.tick_params(axis="x", length=0)


BARS3 = [("C1", "RAG", "#8c8c8c", None), ("C3", "FT + RAG, short", "#257de0", None),
         ("C3_evidence", "FT + RAG, evidence", "#8fc1f7", "////")]


# ---------- Figure 3: where the accuracy gain comes from ----------
def fig_retrieval():
    B = N["by_retrieval"]
    fig, axes = plt.subplots(2, 1, figsize=(COLW, 2.9), sharex=True)
    fig.subplots_adjust(hspace=0.36)
    for ax, key, title in [(axes[0], "found", f"Fact retrieved ({B['n_found']} questions)"),
                           (axes[1], "missing", f"Fact not retrieved ({B['n_missing']} questions)")]:
        grid(ax)
        grouped_bars(ax, ["Llama-3.1-8B", "phi-4", "Gemma-4-12B"], BARS3,
                     {c: [B["mean"][m][key][c] for m in MODELS] for c in ("C1", "C3", "C3_evidence")})
        ax.set_ylim(0, 66)
        ax.set_yticks([0, 20, 40, 60])
        ax.set_title(title, loc="left", pad=3)
        ax.set_ylabel("Score")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), handletextpad=0.4, columnspacing=0.8,
               handlelength=1.2, fontsize=7.2)
    save(fig, "fig3_retrieval")


# ---------- Figure 4: refusal by type of unanswerable question (Llama) ----------
def fig_refusal_types():
    R = N["refusal_by_type"]["llama"]
    G = ["not on site (A)", "not published (B)", "opinion/comparison (B)", "inappropriate"]
    lab = [f"{a}\n(n={R['C1'][g][1]})" for a, g in zip(["Not on\nwebsite", "Not\npublished", "Opinion,\ncompare", "Improper\nrequest"], G)]
    fig, ax = plt.subplots(figsize=(COLW, 2.15))
    grid(ax)
    grouped_bars(ax, lab, [("C1", "RAG", "#8c8c8c", None), ("C2", "FT", "#257de0", None),
                           ("IDK", "FT with refusal cards", "#8fc1f7", "////")],
                 {k: [R[k][g][0] for g in G] for k in ("C1", "C2", "IDK")})
    ax.tick_params(axis="x", labelsize=7.2)
    ax.set_ylim(0, 106)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Correct refusal (0 to 100)")
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.46, 1.0), handletextpad=0.4, columnspacing=1.0, handlelength=1.2)
    save(fig, "fig4_refusal_types")


# ---------- Figure 5: longer training, more stale answers ----------
def fig_dose():
    fig, ax = plt.subplots(figsize=(COLW, 2.1))
    grid(ax)
    S, E = N["stale_single"], N["evidence_cards"]
    for m in MODELS:
        n = S[m]["n"]
        ep = [1, 3] + ([10] if m != "gemma4" else [])
        ys = [100 * S[m][k] / n for k in ["e1", "e3_mean", "e10"][:len(ep)]]
        model_line(ax, m, ep, ys)
        if m != "gemma4":
            ax.text(10.9, ys[-1], f"{ys[-1]:.0f}%", va="center", fontsize=7.5, color=INK)
    ax.annotate(f"{100 * S['llama']['e3_mean'] / S['llama']['n']:.0f}%", (3, 100 * S["llama"]["e3_mean"] / S["llama"]["n"]),
                xytext=(0, 6), textcoords="offset points", ha="right", fontsize=7.5, color=INK)
    e = E["llama"]["stale_single_keeps_old"]
    y = 100 * sum(e) / len(e) / S["llama"]["n"]
    ax.plot([3.45], [y], marker="o", markersize=5.5, markerfacecolor="white", markeredgecolor=COL["llama"], markeredgewidth=1.3,
            linestyle="none", zorder=4, label="Llama, evidence cards")
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10], ["1", "3", "10"])
    ax.minorticks_off()
    ax.set_xlim(0.88, 14)
    ax.set_ylim(0, 46)
    ax.set_xlabel("Training epochs")
    ax.set_ylabel("Old value repeated (%)")
    ax.legend(loc="upper left", handletextpad=0.5, borderaxespad=0.1, handlelength=1.5, labelspacing=0.35)
    save(fig, "fig5_dose")


# ---------- Figure 6: old and new document side by side ----------
def fig_two_docs():
    T = N["stale_two"]
    fig, ax = plt.subplots(figsize=(COLW, 2.15))
    grid(ax, "x")
    y = 7.4
    ticks, labels = [], []
    for m in MODELS:
        for lab, b, f in [("memorised", "mem_base", "mem_ft"), ("not memorised", "not_base", "not_ft")]:
            lo, hi = T[m][b], T[m][f]
            ax.annotate("", xy=(hi - 1.5, y), xytext=(lo + 1.5, y), arrowprops=dict(arrowstyle="-|>", color="#a6a6a6", lw=1.2, mutation_scale=7))
            ax.plot([lo], [y], marker=MARK[m], markersize=5.5, markerfacecolor="white", markeredgecolor=COL[m], markeredgewidth=1.2, linestyle="none", zorder=3)
            ax.plot([hi], [y], marker=MARK[m], markersize=6, color=COL[m], markeredgecolor="white", markeredgewidth=0.6, linestyle="none", zorder=3)
            ticks.append(y)
            labels.append(lab)
            y -= 1.0
        ax.text(1, y + 2.62, NAME[m], fontsize=7.5, fontweight="bold", color=INK, va="center")
        e = T[m]
        star = "*" if e["lo"] > 0 else ""
        ax.text(99, y + 1.5, f"{e['effect']:+.0f}{star}".replace("-", "−"), ha="right", va="center", fontsize=8.5, fontweight="bold", color=INK)
        y -= 0.75
    ax.set_yticks(ticks, labels, fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 100)
    ax.set_ylim(y + 1.1, 8.6)
    ax.set_xlabel("Old value chosen (%)")
    ax.plot([], [], marker="o", markerfacecolor="white", markeredgecolor=INK2, markersize=5.5, linestyle="none", label="base model")
    ax.plot([], [], marker="o", color=INK2, markersize=5.5, linestyle="none", label="fine-tuned")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, handletextpad=0.2)
    save(fig, "fig6_two_docs")


if __name__ == "__main__":
    for f in (fig_teaser, fig_design, fig_retrieval, fig_refusal_types, fig_dose, fig_two_docs):
        f()
    print("figures in", OUT)
