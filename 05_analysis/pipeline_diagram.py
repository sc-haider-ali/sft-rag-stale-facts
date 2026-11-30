#!/usr/bin/env python3
"""
pipeline_diagram.py
Generates the dataset-construction pipeline figure for Section III of the
FIT 2026 paper. Exports a vector PDF (for \\includegraphics in LaTeX) and a
300-DPI PNG (for quick preview / slides).

Reflects the ACTUAL pipeline implemented in pieas_dataset_builder_llama.py +
config.py (robots.txt-respecting crawl, OCR fallback, hand-verified community
notes, Gemini synthesis with persona-varied prompting, lexical+numeric
grounding filter, character-shingle Jaccard dedup) alongside the separate,
human-authored ground-truth test-set track from Phase 2 of the research
blueprint. The two tracks are drawn in visually distinct colors so a reviewer
can see the "no LLM touched the test set" firewall at a glance.

No caption/title is baked into the image — that belongs in LaTeX's
\\caption{} so it isn't duplicated. Font is Liberation Sans (Arial-metric
compatible) for a clean, IEEE-appropriate sans-serif look in figures set in a
Times-based (IEEEtran) document body.

Usage:
    python3 pipeline_diagram.py
Outputs:
    figures/pipeline_diagram.pdf   <- import this one in LaTeX
    figures/pipeline_diagram.png   <- for previewing / slides
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "Liberation Sans"
plt.rcParams["pdf.fonttype"] = 42  # embed as real, selectable text (not curves)

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
C_AUTO_FILL,  C_AUTO_EDGE  = "#DCE8F5", "#2E5F8A"   # automated, rule-based (blue)
C_LLM_FILL,   C_LLM_EDGE   = "#EAE1F5", "#6A3FA0"   # LLM-generated (violet)
C_HUMAN_FILL, C_HUMAN_EDGE = "#FBE9D7", "#B5651D"   # human-authored, no LLM (amber)
C_OUT_FILL,   C_OUT_EDGE   = "#E1F0E6", "#2E7D4F"   # final artifacts (green)
C_ARROW = "#4A4A4A"
C_TEXT  = "#1A1A1A"
C_MUTED = "#6B6B6B"

FS_BOX, FS_SUB, FS_ART, FS_LEGEND, FS_SECTION = 8.4, 6.5, 5.9, 7.4, 7.6


def box(ax, x, y, w, h, title, sub=None, artifact=None, fill="#DCE8F5", edge="#2E5F8A", lw=1.3, bold=True):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={0.12*h:.3f}",
        linewidth=lw, edgecolor=edge, facecolor=fill, zorder=3,
    ))
    cy = y + h / 2 + (0.16 * h if sub else 0)
    ax.text(x + w / 2, cy, title, ha="center", va="center", fontsize=FS_BOX,
             fontweight="bold" if bold else "normal", color=C_TEXT, zorder=4, linespacing=1.25)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.26 * h, sub, ha="center", va="center",
                 fontsize=FS_SUB, color=C_MUTED, zorder=4, linespacing=1.35)
    if artifact:
        ax.text(x + w / 2, y - 0.8, artifact, ha="center", va="top",
                 fontsize=FS_ART, color=C_MUTED, style="italic", zorder=4)
    return (x, y, w, h)


def hjoin(ax, b1, b2, color=C_ARROW, lw=1.4):
    x1, y1 = b1[0] + b1[2], b1[1] + b1[3] / 2
    x2, y2 = b2[0], b2[1] + b2[3] / 2
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                  linewidth=lw, color=color, zorder=2))


def vjoin(ax, b1, b2, color=C_ARROW, lw=1.4):
    x1, y1 = b1[0] + b1[2] / 2, b1[1]
    x2, y2 = b2[0] + b2[2] / 2, b2[1] + b2[3]
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                  linewidth=lw, color=color, zorder=2))


def elbow_down_across(ax, b1, b2, entry_x_offset=0.0, y_level=None, color=C_ARROW, lw=1.3):
    """Drop from the bottom-center of b1, run horizontal at y_level, then drop with
    an arrowhead into the top of b2 (offset from b2's center by entry_x_offset).
    Used only inside the empty gap band between rows, so it never crosses a box."""
    x1, y1 = b1[0] + b1[2] / 2, b1[1]
    x2 = b2[0] + b2[2] / 2 + entry_x_offset
    y2 = b2[1] + b2[3]
    if y_level is None:
        y_level = (y1 + y2) / 2
    ax.plot([x1, x1], [y1, y_level], color=color, linewidth=lw, zorder=2, solid_capstyle="round")
    ax.plot([x1, x2], [y_level, y_level], color=color, linewidth=lw, zorder=2, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch((x2, y_level), (x2, y2), arrowstyle="-|>", mutation_scale=10,
                                  linewidth=lw, color=color, zorder=2))


# ---------------------------------------------------------------------------
# Canvas — IEEEtran two-column text width
# ---------------------------------------------------------------------------
fig_w, fig_h = 7.16, 4.5
fig, ax = plt.subplots(figsize=(fig_w, fig_h))
ax.set_xlim(0, 100)
ax.set_ylim(0, 65)
ax.axis("off")

# =============================================================================
# ROW 1 (y 50-59.6) — independent, parallel input sources.
# Crawl+Extract are sequential; Community Notes is a SEPARATE, parallel,
# hand-curated input (no arrow from Extract — it is not derived from the crawl).
# =============================================================================
y1, h1 = 50, 9.6
b_seed  = box(ax, 1,  y1, 12, h1, "Seed URLs", "3 official\nsub-domains",
              fill=C_AUTO_FILL, edge=C_AUTO_EDGE)
b_crawl = box(ax, 16, y1, 16, h1, "Crawl", "robots.txt-checked\nBFS, depth \u2264 10",
              "manifest.jsonl", fill=C_AUTO_FILL, edge=C_AUTO_EDGE)
b_extr  = box(ax, 35, y1, 18, h1, "Extract", "HTML clean + PDF\ntext / OCR fallback",
              fill=C_AUTO_FILL, edge=C_AUTO_EDGE)
b_comm  = box(ax, 62, y1, 20, h1, "Community Notes", "hand-typed, human-\nverified (optional)",
              fill=C_HUMAN_FILL, edge=C_HUMAN_EDGE)

hjoin(ax, b_seed, b_crawl)
hjoin(ax, b_crawl, b_extr)

# =============================================================================
# ROW 2 (y 20-29.6) — chunking, synthesis, filtering, split.
# The gap band (29.6 - 50) is kept entirely free of boxes so the two
# converging connectors below never cross a box.
# =============================================================================
y2, h2 = 20, 9.6
b_chunk  = box(ax, 1,  y2, 14, h2, "Chunk", "1,800 chars,\n200-char overlap",
               fill=C_AUTO_FILL, edge=C_AUTO_EDGE)
b_gemini = box(ax, 19, y2, 18, h2, "Gemini\nSynthesis", "persona-varied Q/A,\nschema-constrained",
               "llama_raw.jsonl", fill=C_LLM_FILL, edge=C_LLM_EDGE)
b_ground = box(ax, 41, y2, 17, h2, "Grounding\nFilter", "lexical overlap +\nnumeric-literal check",
               "rejected_pairs.jsonl", fill=C_AUTO_FILL, edge=C_AUTO_EDGE)
b_dedup  = box(ax, 62, y2, 17, h2, "Shingle\nDedup", "char 5-gram Jaccard,\n\u2265 0.85 near-dup filter",
               fill=C_AUTO_FILL, edge=C_AUTO_EDGE)
b_split  = box(ax, 83, y2, 16, h2, "Balanced\nSplit", "90 / 10\nshuffle",
               fill=C_AUTO_FILL, edge=C_AUTO_EDGE)

hjoin(ax, b_chunk, b_gemini)
hjoin(ax, b_gemini, b_ground)
hjoin(ax, b_ground, b_dedup)
hjoin(ax, b_dedup, b_split)

# Two independent sources converge into Chunk, routed entirely through the
# empty gap band (different y-levels so the two paths don't overlap each other).
elbow_down_across(ax, b_extr, b_chunk, entry_x_offset=-2.5, y_level=44, color=C_AUTO_EDGE)
elbow_down_across(ax, b_comm, b_chunk, entry_x_offset=2.5,  y_level=32, color=C_HUMAN_EDGE)

# Outputs of the synthetic track, stacked on the far right
b_train = box(ax, 83, 8.4, 16, 6.6, "Train.json", "\u2248 90% of\nunique pairs",
              fill=C_OUT_FILL, edge=C_OUT_EDGE)
b_val   = box(ax, 83, 0.4, 16, 6.6, "Val.json", "\u2248 10% of\nunique pairs",
              fill=C_OUT_FILL, edge=C_OUT_EDGE)
vjoin(ax, b_split, b_train)
vjoin(ax, b_train, b_val)

# =============================================================================
# ROW 3 — human-authored ground-truth test set (separate, dashed container)
# =============================================================================
container = FancyBboxPatch((1, 1), 66, 12.8, boxstyle="round,pad=0,rounding_size=0.8",
                            linewidth=1.1, edgecolor="#B5651D", facecolor="none",
                            linestyle=(0, (5, 3)), zorder=1)
ax.add_patch(container)
ax.text(3, 12.1, "GROUND-TRUTH TEST SET  \u2014  human-authored, zero LLM involvement",
        ha="left", va="center", fontsize=FS_SECTION - 0.5, color="#B5651D", fontweight="bold")

b_src2   = box(ax, 3,  2.6, 16, 7.2, "Source\nDocuments", "same official pages\n+ PDFs as above",
               fill=C_AUTO_FILL, edge=C_AUTO_EDGE)
b_humans = box(ax, 22, 2.6, 24, 7.2, "2 Researchers Write\nQuestions by Hand", "150 Qs \u00d7 5 categories (30 ea.)\n25 hard numerical anchors",
               fill=C_HUMAN_FILL, edge=C_HUMAN_EDGE)
b_locked = box(ax, 49, 2.6, 16, 7.2, "LOCKED\nTest Set", "never modified once\ntraining begins",
               "pieas_llama_test.json", fill=C_HUMAN_FILL, edge="#8C4A12", lw=2.0)

hjoin(ax, b_src2, b_humans)
hjoin(ax, b_humans, b_locked)

ax.text(70, 7.5, "used for C0\u2013C3\nevaluation\n(all four\nconditions)",
        ha="left", va="center", fontsize=FS_ART, color=C_MUTED, style="italic", linespacing=1.35)

# =============================================================================
# Legend
# =============================================================================
legend_items = [
    (C_AUTO_FILL,  C_AUTO_EDGE,  "Automated / rule-based"),
    (C_LLM_FILL,   C_LLM_EDGE,   "LLM-generated (Gemini)"),
    (C_HUMAN_FILL, C_HUMAN_EDGE, "Human-authored, no LLM"),
    (C_OUT_FILL,   C_OUT_EDGE,   "Final artifact"),
]
lx, ly = 1, 62.3
for i, (fill, edge, label) in enumerate(legend_items):
    lxi = lx + i * 24.5
    ax.add_patch(mpatches.Rectangle((lxi, ly), 2.1, 2.1, facecolor=fill, edgecolor=edge, linewidth=1.1, zorder=4))
    ax.text(lxi + 3.0, ly + 1.05, label, ha="left", va="center", fontsize=FS_LEGEND, color=C_TEXT, zorder=4)

plt.tight_layout(pad=0.25)
pdf_path = OUT_DIR / "pipeline_diagram.pdf"
png_path = OUT_DIR / "pipeline_diagram.png"
fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
print(f"Wrote {pdf_path}")
print(f"Wrote {png_path}")
