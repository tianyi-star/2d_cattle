# Copyright 2026 Tianyi Ma, Zhengzhou University
# SPDX-License-Identifier: Apache-2.0
"""Build every manuscript figure from the files in results/.

Only results/metrics.json and results/accuracy_curves.json are read. Figure 1
is a schematic and carries no measured value. Figure 2 is a labelled
placeholder because no sample images are stored in this repository.

Usage (from the repository root):
    python3 paper/mdpi-animals/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"

MODEL_ORDER = ["yolo_arcface", "pruned_vit_arcface", "wang_metric"]
MODEL_LABEL = {
    "yolo_arcface": "YOLO-ReID",
    "pruned_vit_arcface": "Pruned ViT",
    "wang_metric": "Wang-ResNet50",
}
TICK_LABEL = {
    "yolo_arcface": "YOLO-ReID",
    "pruned_vit_arcface": "Pruned\nViT",
    "wang_metric": "Wang-\nResNet50",
}
METRICS = [("accuracy", "Accuracy"), ("recall_at_1", "Recall@1"),
           ("recall_at_5", "Recall@5"), ("mAP", "mAP")]
# Okabe-Ito palette (colour-blind safe).
MODEL_COLOR = {"yolo_arcface": "#E69F00", "pruned_vit_arcface": "#56B4E9",
               "wang_metric": "#009E73"}
METRIC_COLOR = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})


def load_cells() -> dict[tuple[str, str], dict]:
    data = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    return {(c["model"], c["crop"]): c for c in data["cells"]}


def load_curves() -> dict[tuple[str, str], dict]:
    data = json.loads((RESULTS / "accuracy_curves.json").read_text(encoding="utf-8"))
    return {(c["model"], c["crop"]): c for c in data["curves"]}


def save(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight")
    plt.close(fig)


def _box(ax, x, y, w, h, text, face, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=face, ec="#333333", lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", linespacing=1.25)


def _arrow(ax, x0, y0, x1, y1, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=10,
                                 lw=1.0, color="#333333", linestyle=ls))


def fig_workflow() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    ax.set_xlim(-0.01, 1.03)
    ax.set_ylim(0, 1)
    ax.axis("off")

    grey, blue, green, orange, yellow = "#F2F2F2", "#DCEBF7", "#E3F2E1", "#FBE9D5", "#FFF6CC"
    _box(ax, 0.00, 0.40, 0.12, 0.22, "UAV RGB\nimage\n(Zenodo)", grey)
    _box(ax, 0.155, 0.40, 0.11, 0.22, "YOLO\ncattle\ndetector", blue)
    _box(ax, 0.305, 0.62, 0.15, 0.18, "SAM mask\n(box prompt)\n\u2192 sam crop", green)
    _box(ax, 0.305, 0.22, 0.15, 0.18, "Box crop\n(no SAM)\n\u2192 bbox crop", orange)
    _box(ax, 0.495, 0.40, 0.11, 0.22, "Resize\n224\u00d7224,\nnormalise", grey)

    _box(ax, 0.645, 0.70, 0.15, 0.13, "YOLO-ReID\n(csp_small)", blue, fs=8)
    _box(ax, 0.645, 0.445, 0.15, 0.13, "Pruned ViT\n(ViT-Tiny/16)", blue, fs=8)
    _box(ax, 0.645, 0.19, 0.15, 0.13, "Wang-ResNet50", blue, fs=8)

    _box(ax, 0.84, 0.42, 0.17, 0.18, "512-d\n\u2113\u2082-normalised\nembedding", grey)
    _box(ax, 0.84, 0.76, 0.17, 0.14, "Training:\nArcFace head\n(s = 64, m = 0.5)", yellow, fs=7.8)
    _box(ax, 0.84, 0.12, 0.17, 0.14, "Test: cosine\nretrieval\n(gallery vs query)", yellow,
         fs=7.8)

    _arrow(ax, 0.12, 0.51, 0.155, 0.51)
    _arrow(ax, 0.265, 0.54, 0.305, 0.68)
    _arrow(ax, 0.265, 0.48, 0.305, 0.34)
    _arrow(ax, 0.455, 0.71, 0.495, 0.57)
    _arrow(ax, 0.455, 0.31, 0.495, 0.45)
    for yc in (0.765, 0.51, 0.255):
        _arrow(ax, 0.605, 0.51, 0.645, yc)
        _arrow(ax, 0.795, yc, 0.84, 0.51)
    _arrow(ax, 0.925, 0.60, 0.925, 0.76)
    _arrow(ax, 0.925, 0.42, 0.925, 0.26)

    ax.text(0.38, 0.88, "Crop arm (ablation factor)", ha="center", fontsize=8, style="italic")
    ax.text(0.72, 0.88, "Embedding network\n(backbone factor)", ha="center", fontsize=8,
            style="italic")
    ax.text(0.00, 0.02, "Identity-disjoint split: 64 / 16 / 16 animals (train / val / test)",
            fontsize=7.5, va="bottom", color="#333333")
    save(fig, "fig1_workflow")


def fig_dataset_placeholder() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panels = ["(a) UAV frame", "(b) YOLO box", "(c) sam crop", "(d) bbox crop"]
    for i, title in enumerate(panels):
        x = 0.01 + i * 0.25
        ax.add_patch(FancyBboxPatch((x, 0.12), 0.23, 0.74, boxstyle="square,pad=0",
                                    fc="#FAFAFA", ec="#888888", lw=1.0, ls="--"))
        ax.text(x + 0.115, 0.49, "PLACEHOLDER\nimage file not\nin repository", ha="center",
                va="center", fontsize=8, color="#999999")
        ax.text(x + 0.115, 0.92, title, ha="center", fontsize=8.5)
    ax.text(0.5, 0.02, "Replace with frames from doi:10.5281/zenodo.13364663 (CC BY 4.0) "
            "before submission.", ha="center", fontsize=7.5, color="#B22222")
    save(fig, "fig2_dataset_placeholder")


def fig_metrics(cells) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    width = 0.19
    for ax, crop, tag in zip(axes, ("sam", "bbox"), ("(a)", "(b)")):
        for j, (key, label) in enumerate(METRICS):
            xs = [i + (j - 1.5) * width for i in range(len(MODEL_ORDER))]
            vals = [cells[(m, crop)][key] for m in MODEL_ORDER]
            ax.bar(xs, vals, width, color=METRIC_COLOR[j], label=label, edgecolor="white", lw=0.4)
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=5.6,
                        rotation=90)
        ax.set_xticks(range(len(MODEL_ORDER)))
        ax.set_xticklabels([TICK_LABEL[m] for m in MODEL_ORDER])
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(f"{tag} {crop} crop", loc="left")
        ax.grid(axis="y", lw=0.4, alpha=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Score")
    axes[1].legend(ncol=4, loc="upper center", bbox_to_anchor=(-0.05, -0.2), frameon=False)
    save(fig, "fig3_metrics")


def fig_ablation(cells) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    width = 0.36
    for i, m in enumerate(MODEL_ORDER):
        s, b = cells[(m, "sam")]["accuracy"], cells[(m, "bbox")]["accuracy"]
        ax.bar(i - width / 2, s, width, color=MODEL_COLOR[m], edgecolor="#333333", lw=0.6)
        ax.bar(i + width / 2, b, width, color="white", edgecolor=MODEL_COLOR[m], lw=1.4,
               hatch="///")
        ax.text(i - width / 2, s + 0.01, f"{s:.3f}", ha="center", fontsize=7)
        ax.text(i + width / 2, b + 0.01, f"{b:.3f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(MODEL_ORDER)))
    ax.set_xticklabels([TICK_LABEL[m] for m in MODEL_ORDER])
    ax.set_ylim(0.6, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("(a) Accuracy by crop", loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc="#BBBBBB", ec="#333333", label="sam"),
                       Patch(fc="white", ec="#555555", hatch="///", label="bbox")],
              loc="upper left", frameon=False)
    ax.grid(axis="y", lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)

    ax = axes[1]
    width = 0.19
    for j, (key, label) in enumerate(METRICS):
        xs = [i + (j - 1.5) * width for i in range(len(MODEL_ORDER))]
        deltas = [round(cells[(m, "sam")][key] - cells[(m, "bbox")][key], 3) for m in MODEL_ORDER]
        ax.bar(xs, deltas, width, color=METRIC_COLOR[j], label=label, edgecolor="white", lw=0.4)
        for x, d in zip(xs, deltas):
            ax.text(x, d + 0.003, f"{d:.3f}", ha="center", va="bottom", fontsize=5.6, rotation=90)
    ax.set_xticks(range(len(MODEL_ORDER)))
    ax.set_xticklabels([TICK_LABEL[m] for m in MODEL_ORDER])
    ax.set_ylim(0, 0.20)
    ax.set_ylabel("sam \u2212 bbox")
    ax.set_title("(b) Gain from the SAM mask", loc="left")
    ax.legend(ncol=2, loc="upper left", frameon=False)
    ax.grid(axis="y", lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig4_ablation")


def fig_curves(curves) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for m in MODEL_ORDER:
        for crop, ls, mk in (("sam", "-", "o"), ("bbox", "--", "s")):
            c = curves[(m, crop)]
            ax.plot(c["eval_epochs"], c["accuracy"], ls=ls, marker=mk, ms=3.5, lw=1.3,
                    color=MODEL_COLOR[m], label=f"{MODEL_LABEL[m]}, {crop}")
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Accuracy")
    ax.set_xticks([200, 400, 600, 800, 1000])
    ax.set_ylim(0.5, 1.02)
    ax.grid(lw=0.4, alpha=0.5)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    save(fig, "fig5_curves")


def main() -> None:
    cells = load_cells()
    curves = load_curves()
    fig_workflow()
    fig_dataset_placeholder()
    fig_metrics(cells)
    fig_ablation(cells)
    fig_curves(curves)
    print("sam - bbox deltas (from results/metrics.json):")
    for m in MODEL_ORDER:
        d = {k: round(cells[(m, "sam")][k] - cells[(m, "bbox")][k], 3) for k, _ in METRICS}
        print(f"  {MODEL_LABEL[m]}: {d}")
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
