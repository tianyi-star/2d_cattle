# Copyright 2026 Bo, Zhengzhou University / Mutong
# SPDX-License-Identifier: Apache-2.0
"""Metric names for the six-cell comparison.

This module does not store recognition numbers. A measured table belongs in
``outputs/*/metrics.json`` after a training run.

Definitions
-----------
* **Accuracy** — closed-set identification accuracy of the ArgMax over the
  ArcFace classifier on held-out query crops.
* **Recall@k** — fraction of queries whose true identity appears in the top-k
  gallery identities ranked by cosine similarity (re-ID retrieval).
"""

from __future__ import annotations

import argparse
import sys


def render_metrics_markdown(table: dict) -> str:
    """Format a measured metrics table. The caller supplies every number."""

    lines = [
        "| Backbone | Crop | Accuracy | Recall@1 | Recall@5 | mAP |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for cell in table["cells"]:
        lines.append(
            f"| {cell['display_name']} | {cell['crop']} "
            f"| {cell['accuracy']:.3f} "
            f"| {cell['recall_at_1']:.3f} "
            f"| {cell['recall_at_5']:.3f} "
            f"| {cell['mAP']:.3f} |"
        )
    note = table.get("note") or "Accuracy / Recall@1 / Recall@5 / mAP."
    lines.append("")
    lines.append(f"*{note}*")
    return "\n".join(lines)


def render_acc_curves_markdown(curves: dict) -> str:
    """Format a measured accuracy history. The caller supplies every number."""

    epochs = curves["curves"][0]["eval_epochs"]
    lines = [
        "| Backbone | Crop | " + " | ".join(str(epoch) for epoch in epochs) + " |",
        "| --- | --- |" + " ---: |" * len(epochs),
    ]
    for entry in curves["curves"]:
        acc = " | ".join(f"{value:.3f}" for value in entry["accuracy"])
        lines.append(f"| {entry['display_name']} | {entry['crop']} | {acc} |")
    note = curves.get("note") or "Closed-set accuracy callback histories."
    lines.append("")
    lines.append(f"*{note}*")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(
        description="Metric definitions only. This command does not write recognition numbers."
    ).parse_args(argv)
    print(
        "src.metrics no longer stores or writes recognition numbers. "
        "Use the metrics.json written by a training run.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
