"""Draw a standalone development results figure from metric files."""

import argparse
import json
from pathlib import Path

SERIES = (
    ("dev-identity.json", "Identity · development"),
    ("dev-schema.json", "Schema-diff · development"),
    ("dev-rewrite.json", "AST rewrite · development"),
    ("dev-grammar.json", "Grammar rules · development"),
    ("challenge-grammar.json", "Grammar rules · alternate layout"),
)


def main():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    cli = argparse.ArgumentParser()
    cli.add_argument("results", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    scores = [json.loads((args.results / path).read_text())["semantic_repair_success"] for path, _ in SERIES]
    labels = [label for _, label in SERIES]
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    bars = ax.barh(labels, [score["rate"] for score in scores],
                  color=["#637b73", "#637b73", "#39866e", "#235d4c", "#ac6842"])
    ax.bar_label(bars, labels=[f'{s["successes"]}/{s["total"]}' for s in scores], padding=6)
    ax.set(xlim=(0, 1.15), xlabel="Verified repairs / designated repair tasks",
           title="SQL repair rules across two implementation layouts")
    ax.set_xticks([0, .25, .5, .75, 1], labels=None)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
