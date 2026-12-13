"""Figure 1 of the write-up: test RMSE of the three settings over 9 paired seeds (301-306, 401-403).

Seeds 301-306 come from the eval runs; for 401-403 the base and adapter scores are the tree's pure leaves
(every decision by base forecasts, or every decision by the adapter), and no-forecast has its own runs.
"""

import csv
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "jm62" / "results"
FIGURES = REPO / "jm62" / "figures"
SEEDS = [301, 302, 303, 304, 305, 306, 401, 402, 403]
TITLE = "Spending part of a $0.06 budget on forecasts\ngives Inkling Mini a better final model."


def scores() -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    with (RESULTS / "test_scores.csv").open() as f:
        for row in csv.DictReader(f):
            out.setdefault(row["setup"], {})[int(row["seed"])] = float(row["test_rmse"])
    return out


def main() -> None:
    by_setup = scores()
    arms = {
        "No forecasting": by_setup["no_forecasting"],
        "Base forecasting": by_setup["base_forecasting"],
        "Trained forecaster": by_setup["trained_forecaster"],
    }
    values = {name: [scores[s] for s in SEEDS] for name, scores in arms.items()}
    for name, v in values.items():
        print(f"{name}: mean {st.mean(v):,.0f} se {st.stdev(v) / len(v) ** 0.5:,.0f}")
    no, base, trained = values.values()
    print("base < no:", sum(b < n for b, n in zip(base, no)), "of 9")
    print("trained < no:", sum(t < n for t, n in zip(trained, no)), "of 9")
    print("trained < base:", sum(t < b for t, b in zip(trained, base)), "of 9")

    colors = ["#8a8a85", "#55575a", "#2a7de1"]
    markers = ["^", "o", "D"]
    fig, ax = plt.subplots(figsize=(8.4, 5.6), dpi=150)
    for i, (name, v) in enumerate(values.items()):
        mean, se = st.mean(v), st.stdev(v) / len(v) ** 0.5
        ax.errorbar(i, mean, yerr=se, fmt=markers[i], color=colors[i], markersize=9, capsize=10, capthick=2, lw=2)
        ax.annotate(f"{mean:,.0f} ± {se:,.0f}", (i, mean), xytext=(14, 0), textcoords="offset points",
                    va="center", fontsize=11, color="#333333")
    ax.set_xticks(range(3), list(values))
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylim(24500, 28500)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:,.0f}")
    ax.set_ylabel("Average test RMSE (lower is better)")
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(TITLE, fontsize=13, pad=12)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "forecasting_hierarchy_9_seeds.png"
    fig.savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main()
