"""Figure 1 of the write-up: test RMSE of the three settings over 9 paired seeds (301-306, 401-403).

Seeds 301-306 come from the eval runs; for 401-403 the base and adapter scores are the tree's pure leaves
(every decision by base forecasts, or every decision by the adapter), and no-forecast has its own runs.
"""

import json
import statistics as st
from getpass import getuser
from pathlib import Path

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "trajectories" / getuser()
FIGURES = REPO / "jm62" / "figures"
LOGS = HERE / "jm62-eval_logs"
SEEDS = [301, 302, 303, 304, 305, 306, 401, 402, 403]
TITLE = "Is forecasting worth the tokens? For a $0.06 Inkling Mini agent, yes."


def eval_scores(arm: str) -> dict[int, float]:
    rows = json.loads((LOGS / "test_scores.json").read_text()) + json.loads(
        (LOGS / "test_scores_304_306.json").read_text()
    )
    if arm == "noforecast":
        rows = json.loads((LOGS / "test_scores_noforecast.json").read_text())
    tag = f"jm62-eval-{arm}-s"
    return {int(r["run"].split(tag)[1]): r["test"]["rmse"] for r in rows if tag in r["run"]}


def tree_scores() -> tuple[dict[int, float], dict[int, float]]:
    leaves = json.loads((HERE / "jm62-tree_logs" / "analysis.json").read_text())["leaves"]
    base, adapter = {}, {}
    for leaf in leaves:
        seed = int(leaf["root"].split("-s")[1])
        if leaf["A"] == 0:
            base[seed] = leaf["test"]
        elif leaf["B"] == 0:
            adapter[seed] = leaf["test"]
    return base, adapter


def main() -> None:
    tree_base, tree_adapter = tree_scores()
    arms = {
        "No forecasting": eval_scores("noforecast"),
        "Base forecasting": eval_scores("base") | tree_base,
        "Trained forecaster": eval_scores("forecast") | tree_adapter,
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
