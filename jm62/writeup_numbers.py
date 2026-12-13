"""Print every number of the write-up's results section from `jm62/results/`, without the raw runs.

python jm62/writeup_numbers.py
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import ttest_rel

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "jm62" / "results"
sys.path.insert(0, str(REPO))

from forecast_ranking import pairwise_accuracy, picks_best  # noqa: E402

SETUPS = {"no_forecasting": "No forecasting", "base_forecasting": "Base forecasting",
          "trained_forecaster": "Trained forecaster"}  # fmt: skip
BASE, TRAINED = "inkling-2-mini", "grpo-round1"


def table_1() -> None:
    scores: dict[str, dict[int, float]] = defaultdict(dict)
    with (RESULTS / "test_scores.csv").open() as f:
        for row in csv.DictReader(f):
            scores[row["setup"]][int(row["seed"])] = float(row["test_rmse"])
    seeds = sorted(scores["no_forecasting"])
    v = {setup: [scores[setup][s] for s in seeds] for setup in SETUPS}
    print(f"Table 1: test RMSE over {len(seeds)} paired seeds {seeds}")
    for setup, name in SETUPS.items():
        print(f"  {name}: {st.mean(v[setup]):,.0f} ± {st.stdev(v[setup]) / len(seeds) ** 0.5:,.0f}")
    for a, b in (("base_forecasting", "no_forecasting"), ("trained_forecaster", "no_forecasting"),
                 ("trained_forecaster", "base_forecasting")):  # fmt: skip
        better = sum(x < y for x, y in zip(v[a], v[b], strict=True))
        gain = st.mean(v[b]) - st.mean(v[a])
        print(f"  {SETUPS[a]} vs {SETUPS[b]}: better on {better} of {len(seeds)}, mean gain {gain:,.0f} "
              f"({gain / st.mean(v[b]):.1%}), paired t-test p = {ttest_rel(v[a], v[b]).pvalue:.3f}")  # fmt: skip


def heldout() -> None:
    print("Held-out check: 15 decision points of seeds 206 and 207, full forecast prompt")
    for name, label in (("t0", "temperature 0"), ("t07", "temperature 0.7, 8 replies per point")):
        rows = [json.loads(line) for line in (RESULTS / f"heldout_check_{name}.jsonl").read_text().splitlines()]
        rows = [r for r in rows if r["prompt"] == "forecast_prompt" and r.get("forecasts")]
        per_point: dict[tuple, list[float]] = defaultdict(list)
        for model in (BASE, TRAINED):
            mine = [r for r in rows if r["model"] == model]
            for r in mine:
                per_point[(model, r["seed"], r["decision"])].append(pairwise_accuracy(r["forecasts"], r["measured"]))
            top = st.mean(picks_best(r["forecasts"], r["measured"]) for r in mine)
            pairs = st.mean(pairwise_accuracy(r["forecasts"], r["measured"]) for r in mine)
            print(f"  {label}, {model}: top pick is the measured best {top:.0%}, pairs ordered correctly {pairs:.0%}")
        if name == "t07":
            points = sorted({(s, d) for _, s, d in per_point})
            better = sum(st.mean(per_point[(TRAINED, *p)]) > st.mean(per_point[(BASE, *p)]) for p in points)
            print(f"  {label}: trained orders pairs better on {better} of {len(points)} decision points")


def table_2() -> None:
    errors = json.loads((RESULTS / "forecast_errors.json").read_text())
    groups = errors["all_tree_decisions_by_position"]
    print("Table 2: base forecast error (forecast minus measured validation RMSE), JM-58 runs")
    for key, name in (("A", "First proposal (A)"), ("not A", "Other proposals")):
        g, low = groups[key], groups[f"{key}, lowest forecast"]
        print(f"  {name}: {g['n']} forecasts, {g['optimistic']} too optimistic ({g['optimistic'] / g['n']:.0%}), "
              f"median {g['median_error']:,}; lowest-forecast only: median {low['median_error']:,} ({low['n']})")  # fmt: skip
    pairs = [p for p in errors["forked_pairs"] if p["greedy_rmse"] < 1e6]
    print(f"Figure 3: {len(pairs)} decision points, mean error of Inkling's choice "
          f"{st.mean(p['model_error'] for p in pairs):,.0f}, of the lowest-forecast proposal "
          f"{st.mean(p['greedy_error'] for p in pairs):,.0f}")  # fmt: skip


def tree() -> None:
    summary = json.loads((RESULTS / "tree_analysis.json").read_text())["summary"]
    ties = summary["splits"] - summary["splits_adapter_better"] - summary["splits_base_better"]
    print(f"Run tree, seeds 401-403: {summary['splits']} disagreements; trained better {summary['splits_adapter_better']}, "
          f"base better {summary['splits_base_better']}, ties {ties}; mean effect {summary['mean_split_effect']:,.0f}")  # fmt: skip


if __name__ == "__main__":
    table_1()
    heldout()
    table_2()
    tree()
