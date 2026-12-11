"""
JM-62 disagreement tree analysis: what the adapter-led choices did to the final test RMSE.

Reads `<label>_logs/tree.json` from `tree_runs.py`. Every run of a tree (root or fork) ends as one leaf, scored like
`score_test.py`: the version selected on validation, on the final test houses. A fork took the adapter-led choice
("A") at the decision it was forked at; every run took base's choice ("B") at its own later disagreements.

Split comparison: at each split (a run and a decision where the choices differ), the leaves below the adapter-led
side are the fork and its descendants, and the leaves below base's side are the run's own end and the forks it
made later. The split's effect is the mean test RMSE of the first group minus that of the second (negative means
the adapter-led choice helped). Leaves: each leaf's test RMSE with its counts of A and B choices.

    python tree_analysis.py trajectories/macbook/jm62-tree_logs/tree.json [--out <file.json>]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from score_test import ANSWERS, score_run
from tree_runs import disagreements

Runs = dict[str, dict[str, Any]]


def load_runs(tree: Path) -> Runs:
    """Every run of the trees, keyed by its directory, with its test and validation RMSE and its split decisions."""
    labels = pd.read_csv(ANSWERS)
    runs: Runs = {}
    for node in json.loads(tree.read_text()):
        if node.get("run_dir") in (None, "None"):
            continue
        run = Path(node["run_dir"])
        score = score_run(run, labels)
        runs[node["run_dir"]] = {
            **node,
            "test": score["test"]["rmse"] if score["test"] else None,
            "validation": score["validation"]["rmse"] if score["validation"] else None,
            "splits": [d for d, _, _ in disagreements(run)],
        }
    return runs


def mean_test(leaves: list[dict[str, Any]]) -> float | None:
    scored = [leaf["test"] for leaf in leaves if leaf["test"] is not None]
    return statistics.mean(scored) if scored else None


def split_effects(runs: Runs) -> list[dict[str, Any]]:
    children: dict[str, list[dict[str, Any]]] = {}
    for run in runs.values():
        if run["kind"] == "fork":
            children.setdefault(run["parent"], []).append(run)

    def subtree(run_dir: str, after: int | None = None) -> list[dict[str, Any]]:
        """The run's own leaf and the leaves of its forks made after decision `after`."""
        leaves = [runs[run_dir]]
        for child in children.get(run_dir, []):
            if after is None or child["decision"] > after:
                leaves += subtree(child["run_dir"])
        return leaves

    splits = []
    for run_dir in runs:
        for child in children.get(run_dir, []):
            adapter, base = mean_test(subtree(child["run_dir"])), mean_test(subtree(run_dir, child["decision"]))
            effect = adapter - base if adapter is not None and base is not None else None
            splits.append({"root": root_of(runs, run_dir), "run": Path(run_dir).name, "decision": child["decision"]})
            splits[-1] |= {"adapter_side": adapter, "base_side": base, "effect": effect}
    return splits


def leaf_counts(runs: Runs) -> list[dict[str, Any]]:
    leaves = []
    for run_dir, run in runs.items():
        a_choices, b_choices, current = 0, len(run["splits"]), run
        while current["kind"] == "fork":
            a_choices += 1
            parent = runs[current["parent"]]
            b_choices += sum(d < current["decision"] for d in parent["splits"])
            current = parent
        leaves.append({"run": run_dir, "root": root_of(runs, run_dir), "A": a_choices, "B": b_choices})
        leaves[-1] |= {"test": run["test"], "validation": run["validation"]}
    return leaves


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tree", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    runs = load_runs(args.tree)
    splits, leaves = split_effects(runs), leaf_counts(runs)
    effects = [s["effect"] for s in splits if s["effect"] is not None]
    summary = {
        "roots": len({leaf["root"] for leaf in leaves}),
        "leaves": len(leaves),
        "splits": len(splits),
        "mean_split_effect": statistics.mean(effects) if effects else None,
        "splits_adapter_better": sum(e < 0 for e in effects),
        "splits_base_better": sum(e > 0 for e in effects),
    }
    for split in splits:
        print(f"{split['root']} d{split['decision']}: adapter side {fmt(split['adapter_side'])}, "
              f"base side {fmt(split['base_side'])}, effect {fmt(split['effect'])}")  # fmt: skip
    for leaf in sorted(leaves, key=lambda x: (x["root"], x["A"])):
        print(f"{leaf['root']} leaf A={leaf['A']} B={leaf['B']}: test {fmt(leaf['test'])}")
    print(json.dumps(summary, indent=2))
    if args.out is not None:
        args.out.write_text(json.dumps({"summary": summary, "splits": splits, "leaves": leaves}, indent=2))
    return 0


def root_of(runs: Runs, run_dir: str) -> str:
    current = runs[run_dir]
    while current["kind"] == "fork":
        current = runs[current["parent"]]
    return current.get("label", Path(current["run_dir"]).name)


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.0f}"


if __name__ == "__main__":
    sys.exit(main())
