"""Copy the numbers behind the write-up from the raw runs (`trajectories/<user>/`) into `jm62/results/`.

The figures and tables read only `jm62/results/`, so they regenerate without the raw runs:

- `test_scores.csv`: test and validation RMSE of the selected version, per seed and setup, with the run it comes from.
  Seeds 301-306 come from separate runs; for seeds 401-403 the two forecasting setups come from the run tree (the
  leaf that always followed the base forecasts, and the one that always followed the trained forecasts).
- `tree_analysis.json`: the run tree of seeds 401-403 (`tree_analysis.py`), with run folders as names, not paths.
- `collection_s201.json`: the decision points of collection run 201, for Figure 2.
- `heldout_check_t0.jsonl`, `heldout_check_t07.jsonl`: the replies of base Inkling (`inkling-2-mini`) and of the
  forecaster trained without seeds 206 and 207 (`grpo-round1`) on those seeds' 15 held-out decision points
  (`heldout_forecast_check.py`), at temperature 0 (one reply per prompt) and 0.7 (eight). Replies of other adapters
  are left out.
- `forecast_errors.json` is written by `jm58_forecast_errors.py`.

    python jm62/export_results.py
"""

from __future__ import annotations

import csv
import json
from getpass import getuser
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "trajectories" / getuser()
RESULTS = REPO / "jm62" / "results"
SEEDS = [301, 302, 303, 304, 305, 306, 401, 402, 403]
MODELS = ("inkling-2-mini", "grpo-round1")
SETUPS = {"noforecast": "no_forecasting", "base": "base_forecasting", "forecast": "trained_forecaster"}


def eval_rows() -> list[dict]:
    logs = RUNS / "jm62-eval_logs"
    rows = []
    for name in ("test_scores.json", "test_scores_304_306.json", "test_scores_noforecast.json"):
        rows += json.loads((logs / name).read_text())
    out = []
    for r in rows:
        arm, seed = r["run"].split("jm62-eval-")[1].rsplit("-s", 1)
        if arm in SETUPS:
            out.append({"seed": int(seed), "setup": SETUPS[arm], "source": r["run"],
                        "selected_version": r["selected_version"],
                        "validation_rmse": r["validation"]["rmse"], "test_rmse": r["test"]["rmse"]})  # fmt: skip
    return out


def tree() -> dict:
    analysis = json.loads((RUNS / "jm62-tree_logs" / "analysis.json").read_text())
    for row in analysis["leaves"] + analysis["splits"]:
        row["run"] = Path(row["run"]).name
    return analysis


def tree_rows(analysis: dict) -> list[dict]:
    out = []
    for leaf in analysis["leaves"]:
        setup = "base_forecasting" if leaf["A"] == 0 else "trained_forecaster" if leaf["B"] == 0 else None
        if setup:
            out.append({"seed": int(leaf["root"].split("-s")[1]), "setup": setup, "source": f"tree leaf {leaf['run']}",
                        "selected_version": "", "validation_rmse": leaf["validation"], "test_rmse": leaf["test"]})  # fmt: skip
    return out


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    analysis = tree()
    (RESULTS / "tree_analysis.json").write_text(json.dumps(analysis, indent=1) + "\n")

    rows = [r for r in eval_rows() + tree_rows(analysis) if r["seed"] in SEEDS]
    rows.sort(key=lambda r: (list(SETUPS.values()).index(r["setup"]), r["seed"]))
    if sorted((r["setup"], r["seed"]) for r in rows) != sorted((s, n) for s in SETUPS.values() for n in SEEDS):
        raise SystemExit("expected one score per setup and seed")
    with (RESULTS / "test_scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    run = next(RUNS.glob("*jm62-collect-s201"))
    points = json.loads((run / "outcomes.json").read_text())["points"]
    keep = ("id", "text", "forecast_rmse", "rmse", "chosen", "replayed")
    points = [{"decision": p["decision"], "choice": p["choice"], "complete": p["complete"],
               "proposals": [{k: q.get(k) for k in keep} for q in p["proposals"]]} for p in points]  # fmt: skip
    (RESULTS / "collection_s201.json").write_text(json.dumps({"run": run.name, "points": points}, indent=1) + "\n")

    sources = {
        "t0": [RUNS / "jm62_sft/heldout_check/replies.jsonl", RUNS / "jm62_grpo/check/round1/replies.jsonl"],
        "t07": [RUNS / "jm62_grpo/check_t07/replies.jsonl"],
    }
    for name, files in sources.items():
        lines = [line for f in files for line in f.read_text().splitlines() if json.loads(line)["model"] in MODELS]
        (RESULTS / f"heldout_check_{name}.jsonl").write_text("\n".join(lines) + "\n")
    print("wrote", RESULTS.relative_to(REPO))


if __name__ == "__main__":
    main()
