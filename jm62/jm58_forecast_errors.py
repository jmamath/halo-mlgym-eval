"""JM-58 roots: forecast error of the chosen proposal (forecast minus its first successful validation RMSE; negative
means too optimistic), and at forked strict disagreements, the error of the model's pick (root) vs greedy's (fork)."""

import json
import statistics
from getpass import getuser
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "trajectories" / getuser()
ROOTS = sorted(HERE.glob("2026-12-08_1604__*jm58-r*"))


def records(run: Path) -> dict[int, dict]:
    return {r["decision"]: r for r in json.loads((run / "forecasts" / "decisions.json").read_text())["records"]}


def greedy(record: dict) -> str:
    low = min(p["forecast_rmse"] for p in record["proposals"])
    return next(p["id"] for p in record["proposals"] if p["forecast_rmse"] == low)


def summary(errors: list[float]) -> dict:
    return {
        "n": len(errors),
        "mean_error": round(statistics.mean(errors)),
        "median_error": round(statistics.median(errors)),
        "mean_abs_error": round(statistics.mean(abs(e) for e in errors)),
        "optimistic": sum(e < 0 for e in errors),
    }


roots, all_errors, by_agreement, pairs = {}, [], {"agreed": [], "disagreed": []}, []
for root in ROOTS:
    recs = records(root)
    errors, other = [], {}
    for d, r in recs.items():
        if r["outcome"]["type"] != "scored":
            other[r["outcome"]["type"]] = other.get(r["outcome"]["type"], 0) + 1
            continue
        e = r["outcome"]["forecast_error"]
        errors.append(e)
        forecasts = {p["id"]: p["forecast_rmse"] for p in r["proposals"]}
        by_agreement["agreed" if forecasts[r["choice"]] == min(forecasts.values()) else "disagreed"].append(e)
    all_errors += errors
    roots[root.name[-7:]] = {**summary(errors), "decisions": len(recs), "not_scored": other}
    for fork in json.loads((root / "collect" / "index.json").read_text())["forks"]:
        if fork["status"] != "done":
            continue
        own = records(root.parent / fork["run"])[fork["decision"]]
        alt = records(root.parent / fork["branch"])[fork["decision"]]
        assert own["choice"] == fork["recorded_choice"] and alt["choice"] == fork["alternate_choice"] == greedy(own)
        row = {
            "root": root.name[-7:],
            "depth": fork["depth"],
            "decision": fork["decision"],
            "model": own["choice"],
            "greedy": alt["choice"],
        }
        for side, rec in (("model", own), ("greedy", alt)):
            o = rec["outcome"]
            row[f"{side}_forecast"] = {p["id"]: p["forecast_rmse"] for p in rec["proposals"]}[rec["choice"]]
            row[f"{side}_rmse"] = round(o["rmse"]) if o["type"] == "scored" else None
            row[f"{side}_error"] = round(o["forecast_error"]) if o["type"] == "scored" else o["type"]
        pairs.append(row)

scored = [p for p in pairs if isinstance(p["model_error"], int) and isinstance(p["greedy_error"], int)]
result = {
    "roots": roots,
    "all_roots": summary(all_errors),
    "roots_by_agreement_with_greedy": {k: summary(v) for k, v in by_agreement.items()},
    "forked_pairs": pairs,
    "pairs_summary": {
        "both_scored": len(scored),
        "model": summary([p["model_error"] for p in scored]),
        "greedy": summary([p["greedy_error"] for p in scored]),
        "greedy_abs_error_larger": sum(abs(p["greedy_error"]) > abs(p["model_error"]) for p in scored),
        "greedy_actual_rmse_lower": sum(p["greedy_rmse"] < p["model_rmse"] for p in scored),
    },
}
by_position: dict[str, list[float]] = {}
for path in sorted(HERE.glob("2026-12-08_1604__*jm58-r*/**/forecasts/decisions.json")):
    for r in json.loads(path.read_text())["records"]:
        o = r["outcome"]
        if o["type"] != "scored" or o["rmse"] > 1e6:
            continue
        lowest = {p["id"]: p["forecast_rmse"] for p in r["proposals"]}[r["choice"]] == min(
            p["forecast_rmse"] for p in r["proposals"]
        )
        position = "A" if r["choice"] == "A" else "not A"
        by_position.setdefault(position, []).append(o["forecast_error"])
        by_position.setdefault(f"{position}, {'lowest' if lowest else 'not lowest'} forecast", []).append(
            o["forecast_error"]
        )
result["all_tree_decisions_by_position"] = {k: summary(v) for k, v in sorted(by_position.items())}
(Path(__file__).resolve().parent / "results" / "forecast_errors.json").write_text(json.dumps(result, indent=1))
print(json.dumps({k: v for k, v in result.items() if k != "forked_pairs"}, indent=1))
for p in pairs:
    print(p)
