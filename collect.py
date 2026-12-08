"""
Grow a tree of branches from a completed held-out run, forking wherever the model and greedy disagree.

Greedy picks the proposal with the lowest forecast RMSE (the first listed one if several share it). A fork is a
choice where the model picked a proposal with a higher forecast than greedy's (a strict disagreement) and enough
budget is left to try greedy's choice. The thresholds are the median spend and median step count of one scored
decision in the root run, unless given. Forks are chosen from the recorded choices only, before any alternate
outcome is known.

Each fork runs `branch.py` with greedy's choice, so its original choice keeps the run's recorded continuation.
Every completed branch is read like a full run: its own later disagreements become forks too. Up to `--parallel`
branches run at once, each in its own container pinned to `--cores` CPUs of its own (slot i gets CPUs
i*cores to i*cores+cores-1), all against one model server. A new fork starts as soon as a slot is free.

    python collect.py <root run> --host_url https://<job>--8000.hf.jobs/v1 --parallel 4 --target 10
    python collect.py <root run> --dry_run      # list the tree and the forks without running anything

`<root run>/collect/index.json` lists every strict disagreement in the tree with its status and, once run, both
outcomes. Branch logs go to `<root run>/collect/logs/`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import statistics
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Node:
    """A completed run in the tree: the root or a branch."""

    path: Path
    parent: Node | None
    fork_decision: int
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def depth(self) -> int:
        return 0 if self.parent is None else self.parent.depth + 1


def read_json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def is_complete_branch(path: Path) -> bool:
    meta = path / "branch.json"
    return meta.exists() and read_json(meta).get("max_new_steps") is None and "result" in read_json(meta)


def discover(root: Path) -> list[Node]:
    """The root and every completed branch below it, parents first. Short replay checks are left out."""
    nodes = [Node(root, None, 0)]
    for node in nodes:
        for child in sorted((node.path / "branches").glob("d*")):
            if is_complete_branch(child):
                meta = read_json(child / "branch.json")
                nodes.append(Node(child, node, meta["decision"], meta))
    return nodes


def selection(node: Node) -> dict[str, Any]:
    """The version the run selected by validation and its reward score (absent on runs before the reward split)."""
    path = node.path / "versions" / "submission.json"
    summary = read_json(path) if path.exists() else {}
    selected = summary.get("selected_version") or {}
    return {"selected_version": selected.get("version"), "reward": summary.get("reward")}


def outcome(node: Node) -> dict[str, Any]:
    """Best validation RMSE the run retained, the selected version's reward score, its spend and how it ended."""
    if node.parent is not None:
        result = node.meta["result"]
        return {
            "best_validation_rmse": result["best_validation_rmse"],
            **selection(node),
            "total_cost": result["total_cost"],
            "steps_used": result["steps_used"],
            "exit_status": result["exit_status"],
        }
    scores = [read_json(m)["validation"]["rmse"] for m in sorted((node.path / "versions").glob("v*/meta.json"))]
    info = read_json(node.path / "housePriceHeldout.traj").get("info", {})
    return {
        "best_validation_rmse": min(scores) if scores else None,
        **selection(node),
        "total_cost": info.get("model_stats", {}).get("total_cost"),
        "steps_used": len(read_json(node.path / "housePriceHeldout.traj")["trajectory"]),
        "exit_status": info.get("exit_status"),
    }


def thresholds(root: Path) -> tuple[float, int]:
    """Median spend and median step count of one scored decision in the root run."""
    records = [r for r in read_json(root / "forecasts" / "decisions.json")["records"] if r.get("decision")]
    scored = [r for r in records if r["outcome"]["type"] == "scored"]
    if not scored:
        return 0.0, 0
    return (
        statistics.median(r["spend"]["total_cost"] for r in scored),
        int(statistics.median(len(r["steps"]) for r in scored)),
    )


def branch_dirs(node: Node, decision: int, choice: str) -> list[Path]:
    name = f"d{decision:03d}-{choice}"
    found = [node.path / "branches" / name, *sorted((node.path / "branches").glob(f"{name}-[0-9]*"))]
    return [p for p in found if p.exists()]


def disagreements(node: Node, min_cost: float, min_steps: int) -> list[dict[str, Any]]:
    """Strict disagreements the run made itself (after its own fork), with what is needed to decide on a fork."""
    rows = []
    for record in read_json(node.path / "forecasts" / "decisions.json")["records"]:
        decision = record.get("decision")
        if not decision or decision <= node.fork_decision or not record.get("choice") or not record.get("choice_state"):
            continue
        forecasts = {p["id"]: p["forecast_rmse"] for p in record["proposals"]}
        low = min(forecasts.values())
        greedy = next(p["id"] for p in record["proposals"] if p["forecast_rmse"] == low)
        if forecasts[record["choice"]] == low:
            continue
        budget = read_json(node.path / record["choice_state"])["budget"]
        cost_left = budget["per_instance_cost_limit"] - budget["model_stats"]["total_cost"]
        steps_left = budget["max_steps"] - budget["steps_used"]
        rows.append(
            {
                "run": node.path,
                "node": node,
                "decision": decision,
                "step": record["step"],
                "checkpoint": record["choice_state"],
                "recorded_choice": record["choice"],
                "alternate_choice": greedy,
                "recorded_forecast": forecasts[record["choice"]],
                "alternate_forecast": low,
                "cost_left": cost_left,
                "steps_left": steps_left,
                "usable": cost_left >= min_cost and steps_left >= min_steps,
            }
        )
    return rows


def status(row: dict[str, Any], running: set[tuple[Path, int]]) -> tuple[str, Path | None]:
    if not row["usable"]:
        return "low budget", None
    if (row["run"], row["decision"]) in running:
        return "running", None
    dirs = branch_dirs(row["node"], row["decision"], row["alternate_choice"])
    complete = [d for d in dirs if is_complete_branch(d)]
    if complete:
        return "done", complete[0]
    if [d for d in dirs if not d.name.endswith("-check")]:
        return "failed", dirs[0]
    return "pending", None


def survey(root: Path, min_cost: float, min_steps: int, running: set[tuple[Path, int]]) -> list[dict[str, Any]]:
    rows = []
    for node in discover(root):
        for row in disagreements(node, min_cost, min_steps):
            row["status"], row["branch"] = status(row, running)
            rows.append(row)
    return rows


def index_entry(root: Path, row: dict[str, Any]) -> dict[str, Any]:
    node: Node = row["node"]
    entry = {
        "run": str(row["run"].relative_to(root.parent)),
        "root": root.name,
        "depth": node.depth,
        **{k: row[k] for k in ("decision", "step", "recorded_choice", "alternate_choice")},
        "checkpoint": str((row["run"] / row["checkpoint"]).relative_to(root.parent)),
        "recorded_forecast": row["recorded_forecast"],
        "alternate_forecast": row["alternate_forecast"],
        "cost_left": round(row["cost_left"], 6),
        "steps_left": row["steps_left"],
        "status": row["status"],
        "branch": None if row["branch"] is None else str(row["branch"].relative_to(root.parent)),
        "recorded_outcome": outcome(node),
        "alternate_outcome": None,
    }
    if row["status"] == "done":
        entry["alternate_outcome"] = outcome(
            Node(row["branch"], node, row["decision"], read_json(row["branch"] / "branch.json"))
        )
    return entry


def write_index(root: Path, rows: list[dict[str, Any]], min_cost: float, min_steps: int) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    out = root / "collect" / "index.json"
    out.parent.mkdir(exist_ok=True)
    nodes = discover(root)
    out.write_text(
        json.dumps(
            {
                "root": root.name,
                "updated": datetime.datetime.now().isoformat(timespec="seconds"),
                "fork_rule": {"min_cost_left": min_cost, "min_steps_left": min_steps, "alternate": "greedy"},
                "counts": counts,
                "runs": [
                    {"run": str(n.path.relative_to(root.parent)), "depth": n.depth, "fork_decision": n.fork_decision}
                    for n in nodes
                ],
                "forks": [index_entry(root, row) for row in rows],
            },
            indent=2,
        )
    )
    return counts


def run_branch(row: dict[str, Any], extra: list[str], log_dir: Path, cpuset: str | None) -> int:
    name = f"{row['run'].name}__d{row['decision']:03d}-{row['alternate_choice']}"
    command = [
        sys.executable,
        "branch.py",
        str(row["run"]),
        "--decision",
        str(row["decision"]),
        "--choice",
        row["alternate_choice"],
        *extra,
        *(["--cpuset", cpuset] if cpuset else []),
    ]
    with (log_dir / f"{name}.out").open("w") as log:
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="completed run to grow the tree from")
    parser.add_argument("--host_url", help="model server; defaults to the one in each run's args.yaml")
    parser.add_argument("--model_name", help="override the model, e.g. replay for a scripted test")
    parser.add_argument("--replay_path", help="replay file, with --model_name replay")
    parser.add_argument("--parallel", type=int, default=4, help="branches running at once")
    parser.add_argument("--cores", type=int, default=2, help="CPUs pinned to each branch's container; 0: no pinning")
    parser.add_argument("--first_cpu", type=int, default=0, help="first CPU of slot 0")
    parser.add_argument("--target", type=int, default=10, help="stop starting forks once this many are done or running")
    parser.add_argument("--max_depth", type=int, help="fork only runs at most this deep (root is 0)")
    parser.add_argument("--min_cost_left", type=float, help="default: median spend of a scored root decision")
    parser.add_argument("--min_steps_left", type=int, help="default: median steps of a scored root decision")
    parser.add_argument("--retry_failed", action="store_true", help="run forks again whose branch did not finish")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    root: Path = args.root.resolve()
    min_cost, min_steps = thresholds(root)
    min_cost = args.min_cost_left if args.min_cost_left is not None else min_cost
    min_steps = args.min_steps_left if args.min_steps_left is not None else min_steps
    extra = [f"--{k}={getattr(args, k)}" for k in ("host_url", "model_name", "replay_path") if getattr(args, k)]
    log_dir = root / "collect" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    def todo(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        wanted = {"pending", "failed"} if args.retry_failed else {"pending"}
        rows = [r for r in rows if r["status"] in wanted and (r["run"], r["decision"]) not in attempted]
        if args.max_depth is not None:
            rows = [r for r in rows if r["node"].depth <= args.max_depth]
        return sorted(rows, key=lambda r: (r["node"].depth, r["step"], str(r["run"])))

    slots = [
        f"{args.first_cpu + i * args.cores}-{args.first_cpu + (i + 1) * args.cores - 1}" if args.cores else None
        for i in range(args.parallel)
    ]
    running: dict[Future[int], dict[str, Any]] = {}
    slot_of: dict[Future[int], str | None] = {}
    attempted: set[tuple[Path, int]] = set()
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        while True:
            busy = {(r["run"], r["decision"]) for r in running.values()}
            rows = survey(root, min_cost, min_steps, busy)
            counts = write_index(root, rows, min_cost, min_steps)
            print(f"{datetime.datetime.now():%H:%M:%S} {counts}", flush=True)
            if args.dry_run:
                for row in rows:
                    print(
                        f"  depth {row['node'].depth} {row['run'].relative_to(root.parent)} d{row['decision']:03d} "
                        f"step {row['step']}: {row['recorded_choice']} ({row['recorded_forecast']:.0f}) vs greedy "
                        f"{row['alternate_choice']} ({row['alternate_forecast']:.0f}), "
                        f"${row['cost_left']:.4f} and {row['steps_left']} steps left: {row['status']}"
                    )
                return 0
            started = counts.get("done", 0) + len(running)
            for row in todo(rows)[: max(0, min(args.parallel - len(running), args.target - started))]:
                print(
                    f"  start {row['run'].relative_to(root.parent)} d{row['decision']:03d}-{row['alternate_choice']}"
                    f" on cpus {slots[0]}",
                    flush=True,
                )
                attempted.add((row["run"], row["decision"]))
                cpuset = slots.pop(0)
                future = pool.submit(run_branch, row, extra, log_dir, cpuset)
                running[future] = row
                slot_of[future] = cpuset
            if not running:
                return 0
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                row = running.pop(future)
                slots.append(slot_of.pop(future))
                print(
                    f"  end {row['run'].relative_to(root.parent)} d{row['decision']:03d}-{row['alternate_choice']} "
                    f"exit {future.result()}",
                    flush=True,
                )


if __name__ == "__main__":
    sys.exit(main())
