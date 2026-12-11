"""
JM-62 disagreement tree: base Inkling 2 Mini against base with the GRPO forecaster's forecasts, from shared roots.

Each root is a main run (`run.py` as in `collect_outcomes.py`) with `--shadow_forecast_model <adapter>`: at every
choice, the agent also asks the adapter for forecasts and base for the choice those forecasts lead to, free of
charge. The run itself follows base's forecasts and choice. Wherever the two choices differ, this script forks the
run at that choice with `branch.py --shadow`: the fork sees the adapter's forecasts and makes the adapter-led
choice, then goes on as a run of its own, with the same rule at its later choices, until its budget ends. So every
leaf of a root's tree is a full-budget run whose differing choices were each led by base or by the adapter.

Runs share the CPU lanes, one container per lane; a running run is checked for new disagreements every
`--poll` seconds, so forks start while their parent still runs. `<label>_logs/tree.json` lists every node.

    python tree_runs.py --host_url https://<job>--8000.hf.jobs/v1 --adapter hosted_vllm/grpo-final --seeds 401 402 403
"""

from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from collect_outcomes import PYTHON, REPO, TRAJECTORIES, main_run_command, newest_run, say


def disagreements(run_dir: Path) -> list[tuple[int, str, str]]:
    """(decision, recorded choice, shadow choice) of each choice of the run where the two differ."""
    path = run_dir / "forecasts" / "decisions.json"
    if not path.exists():
        return []
    try:
        log = json.loads(path.read_text())
    except json.JSONDecodeError:
        return []
    found = []
    for record in [*log["records"], log.get("open") or {}]:
        shadow = record.get("shadow") or {}
        ready = record.get("decision") and record.get("choice") and shadow.get("choice")
        if ready and shadow["choice"] != record["choice"]:
            found.append((record["decision"], record["choice"], shadow["choice"]))
    return found


class Tree:
    def __init__(self, args: argparse.Namespace, logs: Path) -> None:
        self.args = args
        self.logs = logs
        self.jobs: collections.deque[tuple[str, Any]] = collections.deque()
        self.in_flight = 0
        self.forked: set[tuple[str, int]] = set()
        self.nodes: list[dict[str, Any]] = []
        self.cond = threading.Condition()

    def work(self, lane: str) -> None:
        while True:
            with self.cond:
                while not self.jobs and self.in_flight:
                    self.cond.wait()
                if not self.jobs:
                    self.cond.notify_all()
                    return
                job = self.jobs.popleft()
                self.in_flight += 1
            try:
                self.run(lane, job)
            finally:
                with self.cond:
                    self.in_flight -= 1
                    self.cond.notify_all()

    def run(self, lane: str, job: tuple[str, Any]) -> None:
        kind, spec = job
        if kind == "root":
            label = f"{self.args.label}-s{spec}"
            command = [*main_run_command(self.args, spec, lane, label), "--shadow_forecast_model", self.args.adapter]
            node: dict[str, Any] = {"kind": "root", "seed": spec, "label": label}
            log = self.logs / f"{label}.out"
        else:
            parent, decision, choice, shadow_choice = spec
            command = [PYTHON, "branch.py", parent, "--decision", str(decision), "--shadow", "--cpuset", lane]
            command += ["--host_url", self.args.host_url]
            node = {"kind": "fork", "parent": parent, "decision": decision, "base_choice": choice}
            node |= {"adapter_choice": shadow_choice}
            label = f"{Path(parent).name}-d{decision:03d}-{shadow_choice}"
            log = self.logs / f"{label}.out"
        say(f"lane {lane}: {label} starts")
        started = time.time()
        with log.open("w") as out:
            process = subprocess.Popen(command, cwd=REPO, stdout=out, stderr=subprocess.STDOUT)
            run_dir = None
            while process.poll() is None:
                time.sleep(self.args.poll)
                run_dir = run_dir or self.find_dir(kind, spec, label)
                if run_dir is not None:
                    self.fork(run_dir)
        run_dir = run_dir or self.find_dir(kind, spec, label)
        if run_dir is not None:
            self.fork(run_dir)
        node |= {"run_dir": str(run_dir), "exit": process.returncode, "minutes": round((time.time() - started) / 60, 1)}
        say(f"lane {lane}: {label} ended (exit {process.returncode})")
        with self.cond:
            self.nodes.append(node)
            (self.logs / "tree.json").write_text(json.dumps(self.nodes, indent=2))

    @staticmethod
    def find_dir(kind: str, spec: int | tuple[str, int, str, str], label: str) -> Path | None:
        if kind == "root" or isinstance(spec, int):
            return newest_run(label)
        parent, decision, _, shadow_choice = spec
        path = Path(parent) / "branches" / f"d{decision:03d}-{shadow_choice}-shadow"
        return path if path.exists() else None

    def fork(self, run_dir: Path) -> None:
        for decision, choice, shadow_choice in disagreements(run_dir):
            key = (str(run_dir), decision)
            with self.cond:
                if key in self.forked:
                    continue
                if len(self.forked) >= self.args.max_forks:
                    say(f"fork cap {self.args.max_forks} reached; {run_dir.name} d{decision} not forked")
                    self.forked.add(key)
                    continue
                self.forked.add(key)
                self.jobs.append(("fork", (str(run_dir), decision, choice, shadow_choice)))
                say(f"disagreement in {run_dir.name} at d{decision}: base {choice}, adapter {shadow_choice}; queued")
                self.cond.notify_all()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host_url", required=True)
    parser.add_argument("--adapter", required=True, help="litellm name of the served forecaster adapter")
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="one root per sampling seed")
    parser.add_argument("--lanes", nargs="+", default=["0-1", "2-3", "4-5", "6-7"], help="CPU sets, one per lane")
    parser.add_argument("--label", default="jm62-tree")
    parser.add_argument("--model", default="litellm:hosted_vllm/inkling-2-mini")
    parser.add_argument("--budget", type=float, default=0.06)
    parser.add_argument("--max_steps", type=int, default=100, help="safety cap on run steps")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_forks", type=int, default=40, help="safety cap on forks over all trees")
    parser.add_argument("--poll", type=float, default=20.0, help="seconds between checks for new disagreements")
    args = parser.parse_args()
    args.replay_path = None

    logs = TRAJECTORIES / f"{args.label}_logs"
    logs.mkdir(parents=True, exist_ok=True)
    tree = Tree(args, logs)
    tree.jobs.extend(("root", seed) for seed in args.seeds)
    threads = [threading.Thread(target=tree.work, args=(lane,)) for lane in args.lanes]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    say(f"all runs ended: {len(tree.nodes)} nodes, {len(tree.forked)} disagreements")
    return 0


if __name__ == "__main__":
    sys.exit(main())
