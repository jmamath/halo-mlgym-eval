"""
Collect measured outcomes for all proposals at every decision point of held-out runs (JM-62 step 2).

Each lane is a fixed set of CPUs (default 0-1, 2-3, 4-5, 6-7), and every container of a lane is pinned to its
CPUs. The lanes share one queue of jobs: a free lane takes the next main run if one is waiting, else the next
replay. A main run goes to the end of its budget (`run.py`, three replies per decision point, base model for every
call); when it ends, every proposal it did not pick is queued as a replay from the saved choice checkpoint
(`branch.py --stop_at_score`), so a run's replays spread over all free lanes. A replay stops at its first
successful validation or `--max_replay_steps` steps after the choice; one that stops without a score is recorded
as failed. A run's `outcomes.json` is written once its last replay ends.

Only decision points whose own choice reached a score within `--max_replay_steps` steps after the choice are
replayed: the others can never have all four outcomes measured, by the same rule.

A run can also be given as an existing run directory: then only its missing replays run. Replays that already
finished (a `branches/dNNN-X-replay*` folder with a `branch.json`) are skipped, so the script can be restarted.

    python collect_outcomes.py --host_url https://<job>--8000.hf.jobs/v1 --seeds 201 202 203 204
    python collect_outcomes.py --host_url ... --runs trajectories/<user>/<run>      # finish a run's replays
    python collect_outcomes.py --seeds 201 202 203 204 --dry_run                       # print the commands only

Each run gets `outcomes.json`: per decision point, the four proposals with their forecasts, measured validation
RMSE (or null) and steps after the choice, and whether all four were measured.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import subprocess
import sys
import threading
from getpass import getuser
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent
PYTHON = sys.executable
TRAJECTORIES = REPO / "trajectories" / getuser()
AGENT_CONFIG = "configs/agents/heldout_jm62.yaml"
PRINT_LOCK = threading.Lock()


def say(message: str) -> None:
    with PRINT_LOCK:
        print(f"{datetime.datetime.now():%H:%M:%S} {message}", flush=True)


def main_run_command(args: argparse.Namespace, seed: int, lane: str, label: str) -> list[str]:
    return [
        PYTHON, "run.py",
        "--container_type", "docker",
        "--image_name", "mlgym-heldout:slim",
        "--model", args.model,
        "--host_url", args.host_url or "",
        "--agent_config_path", AGENT_CONFIG,
        "--max_steps", str(args.max_steps),
        "--per_instance_cost_limit", str(args.budget),
        "--gpus", "-1",
        "--aliases_file", "./dockerfiles/aliases.sh",
        "--num_proposals", "4",
        "--temperature", str(args.temperature),
        "--sampling_seed", str(seed),
        "--container_cpuset", lane,
        "--run_label", label,
        *(["--replay_path", args.replay_path] if args.replay_path else []),
    ]  # fmt: skip


def replay_command(args: argparse.Namespace, run_dir: Path, decision: int, letter: str, lane: str) -> list[str]:
    command = [
        PYTHON, "branch.py", str(run_dir),
        "--decision", str(decision),
        "--choice", letter,
        "--stop_at_score",
        # the injected choice is the first new step
        "--max_new_steps", str(args.max_replay_steps + 1),
        "--cpuset", lane,
    ]  # fmt: skip
    if args.host_url:
        command += ["--host_url", args.host_url]
    if args.branch_replay_path:
        command += ["--model_name", "replay", "--replay_path", args.branch_replay_path]
    return command


def decisions(run_dir: Path) -> list[dict[str, Any]]:
    data = json.loads((run_dir / "forecasts" / "decisions.json").read_text())
    return [r for r in data["records"] if r.get("decision") is not None]


def steps_to_score(record: dict[str, Any]) -> int | None:
    """Steps from the choice to the first successful validation, or None without a score."""
    outcome = record["outcome"]
    return outcome["step"] - record["step"] if outcome.get("type") == "scored" else None


def finished_replay(run_dir: Path, decision: int, letter: str) -> Path | None:
    for branch in sorted((run_dir / "branches").glob(f"d{decision:03d}-{letter}-replay*")):
        if (branch / "branch.json").exists():
            return branch
    return None


def pending_replays(run_dir: Path, max_steps: int) -> list[tuple[int, str]]:
    pending = []
    for record in decisions(run_dir):
        steps = steps_to_score(record)
        if steps is None or steps > max_steps:
            continue
        for proposal in record["proposals"]:
            letter = proposal["id"]
            if letter != record["choice"] and finished_replay(run_dir, record["decision"], letter) is None:
                pending.append((record["decision"], letter))
    return pending


def replay_outcome(branch: Path, choice_step: int) -> dict[str, Any]:
    data = json.loads((branch / "forecasts" / "decisions.json").read_text())
    record = next(iter(r for r in data["records"] if r.get("decision") is not None), None)
    if record is not None and record["outcome"]["type"] == "scored":
        return {"rmse": record["outcome"]["rmse"], "steps_after_choice": record["outcome"]["step"] - choice_step}
    meta = json.loads((branch / "branch.json").read_text())
    return {"rmse": None, "steps_after_choice": meta["result"]["steps_used"] - choice_step, "branch_failed": True}


def write_outcomes(run_dir: Path, max_steps: int) -> dict[str, Any]:
    """Collect each decision point's four outcomes into `<run>/outcomes.json` and return a summary."""
    points = []
    for record in decisions(run_dir):
        steps = steps_to_score(record)
        proposals = []
        for proposal in record["proposals"]:
            entry: dict[str, Any] = {k: proposal[k] for k in ("id", "text", "forecast_rmse")}
            if proposal["id"] == record["choice"]:
                ok = steps is not None and steps <= max_steps
                entry |= {
                    "chosen": True,
                    "rmse": record["outcome"]["rmse"] if ok else None,
                    "steps_after_choice": steps,
                }
            else:
                branch = finished_replay(run_dir, record["decision"], proposal["id"])
                entry |= {"chosen": False, "rmse": None, "steps_after_choice": None, "replayed": branch is not None}
                if branch is not None:
                    entry |= replay_outcome(branch, record["step"]) | {"branch": str(branch.relative_to(run_dir))}
            proposals.append(entry)
        points.append(
            {
                "decision": record["decision"],
                "choice_step": record["step"],
                "choice": record["choice"],
                "complete": all(p["rmse"] is not None for p in proposals),
                "proposals": proposals,
            }
        )
    replayed = [p for point in points for p in point["proposals"] if p.get("replayed")]
    summary = {
        "decision_points": len(points),
        "complete": sum(point["complete"] for point in points),
        "replays": len(replayed),
        "replays_without_score": sum(p["rmse"] is None for p in replayed),
        "max_steps_after_choice": max_steps,
    }
    (run_dir / "outcomes.json").write_text(json.dumps({"summary": summary, "points": points}, indent=2))
    return summary


def run_logged(command: list[str], log: Path, dry_run: bool) -> int:
    if dry_run:
        say("DRY " + " ".join(command))
        return 0
    with log.open("w") as out:
        return subprocess.run(command, cwd=REPO, stdout=out, stderr=subprocess.STDOUT, check=False).returncode


def newest_run(label: str) -> Path | None:
    runs = sorted(TRAJECTORIES.glob(f"*__{label}"))
    return runs[-1] if runs else None


class Scheduler:
    """The shared job queue: main runs first, then replays; a run is summarised when its last replay ends."""

    def __init__(self, args: argparse.Namespace, logs: Path) -> None:
        self.args = args
        self.logs = logs
        self.mains: collections.deque[int] = collections.deque()
        self.replays: collections.deque[tuple[Path, int, str]] = collections.deque()
        self.in_flight = 0
        self.left: dict[Path, int] = {}
        self.info: dict[Path, dict[str, Any]] = {}
        self.report: list[dict[str, Any]] = []
        self.cond = threading.Condition()

    def add_run(self, run_dir: Path, info: dict[str, Any]) -> None:
        """Queue a finished main run's missing replays, or summarise it if none are missing. Holds the lock."""
        if not (run_dir / "forecasts" / "decisions.json").exists():
            say(f"{run_dir} has no decision log; skipped")
            return
        todo = pending_replays(run_dir, self.args.max_replay_steps)
        say(f"{len(todo)} replays queued for {run_dir.name}")
        self.info[run_dir] = info | {"main_done": datetime.datetime.now()}
        self.left[run_dir] = len(todo)
        self.replays.extend((run_dir, decision, letter) for decision, letter in todo)
        if not todo:
            self.finish(run_dir)

    def finish(self, run_dir: Path) -> None:
        info = self.info.pop(run_dir)
        summary = write_outcomes(run_dir, self.args.max_replay_steps)
        summary |= {
            "run": str(run_dir),
            "main_lane": info.get("lane"),
            "main_minutes": info.get("main_minutes"),
            "replay_minutes": round((datetime.datetime.now() - info["main_done"]).total_seconds() / 60, 1),
        }
        say(f"{run_dir.name} done: {json.dumps(summary)}")
        self.report.append(summary)

    def next_job(self) -> int | tuple[Path, int, str] | None:
        with self.cond:
            while not self.mains and not self.replays and self.in_flight:
                self.cond.wait()
            if not self.mains and not self.replays:
                self.cond.notify_all()
                return None
            self.in_flight += 1
            return self.mains.popleft() if self.mains else self.replays.popleft()

    def work(self, lane: str) -> None:
        while (job := self.next_job()) is not None:
            if isinstance(job, int):
                self.main_run(lane, job)
            else:
                self.replay(lane, *job)

    def main_run(self, lane: str, seed: int) -> None:
        label = f"{self.args.label}-s{seed}"
        started = datetime.datetime.now()
        say(f"lane {lane}: main run seed {seed} starts")
        command = main_run_command(self.args, seed, lane, label)
        status = run_logged(command, self.logs / f"{label}.out", self.args.dry_run)
        run_dir = newest_run(label)
        say(f"lane {lane}: main run seed {seed} ended (exit {status}) {run_dir}")
        minutes = round((datetime.datetime.now() - started).total_seconds() / 60, 1)
        with self.cond:
            if run_dir is not None and not self.args.dry_run:
                self.add_run(run_dir, {"lane": lane, "main_minutes": minutes})
            self.in_flight -= 1
            self.cond.notify_all()

    def replay(self, lane: str, run_dir: Path, decision: int, letter: str) -> None:
        command = replay_command(self.args, run_dir, decision, letter, lane)
        log = self.logs / f"{run_dir.name}__d{decision:03d}-{letter}.out"
        status = run_logged(command, log, self.args.dry_run)
        say(f"lane {lane}: replay d{decision:03d}-{letter} of {run_dir.name} ended (exit {status})")
        with self.cond:
            self.left[run_dir] -= 1
            if self.left[run_dir] == 0:
                self.finish(run_dir)
            self.in_flight -= 1
            self.cond.notify_all()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host_url", help="model server, e.g. https://<job>--8000.hf.jobs/v1")
    parser.add_argument("--seeds", type=int, nargs="*", default=[], help="one new main run per sampling seed")
    parser.add_argument("--runs", type=Path, nargs="*", default=[], help="existing runs whose replays to finish")
    parser.add_argument("--lanes", nargs="+", default=["0-1", "2-3", "4-5", "6-7"], help="CPU sets, one per lane")
    parser.add_argument("--label", default="jm62-collect", help="run label prefix; the seed is appended")
    parser.add_argument("--model", default="litellm:hosted_vllm/inkling-2-mini")
    parser.add_argument("--budget", type=float, default=0.06)
    parser.add_argument("--max_steps", type=int, default=100, help="safety cap on main-run steps")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_replay_steps", type=int, default=15, help="steps after the choice")
    parser.add_argument("--replay_path", help="scripted test: replay file for the main runs (with --model replay)")
    parser.add_argument("--branch_replay_path", help="scripted test: replay file for the replays")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    if not args.seeds and not args.runs:
        parser.error("give --seeds, --runs or both")
    if not args.host_url and not args.replay_path and not args.dry_run:
        parser.error("--host_url is required for model runs")

    logs = TRAJECTORIES / f"{args.label}_logs"
    logs.mkdir(parents=True, exist_ok=True)
    scheduler = Scheduler(args, logs)
    with scheduler.cond:
        scheduler.mains.extend(args.seeds)
        for run in args.runs:
            scheduler.add_run(run.resolve(), {})
    threads = [threading.Thread(target=scheduler.work, args=(lane,)) for lane in args.lanes]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    report = scheduler.report
    if report:
        stamp = f"{datetime.datetime.now():%Y-%m-%d_%H%M}"
        (logs / f"report_{stamp}.json").write_text(json.dumps(report, indent=2))
        say(f"report: {logs / f'report_{stamp}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
