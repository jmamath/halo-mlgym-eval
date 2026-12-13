"""
JM-62 step 4: fresh evaluation runs of base Inkling 2 Mini against the GRPO forecaster adapter, main runs only.

Four arms share one model server: `base` (every call from base Mini), `forecast` (the adapter answers the forecast
side call), `forecast_choice` (the adapter answers the forecast and the choice calls) and `noforecast` (base Mini,
with no forecast call: proposals, then the choice, under `configs/agents/heldout_jm62_noforecast.yaml`). Base Mini always writes the
proposals and runs the experiments. Each arm runs the same seeds, with the collection runs' settings (`run.py` as in
`collect_outcomes.py`: $0.06 budget, temperature 0.7, four proposals). Runs share the CPU lanes, each container
pinned to its lane; the run directories are labelled `<label>-<arm>-s<seed>`.

    python eval_runs.py --host_url https://<job>--8000.hf.jobs/v1 --adapter hosted_vllm/grpo-final --seeds 301 302 303
"""

from __future__ import annotations

import argparse
import queue
import subprocess
import sys
import threading
from typing import TYPE_CHECKING

from collect_outcomes import TRAJECTORIES, main_run_command, say

if TYPE_CHECKING:
    from pathlib import Path

ARMS = ("base", "forecast", "forecast_choice", "noforecast")
NO_FORECAST_CONFIG = "configs/agents/heldout_jm62_noforecast.yaml"


def arm_args(arm: str, adapter: str) -> list[str]:
    return {
        "base": [],
        "forecast": ["--forecast_model", adapter],
        "forecast_choice": ["--forecast_model", adapter, "--choice_model", adapter],
        "noforecast": ["--forecast_call", "False"],
    }[arm]


def run_command(args: argparse.Namespace, arm: str, seed: int, lane: str, label: str) -> list[str]:
    command = [*main_run_command(args, seed, lane, label), *arm_args(arm, args.adapter)]
    if arm == "noforecast":
        command[command.index("--agent_config_path") + 1] = NO_FORECAST_CONFIG
    return command


def work(args: argparse.Namespace, lane: str, jobs: queue.Queue, logs_dir: Path, failed: list[str]) -> None:
    while True:
        try:
            arm, seed = jobs.get_nowait()
        except queue.Empty:
            return
        label = f"{args.label}-{arm}-s{seed}"
        command = run_command(args, arm, seed, lane, label)
        say(f"lane {lane}: {label} starts")
        with (logs_dir / f"{label}.out").open("w") as out:
            status = subprocess.call(command, stdout=out, stderr=subprocess.STDOUT)
        say(f"lane {lane}: {label} ended (exit {status})")
        if status != 0:
            failed.append(label)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host_url", required=True)
    parser.add_argument("--adapter", required=True, help="litellm name of the served adapter")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    parser.add_argument("--lanes", nargs="+", default=["0-1", "2-3", "4-5", "6-7"], help="CPU sets, one per lane")
    parser.add_argument("--label", default="jm62-eval")
    parser.add_argument("--model", default="litellm:hosted_vllm/inkling-2-mini")
    parser.add_argument("--budget", type=float, default=0.06)
    parser.add_argument("--max_steps", type=int, default=100, help="safety cap on run steps")
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()
    args.replay_path = None

    logs_dir = TRAJECTORIES / f"{args.label}_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    jobs: queue.Queue = queue.Queue()
    for seed in args.seeds:
        for arm in args.arms:
            jobs.put((arm, seed))
    failed: list[str] = []
    threads = [threading.Thread(target=work, args=(args, lane, jobs, logs_dir, failed)) for lane in args.lanes]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    say("all runs ended")
    if failed:
        say(f"FAILED runs: {sorted(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
