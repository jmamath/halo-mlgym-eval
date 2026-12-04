"""
Restore a saved version of a held-out run in a fresh container and re-score it.

A version folder (`trajectories/<user>/<run>/versions/vNNN/`) holds the workspace tarball, `meta.json`
with the validation score, and `state.json` with the history the model had seen, the observation it
would see next, and the budget used so far. This script starts a new container from the run's
`args.yaml`, unpacks the workspace over a fresh task setup, reruns the validation command, and checks
that the validation RMSE and both prediction files match the saved ones exactly.

    python restore.py trajectories/<user>/<run>/versions/v003
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import yaml

from mlgym.environment.env import EnvironmentArguments, MLGymEnv
from mlgym.environment.tasks import HeldoutCSVSubmissionTasks
from mlgym.environment.utils import copy_anything_to_container
from mlgym.utils.config import load_environment_variables


def saved_sha256(archive: Path, name: str) -> str:
    with tarfile.open(archive) as tar:
        file = tar.extractfile(f"./{name}")
        assert file is not None
        return hashlib.sha256(file.read()).hexdigest()


def check_state(version_dir: Path, meta: dict) -> list[str]:
    state = json.loads((version_dir / "state.json").read_text())
    history, budget = state["history"], state["budget"]
    problems = []
    if budget["steps_used"] != meta["step"]:
        problems.append(f"state step {budget['steps_used']} != version step {meta['step']}")
    last_action = next((item.get("action") for item in reversed(history) if item["role"] == "assistant"), None)
    if last_action is None or "validate" not in last_action:
        problems.append(f"last action in the history is {last_action!r}, not validate")
    if f"Saved as version {meta['version']}." not in (state["next_observation"] or ""):
        problems.append("next observation does not report this version")
    stats = budget["model_stats"]
    print(
        f"state: {len(history)} history items; step {budget['steps_used']} of {budget['max_steps']}; "
        f"${stats['total_cost']:.6f} of ${budget['per_instance_cost_limit']:.2f} spent in {stats['api_calls']} calls"
    )
    return problems


def restore(version_dir: Path) -> bool:
    run_dir = version_dir.parents[1]
    meta = json.loads((version_dir / "meta.json").read_text())
    archive = version_dir / "workspace.tar.gz"
    problems = check_state(version_dir, meta)

    run_args = yaml.safe_load((run_dir / "args.yaml").read_text())
    env = MLGymEnv(EnvironmentArguments.from_dict(run_args["environment"]), devices=["cpu_0"])
    try:
        env.reset()
        task = env.task
        assert isinstance(task, HeldoutCSVSubmissionTasks)
        assert env.container_obj is not None
        workspace = task.task_workspace
        copy_anything_to_container(env.container_obj, env.container_type, str(archive), "/tmp/restore.tar.gz")
        env.communicate(
            f"find {workspace} -mindepth 1 -maxdepth 1 ! -name data -exec rm -rf {{}} + && "
            f"tar -xzf /tmp/restore.tar.gz -C {workspace}"
        )
        if task.command != meta["command"]:
            problems.append(f"validation command differs: {task.command!r} != {meta['command']!r}")
        metrics, _ = task.evaluate()
        print(f"saved validation:    {meta['validation']}")
        print(f"restored validation: {metrics}")
        if metrics != meta["validation"]:
            problems.append("validation score differs")
        for name in (task.validation_file, task.test_file):
            restored = env.communicate(f"sha256sum {workspace}/{name}").split()[0]
            if restored != saved_sha256(archive, name):
                problems.append(f"{name} differs from the saved one")
    finally:
        env.close()

    for problem in problems:
        print(f"MISMATCH: {problem}")
    print("exact match" if not problems else "restore failed")
    return not problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version_dir", type=Path)
    load_environment_variables()
    sys.exit(0 if restore(parser.parse_args().version_dir) else 1)
