"""
Fork a held-out run at a saved choice and continue it with a given choice.

A choice checkpoint (`<run>/forecasts/choices/dNNN.json`) holds the workspace, history, spend and step count
right before the model chose among its proposals. This script starts a fresh container from the run's
`args.yaml`, restores that state, puts `CHOICE: <letter>` where the model's choice reply would be, charges the
spend the original choice call had, and continues the run as usual until its budget or step cap. Both branches
of a decision therefore start execution with the same remaining budget and steps. Each branch writes its own
folder under `<run>/branches/`, with copies of the versions it inherits, so a branch can be forked again
like a full run.

    python branch.py <run> --decision 1 --choice C --host_url https://<job>--8000.hf.jobs/v1
    python branch.py <run> --decision 1 --choice A --max_new_steps 2 ...   # replay the recorded choice briefly
    python branch.py <run> --decision 1 --choice B --stop_at_score --max_new_steps 15 ...   # JM-62 outcome replay
    python branch.py <run> --decision 3 --shadow ...   # JM-62 disagreement tree: the shadow forecasts and choice

With `--shadow` (runs with `--shadow_forecast_model`), the branch takes the decision's shadow instead: the choice
prompt is rebuilt with the shadow model's forecasts in place of the recorded ones, and the shadow choice is the
injected reply. It is charged the recorded choice's spend, like any branch.

After the run, the branch's steps are compared with the original run for as long as they agree, which checks
the handoff when the recorded choice is replayed.
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Any

import yaml

from mlgym.agent.base import AgentArguments, AgentConfig, BaseAgent
from mlgym.backend.base import ModelArguments
from mlgym.environment.env import EnvironmentArguments, MLGymEnv
from mlgym.environment.tasks import HeldoutCSVSubmissionTasks
from mlgym.environment.utils import copy_anything_to_container
from mlgym.utils.config import load_environment_variables
from mlgym.utils.log import add_file_handler


def read_from_archive(archive: Path, name: str) -> str:
    with tarfile.open(archive) as tar:
        file = tar.extractfile(f"./{name}")
        assert file is not None
        return io.TextIOWrapper(file, encoding="utf-8").read()


def agent_arguments(saved: dict[str, Any]) -> AgentArguments:
    """
    The agent arguments saved in args.yaml. The saved agent config cannot be loaded back (its parsers are not
    serialised), so the config file is loaded and its templates must equal the saved ones.
    """
    saved = dict(saved)
    model = ModelArguments.from_dict(saved.pop("model"))
    saved_config = saved.pop("config")
    config = AgentConfig.load_yaml(saved["agent_config_path"])
    changed = [k for k, v in saved_config.items() if isinstance(v, str) and getattr(config, k, None) != v]
    if changed:
        msg = f"The agent config changed since the run: {', '.join(changed)}"
        raise ValueError(msg)
    return AgentArguments(model=model, config=config, **saved)


def restore_environment(env: MLGymEnv, run_dir: Path, checkpoint: dict[str, Any]) -> None:
    """Workspace files, saved versions (with their test predictions) and step count at the choice."""
    task = env.task
    assert isinstance(task, HeldoutCSVSubmissionTasks)
    assert env.container_obj is not None
    workspace = task.task_workspace
    copy_anything_to_container(
        env.container_obj, env.container_type, str(run_dir / checkpoint["workspace"]), "/tmp/branch.tar.gz"
    )
    env.communicate(
        f"find {workspace} -mindepth 1 -maxdepth 1 ! -name data -exec rm -rf {{}} + && "
        f"tar -xzf /tmp/branch.tar.gz -C {workspace}"
    )
    env.versions = [
        {
            **version,
            "test_predictions": read_from_archive(
                run_dir / "versions" / f"v{version['version']:03d}" / "workspace.tar.gz", task.test_file
            ),
        }
        for version in checkpoint["versions"]
    ]
    env.current_step = checkpoint["budget"]["steps_used"]


def steps_before(run_dir: Path) -> int:
    """Steps taken before a run's trajectory starts: none for a full run, those before the fork for a branch."""
    meta = run_dir / "branch.json"
    return json.loads(meta.read_text())["choice_step"] - 1 if meta.exists() else 0


def take_shadow(checkpoint: dict[str, Any]) -> dict[str, Any] | None:
    """The checkpoint's shadow, with its forecasts put in place of the recorded ones; None without a shadow choice."""
    shadow = checkpoint.get("shadow")
    if not shadow or shadow.get("choice") is None:
        return None
    forecast = checkpoint["forecasts"]["forecast"]
    forecast["proposals"] = shadow["proposals"]
    forecast["response"] = shadow["forecast_response"]
    return shadow


def compare_with_original(run_dir: Path, branch_dir: Path, first_index: int) -> dict[str, Any]:
    """Count the history messages from `first_index` on that equal the original run's, up to the first difference."""
    original = json.loads((run_dir / "housePriceHeldout.traj").read_text())["history"]
    branch = json.loads((branch_dir / "housePriceHeldout.traj").read_text())["history"]
    same = 0
    for ours, theirs in zip(branch[first_index:], original[first_index:], strict=False):
        if ours["role"] != theirs["role"] or ours["content"] != theirs["content"]:
            return {"same_messages": same, "first_difference": {"role": ours["role"], "index": first_index + same}}
        same += 1
    return {"same_messages": same, "first_difference": None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--decision", type=int, required=True)
    parser.add_argument("--choice", help="proposal letter to inject as the choice reply")
    parser.add_argument("--shadow", action="store_true", help="take the decision's shadow forecasts and choice")
    parser.add_argument("--host_url", help="model server; defaults to the one in the run's args.yaml")
    parser.add_argument("--model_name", help="override the model, e.g. replay for a scripted test")
    parser.add_argument("--replay_path", help="replay file, with --model_name replay")
    parser.add_argument("--max_new_steps", type=int, help="stop after this many steps, without final scoring")
    parser.add_argument(
        "--stop_at_score", action="store_true", help="stop at the first successful validation, without final scoring"
    )
    parser.add_argument("--cpuset", help="CPUs the container may use, e.g. 0-1; defaults to the run's setting")
    args = parser.parse_args()
    if (args.choice is None) == (not args.shadow):
        parser.error("give exactly one of --choice and --shadow")
    load_environment_variables()

    run_dir: Path = args.run_dir
    checkpoint_path = run_dir / "forecasts" / "choices" / f"d{args.decision:03d}.json"
    checkpoint = json.loads(checkpoint_path.read_text())
    decisions_log = json.loads((run_dir / "forecasts" / "decisions.json").read_text())
    record = next(
        r for r in [*decisions_log["records"], decisions_log.get("open") or {}] if r.get("decision") == args.decision
    )
    choice_step = next(s for s in record["steps"] if s.get("kind") == "choice")
    shadow = take_shadow(checkpoint) if args.shadow else None
    if args.shadow and shadow is None:
        print(f"Decision {args.decision} has no shadow choice")
        return 1
    choice = (shadow["choice"] if shadow else args.choice).upper()
    if choice not in {p["id"] for p in record["proposals"]}:
        print(f"{choice} is not one of the proposals {[p['id'] for p in record['proposals']]}")
        return 1
    reply = f"CHOICE: {choice}"
    trajectory = json.loads((run_dir / "housePriceHeldout.traj").read_text())["trajectory"]
    observation = trajectory[checkpoint["step"] - 2 - steps_before(run_dir)]["observation"]

    run_args = yaml.safe_load((run_dir / "args.yaml").read_text())
    model = run_args["agent"]["model"]
    for key in ("host_url", "model_name", "replay_path"):
        if getattr(args, key):
            model[key] = getattr(args, key)
    if args.cpuset:
        run_args["environment"]["container_cpuset"] = args.cpuset

    started = datetime.datetime.now()
    name = f"d{args.decision:03d}-{choice}" + (
        "-shadow" if args.shadow else "-replay" if args.stop_at_score else "-check" if args.max_new_steps else ""
    )
    branch_dir = run_dir / "branches" / name
    n = 2
    while branch_dir.exists():
        branch_dir = branch_dir.with_name(f"{name}-{n}")
        n += 1
    branch_dir.mkdir(parents=True)
    for version in checkpoint["versions"]:
        name_v = f"v{version['version']:03d}"
        shutil.copytree(run_dir / "versions" / name_v, branch_dir / "versions" / name_v)
    agent = BaseAgent("primary_0", agent_arguments(run_args["agent"]))
    add_file_handler(
        branch_dir / f"run-{started:%y%m%d%H%M%S}.log",
        ["branch", "MLGym", agent.name, "api_models", "env_utils", "MLGymEnv"],
    )
    (branch_dir / "args.yaml").write_text(yaml.safe_dump(run_args, sort_keys=False))
    meta: dict[str, Any] = {
        "source_run": str(run_dir),
        "decision": args.decision,
        "checkpoint": str(checkpoint_path),
        "choice_step": checkpoint["step"],
        "recorded_choice": record["choice"],
        "injected_reply": reply,
        "charged_spend": choice_step["spend"],
        "proposals": record["proposals"],
        "started": started.isoformat(timespec="seconds"),
        "max_new_steps": args.max_new_steps,
        "stop_at_score": args.stop_at_score,
        "shadow": shadow,
    }

    # written again at the end; a branch forked from this one while it still runs reads its choice step here
    (branch_dir / "branch.json").write_text(json.dumps(meta, indent=2))
    env = MLGymEnv(EnvironmentArguments.from_dict(run_args["environment"]), devices=["cpu_0"])
    try:
        env.versions_dir = branch_dir / "versions"
        env.reset()
        restore_environment(env, run_dir, checkpoint)
        meta["handoff"] = agent.resume_at_choice(
            env,
            checkpoint,
            observation,
            reply,
            choice_step["spend"],
            traj_dir=branch_dir,
            max_new_steps=args.max_new_steps,
            stop_at_score=args.stop_at_score,
        )
    finally:
        env.close()

    decisions = json.loads((branch_dir / "forecasts" / "decisions.json").read_text())
    scored = [v["validation"]["rmse"] for v in env.versions]
    meta["result"] = {
        "best_validation_rmse": min(scored) if scored else None,
        "inherited_versions": len(checkpoint["versions"]),
        "new_versions": len(env.versions) - len(checkpoint["versions"]),
        "spend_after_choice": decisions.get("spend_check", {}).get("logged"),
        "total_cost": agent.model.stats.total_cost,
        "steps_used": env.current_step,
        "exit_status": agent.info.get("exit_status"),
    }
    if (branch_dir / "results.json").exists():
        meta["result"]["final"] = json.loads((branch_dir / "results.json").read_text())
    meta["matches_original"] = compare_with_original(run_dir, branch_dir, len(checkpoint["history"]) - 1)
    (branch_dir / "branch.json").write_text(json.dumps(meta, indent=2))
    shutil.copy(checkpoint_path, branch_dir / "source_checkpoint.json")
    print(json.dumps({k: meta[k] for k in ("handoff", "result", "matches_original")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
