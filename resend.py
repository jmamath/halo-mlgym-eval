"""
Check whether the model gives the same reply to the same input.

For each step of a recorded run, rebuild the exact request the agent sent (the stored history up to
that step, filtered by the agent's history processor), send it to the model again, and compare the
new reply with the recorded one.

    python resend.py trajectories/<user>/<run> --host_url https://<job_id>--8000.hf.jobs/v1 --steps 1-10

In runs recorded before malformed replies cost a step, a reply that came after a format-error retry
cannot be rebuilt from the history; use steps before the first format error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from mlgym import CONFIG_DIR
from mlgym.agent.base import AgentConfig
from mlgym.agent.parsing import ParseFunction
from mlgym.backend.base import ModelArguments
from mlgym.backend.utils import get_model
from mlgym.utils.config import load_environment_variables


def parse_steps(text: str) -> list[int]:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def first_difference(a: str, b: str) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))


def main(run_dir: Path, host_url: str, steps: list[int], out: Path | None) -> bool:
    run_args = yaml.safe_load((run_dir / "args.yaml").read_text())
    traj = json.loads(next(run_dir.glob("*.traj")).read_text())
    history = traj["history"]
    assistant_positions = [i for i, item in enumerate(history) if item["role"] == "assistant"]

    agent_config = AgentConfig.load_yaml(CONFIG_DIR / "agents" / Path(run_args["agent"]["agent_config_path"]).name)
    process = agent_config.history_processor
    parser = ParseFunction.get(type(agent_config.output_parser).__name__)

    model_args = ModelArguments.from_dict({**run_args["agent"]["model"], "host_url": host_url})
    model = get_model(model_args)

    results = []
    for step in steps:
        position = assistant_positions[step - 1]
        request = process([item for item in history[:position] if item.get("agent") == history[position]["agent"]])
        recorded = history[position]["content"]
        reply = model.query(request)
        same = reply == recorded
        try:
            same_action = parser(reply, [])[1] == history[position].get("action")
        except Exception:
            same_action = False
        where = None if same else first_difference(reply, recorded)
        results.append({"step": step, "same_reply": same, "same_action": same_action, "first_difference_at": where,
                        "recorded": recorded, "reply": reply})
        detail = "" if same else f" (differs from character {where} of {len(recorded)}; same action: {same_action})"
        print(f"step {step:>2}: {'same' if same else 'DIFFERENT'}{detail}", flush=True)

    matches = sum(r["same_reply"] for r in results)
    print(f"{matches} of {len(results)} replies identical; model spend ${model.stats.total_cost:.6f}")
    if out is not None:
        out.write_text(json.dumps(results, indent=2))
    return matches == len(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--host_url", required=True)
    parser.add_argument("--steps", default="1-10", help="a step or a range, e.g. 3 or 1-10")
    parser.add_argument("--out", type=Path, help="write the replies and comparisons to this JSON file")
    args = parser.parse_args()
    load_environment_variables()
    sys.exit(0 if main(args.run_dir, args.host_url, parse_steps(args.steps), args.out) else 1)
