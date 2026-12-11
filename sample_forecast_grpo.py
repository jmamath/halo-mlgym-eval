"""
JM-62 offline GRPO data: sample forecast replies from a served model and score how well each ranks the proposals.

Each row of `<train>/train.jsonl` (`build_forecast_sft.py`) is one decision point in one rotation of its proposals:
a compact forecast prompt and, as its last turn, the measured RMSEs in that order. For the rotations chosen, this asks
the served model the prompt `--n` times at `--temperature` with MLGym's request settings, and scores each reply by
`pairwise_accuracy` against the measured RMSEs; a reply MLGym's parser rejects scores 0. Rows go to
`<out>/groups.jsonl` in Halo's offline GRPO format (`prompt`, `completions`, `rewards`, plus `reasoning_effort` and
where the row came from), and the four training columns alone to `<out>/train/train.jsonl`, the folder a training
job mounts. Each completion keeps the reply's reasoning, so it trains on what was sampled.

    python sample_forecast_grpo.py --host_url https://<job>--8000.hf.jobs/v1 --model inkling-2-mini \\
        --train data/jm62_sft/holdout --rotations 0 2 --out data/jm62_grpo/round1
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import litellm

from forecast_ranking import pairwise_accuracy
from mlgym.agent.forecasts import FormatError, parse_forecast_only
from mlgym.backend.litellm import SELF_SERVED_REQUEST_DEFAULTS

PROPOSALS = [{"id": letter} for letter in "ABCD"]


def forecasts_of(reply: str) -> list[float] | None:
    try:
        return [p["forecast_rmse"] for p in parse_forecast_only(reply, PROPOSALS)]
    except FormatError:
        return None


def sample(args: argparse.Namespace, index: int, row: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    prompt, target = row["messages"][:-1], row["messages"][-1]["content"]
    measured = forecasts_of(target)
    if measured is None:
        msg = f"Row {index} has no measured RMSEs in its last turn."
        raise ValueError(msg)
    response = litellm.completion(
        model=f"hosted_vllm/{args.model}",
        messages=prompt,
        temperature=args.temperature,
        n=args.n,
        seed=args.seed * 1000 + index,
        api_base=args.host_url,
        **SELF_SERVED_REQUEST_DEFAULTS["inkling-2-mini"],
    )
    completions, rewards, replies = [], [], []
    for choice in response.choices:
        reply = choice.message.content or ""
        reasoning = getattr(choice.message, "reasoning_content", None) or ""
        forecasts = forecasts_of(reply)
        message = {"role": "assistant", "content": reply}
        if reasoning:
            message["reasoning_content"] = reasoning
        completions.append([message])
        rewards.append(0.0 if forecasts is None else pairwise_accuracy(forecasts, measured))
        replies.append({"forecasts": forecasts, "reasoning_chars": len(reasoning), "finish": choice.finish_reason})
    if len(completions) != args.n:
        msg = f"Row {index}: asked for {args.n} replies, got {len(completions)}."
        raise ValueError(msg)
    return {
        "prompt": prompt,
        "completions": completions,
        "rewards": rewards,
        "reasoning_effort": row["reasoning_effort"],
        "seed": source["seed"],
        "decision": source["decision"],
        "rotation": source["rotation"],
        "measured": measured,
        "replies": replies,
    }


def summarise(groups: list[dict[str, Any]]) -> dict[str, Any]:
    rewards = [r for g in groups for r in g["rewards"]]
    replies = [r for g in groups for r in g["replies"]]
    return {
        "groups": len(groups),
        "completions": len(rewards),
        "mean_reward": round(statistics.mean(rewards), 3),
        "invalid_replies": sum(r["forecasts"] is None for r in replies),
        "all_tied_replies": sum(r["forecasts"] is not None and len(set(r["forecasts"])) == 1 for r in replies),
        "groups_all_same_reward": sum(len(set(g["rewards"])) == 1 for g in groups),
        "mean_within_group_spread": round(statistics.mean(max(g["rewards"]) - min(g["rewards"]) for g in groups), 3),
        "replies_with_reasoning": sum(r["reasoning_chars"] > 0 for r in replies),
        "cut_by_length": sum(r["finish"] == "length" for r in replies),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host_url", required=True)
    parser.add_argument("--model", required=True, help="served model name: the base or an adapter")
    parser.add_argument("--train", type=Path, required=True, help="folder holding train.jsonl and audit.jsonl")
    parser.add_argument("--rotations", type=int, nargs="+", default=[0, 1, 2, 3], choices=range(4))
    parser.add_argument("--n", type=int, default=8, help="replies per prompt: the GRPO group size")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0, help="base of the per-request sampling seeds")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in (args.train / "train.jsonl").read_text().splitlines()]
    sources = [json.loads(line) for line in (args.train / "audit.jsonl").read_text().splitlines()]
    pairs = enumerate(zip(rows, sources, strict=True))
    jobs = [(i, row, src) for i, (row, src) in pairs if src["rotation"] in args.rotations]
    with ThreadPoolExecutor(args.workers) as pool:
        groups = list(pool.map(lambda job: sample(args, *job), jobs))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "groups.jsonl").write_text("".join(json.dumps(g) + "\n" for g in groups))
    train_keys = ("prompt", "completions", "rewards", "reasoning_effort")
    (args.out / "train").mkdir(exist_ok=True)
    (args.out / "train" / "train.jsonl").write_text(
        "".join(json.dumps({k: g[k] for k in train_keys}) + "\n" for g in groups)
    )
    summary = {"model": args.model, "rotations": args.rotations, "n": args.n, "temperature": args.temperature}
    summary |= summarise(groups)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
