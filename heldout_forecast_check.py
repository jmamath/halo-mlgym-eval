"""
JM-62 held-out check of forecaster adapters: do they forecast and rank the measured validation RMSEs better than base Inkling?

For every held-out decision point in `<dataset>/heldout.jsonl` (`build_forecast_sft.py`), each model gets the forecast
prompt twice, as sent live (`forecast_prompt`) and compacted as in training (`compact_prompt`), with the request
settings MLGym uses for Inkling 2 Mini: by default one reply at temperature 0, else `--n` replies at `--temperature`
(seeded per point, the same seeds for every model). Replies are read with MLGym's own forecast parser. The summary
gives, per model and prompt, over the replies every model gave in a valid format: the mean and median absolute
error of the four forecasts against the measured RMSEs, the pairwise accuracy of the order they imply (JM-62's keep
rule) and how often the lowest forecast is the measured best; and how many replies were invalid.

    python heldout_forecast_check.py --host_url https://<job>--8000.hf.jobs/v1 --dataset data/jm62_sft/holdout \\
        --models inkling-2-mini inkling-2-mini-forecast-ep1 inkling-2-mini-forecast-ep2 inkling-2-mini-forecast-ep3 \\
        --out trajectories/macbook/jm62_sft/heldout_check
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

from forecast_ranking import pairwise_accuracy, picks_best
from mlgym.agent.forecasts import FormatError, parse_forecast_only
from mlgym.backend.litellm import SELF_SERVED_REQUEST_DEFAULTS

PROMPTS = ("forecast_prompt", "compact_prompt")


def ask(args: argparse.Namespace, model: str, index: int, point: dict[str, Any], prompt: str) -> list[dict[str, Any]]:
    response = litellm.completion(
        model=f"hosted_vllm/{model}",
        messages=point[prompt],
        temperature=args.temperature,
        n=args.n,
        seed=index,
        api_base=args.host_url,
        **SELF_SERVED_REQUEST_DEFAULTS["inkling-2-mini"],
    )
    return [entry(model, point, prompt, k, choice.message.content or "") for k, choice in enumerate(response.choices)]


def entry(model: str, point: dict[str, Any], prompt: str, sample: int, reply: str) -> dict[str, Any]:
    base: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "seed": point["seed"],
        "decision": point["decision"],
        "sample": sample,
        "reply": reply,
        "measured": point["rmses"],
    }
    proposals = [{"id": letter} for letter in "ABCD"]
    try:
        forecasts = [p["forecast_rmse"] for p in parse_forecast_only(reply, proposals)]
    except FormatError as error:
        return base | {"forecasts": None, "format_error": str(error)}
    return base | {
        "forecasts": forecasts,
        "errors": [abs(f - m) for f, m in zip(forecasts, point["rmses"], strict=True)],
    }


def key(reply: dict[str, Any]) -> tuple[int, int, int]:
    return reply["seed"], reply["decision"], reply.get("sample", 0)


def summarise(results: list[dict[str, Any]], models: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for prompt in PROMPTS:
        rows = [r for r in results if r["prompt"] == prompt]
        valid = {key(r) for r in rows if r["forecasts"] is not None}
        for model in models:
            valid &= {key(r) for r in rows if r["model"] == model and r["forecasts"] is not None}
        for model in models:
            mine = [r for r in rows if r["model"] == model]
            compared = [r for r in mine if key(r) in valid]
            errors = [e for r in compared for e in r["errors"]]
            summary[f"{model} | {prompt}"] = {
                "replies_compared": len(valid),
                "invalid_replies": sum(r["forecasts"] is None for r in mine),
                "mean_abs_error": round(statistics.mean(errors)) if errors else None,
                "median_abs_error": round(statistics.median(errors)) if errors else None,
                "pairwise_accuracy": (
                    round(statistics.mean(pairwise_accuracy(r["forecasts"], r["measured"]) for r in compared), 3)
                    if compared
                    else None
                ),
                "picks_best": (
                    round(statistics.mean(picks_best(r["forecasts"], r["measured"]) for r in compared), 3)
                    if compared
                    else None
                ),
            }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host_url", required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="folder holding heldout.jsonl")
    parser.add_argument("--models", nargs="+", required=True, help="served model names, the base first")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--n", type=int, default=1, help="replies per point and prompt")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    points = [json.loads(line) for line in (args.dataset / "heldout.jsonl").read_text().splitlines()]
    jobs = [(model, i, point, prompt) for model in args.models for prompt in PROMPTS for i, point in enumerate(points)]
    with ThreadPoolExecutor(args.workers) as pool:
        results = [r for replies in pool.map(lambda job: ask(args, *job), jobs) for r in replies]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    summary = summarise(results, args.models)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    for key, value in summary.items():
        print(key, value)
    return 0


if __name__ == "__main__":
    sys.exit(main())
