"""
Export the matched forks of one or more fork trees as Halo DPO pairs.

Each fork in `<root run>/collect/index.json` with status done has two outcomes from the same choice checkpoint: the
recorded choice's run and the alternate choice's branch. Each outcome's model is the version selected by live
validation at the end of its run (an incumbent inherited at the fork included), scored on the reward houses. The
choice whose model has the lower reward RMSE is `chosen`, whichever policy picked it. Reward ties, near ties (a
gap under `--min_gap` RMSE, where the noise of serving could flip the label) and forks without both reward scores
are left out.

The prompt is the recorded choice messages when the prompt and the longer of the two replies fit `--max_length`
tokens under the model's chat template, and the compact prompt of `compact.py` otherwise. A pair that does not fit
even compacted is left out.

    python export.py <root run> [<root run> ...] --tokenizer <tokenizer dir> --out <dir>

`<out>/pairs.jsonl` holds one `{"prompt", "chosen", "rejected", "reasoning_effort"}` object per pair, the format of
Halo's DPO `dataset` setting, whose `reasoning_effort_field: reasoning_effort` renders each prompt at the effort MLGym
requests (`--reasoning_effort`, low as in `mlgym/backend/litellm.py`), so training sees the served template. `<out>/audit.jsonl` holds, line for line, where each pair comes from: root, parent run, branch,
checkpoint, split, both choices with their forecasts, both selected models with their validation and reward
scores, the reward gap, spend, exit status, whether the prompt was compacted, token lengths and the original
prompt. `<out>/excluded.jsonl` lists the done forks left out and why.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from compact import Lengths, compact_messages

SPLIT = Path(__file__).resolve().parent / "data" / "housePriceHeldout" / "private" / "split.json"
COMPLETED = "autosubmission"


def split_id() -> dict[str, Any]:
    split = json.loads(SPLIT.read_text())
    return {
        "split_seed": split["split_seed"],
        "fit_seed": split["fit_seed"],
        "sha256": hashlib.sha256(SPLIT.read_bytes()).hexdigest()[:12],
    }


def side(choice: str, forecast: float, policy: str, outcome: dict[str, Any], run: str) -> dict[str, Any]:
    return {
        "choice": choice,
        "policy": policy,
        "forecast_rmse": forecast,
        "run": run,
        "selected_version": outcome["selected_version"],
        "validation_rmse": outcome["best_validation_rmse"],
        "reward_rmse": outcome["reward"]["rmse"] if outcome.get("reward") else None,
        "total_cost": outcome["total_cost"],
        "steps_used": outcome["steps_used"],
        "exit_status": outcome["exit_status"],
    }


def exclusion(sides: list[dict[str, Any]], min_gap: float) -> str | None:
    if any(s["reward_rmse"] is None for s in sides):
        return "missing reward score"
    if any(not str(s["exit_status"]).startswith(COMPLETED) for s in sides):
        return "run did not end in an autosubmission"
    gap = abs(sides[0]["reward_rmse"] - sides[1]["reward_rmse"])
    if gap == 0:
        return "reward tie"
    if gap < min_gap:
        return f"near tie, reward gap {gap:.1f} under {min_gap:g}"
    return None


def export(
    fork: dict[str, Any],
    trees: Path,
    length: Lengths,
    max_length: int,
    min_gap: float,
    reasoning_effort: str,
    split: dict[str, Any],
) -> dict[str, Any]:
    where = {k: fork[k] for k in ("root", "run", "depth", "decision", "step", "checkpoint", "branch")}
    if fork["alternate_outcome"] is None:
        return {"excluded": "no alternate outcome", **where}
    sides = [
        side(fork["recorded_choice"], fork["recorded_forecast"], "inkling", fork["recorded_outcome"], fork["run"]),
        side(fork["alternate_choice"], fork["alternate_forecast"], "greedy", fork["alternate_outcome"], fork["branch"]),
    ]
    reason = exclusion(sides, min_gap)
    if reason is not None:
        return {"excluded": reason, **where}

    chosen, rejected = sorted(sides, key=lambda s: s["reward_rmse"])
    replies = [f"CHOICE: {chosen['choice']}", f"CHOICE: {rejected['choice']}"]
    checkpoint = json.loads((trees / fork["checkpoint"]).read_text())
    original = checkpoint["messages"]
    prompt, compacted = original, False
    tokens = [length(original, r) for r in replies]
    if max(tokens) > max_length:
        prompt, compacted = compact_messages(checkpoint)
        tokens = [length(prompt, r) for r in replies]
    if max(tokens) > max_length:
        return {"excluded": f"{max(tokens)} tokens even compacted", **where}

    pair = {
        "prompt": prompt,
        "chosen": [{"role": "assistant", "content": replies[0]}],
        "rejected": [{"role": "assistant", "content": replies[1]}],
        "reasoning_effort": reasoning_effort,
    }
    audit = {
        **where,
        "split": split,
        "chosen": chosen,
        "rejected": rejected,
        "reward_gap": rejected["reward_rmse"] - chosen["reward_rmse"],
        "compacted": compacted,
        "tokens": {"chosen": tokens[0], "rejected": tokens[1], "original": length(original, replies[0])},
        "original_prompt": original,
    }
    return {"pair": pair, "audit": audit}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+", type=Path, help="root runs whose collect/index.json to export")
    parser.add_argument("--tokenizer", type=Path, required=True, help="local directory with the model's tokenizer")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--min_gap", type=float, default=25, help="smallest reward RMSE gap kept as a pair")
    parser.add_argument("--reasoning_effort", default="low", help="the effort level MLGym requests from the model")
    args = parser.parse_args()

    length = Lengths(args.tokenizer)
    split = split_id()
    pairs, audits, excluded = [], [], []
    for root in args.roots:
        index = json.loads((root / "collect" / "index.json").read_text())
        for fork in index["forks"]:
            if fork["status"] != "done":
                continue
            result = export(
                fork, root.resolve().parent, length, args.max_length, args.min_gap, args.reasoning_effort, split
            )
            if "excluded" in result:
                excluded.append(result)
            else:
                pairs.append(result["pair"])
                audits.append(result["audit"])

    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("pairs", pairs), ("audit", audits), ("excluded", excluded)):
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    for audit in audits:
        print(
            f"{audit['root'].split('__')[-1]} depth {audit['depth']} d{audit['decision']:03d}: "
            f"chosen {audit['chosen']['choice']} ({audit['chosen']['policy']}) over {audit['rejected']['choice']}, "
            f"reward gap {audit['reward_gap']:.0f}, {max(audit['tokens']['chosen'], audit['tokens']['rejected'])} "
            f"tokens{' compacted' if audit['compacted'] else ''}"
        )
    for row in excluded:
        print(f"{row['root'].split('__')[-1]} depth {row['depth']} d{row['decision']:03d}: excluded, {row['excluded']}")
    by_root = Counter(a["root"].split("__")[-1] for a in audits)
    by_depth = Counter(a["depth"] for a in audits)
    print(
        f"{len(pairs)} pairs ({dict(by_root)}; by depth {dict(by_depth)}), {len(excluded)} excluded, "
        f"{sum(a['compacted'] for a in audits)} compacted -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
