"""
Build the JM-62 SFT forecaster dataset from collected runs (`collect_outcomes.py`).

Each complete decision point (all four proposals measured) becomes training rows whose prompt is the forecast side
call's prompt, compacted by `compact.py` to the system prompt, the task, a session summary, the decision prompt, the
proposals reply and the forecast prompt, and whose reply is the four measured validation RMSEs:

    FORECAST A: 28538
    ...

Each point gives `--rotations` rows: rotation k puts the proposal at position (i + k) mod 4 in position i, relabels
them A-D in the new order, and moves each measured RMSE with its proposal. The forecast prompt names no proposal, so
only the proposals reply and the reply change.

A run resumed from a choice (a `branches/dNNN-X` folder without a suffix, `branch.py` without `--stop_at_score`)
replaces its run from decision NNN on. Points with a measured RMSE above `--max_rmse` are left out: in JM-62 those
were averaging bugs in the agent's code that the proposal text cannot predict.

    python build_forecast_sft.py --seeds 201 202 203 204 205 208 --heldout 206 207 \\
        --tokenizer <Inkling-2-Mini snapshot> --out data/jm62_sft/holdout

`<out>/train.jsonl` holds `{"messages", "reasoning_effort"}` rows for Halo SFT (`conversation_field: messages`,
`train_on_last_assistant_only`). `<out>/heldout.jsonl` holds one row per held-out point with the full forecast
prompt as sent live, the compact prompt, the proposals and their measured RMSEs. `<out>/audit.jsonl` says where each
training row comes from, and `<out>/excluded.jsonl` lists the points left out and why.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from getpass import getuser
from pathlib import Path
from typing import Any

from compact import FORECAST, Lengths, Message, compact_messages

REPO = Path(__file__).resolve().parent
TRAJECTORIES = REPO / "trajectories" / getuser()
LETTERS = "ABCD"
RESUMED = re.compile(r"d(\d{3})-[A-D]$")


def run_parts(seed: int, label: str) -> list[tuple[Path, int | None]]:
    """The folders a seed's decision points come from, each with the first decision it no longer covers."""
    runs = sorted(glob.glob(str(TRAJECTORIES / f"*__{label}-s{seed}")))
    if len(runs) != 1:
        msg = f"Expected one run for seed {seed}, found {len(runs)}."
        raise ValueError(msg)
    run = Path(runs[0])
    resumed = [b for b in sorted((run / "branches").glob("d*")) if RESUMED.fullmatch(b.name)]
    if not resumed:
        return [(run, None)]
    if len(resumed) > 1:
        msg = f"Seed {seed} has more than one resumed branch: {[b.name for b in resumed]}"
        raise ValueError(msg)
    fork = int(RESUMED.fullmatch(resumed[0].name).group(1))  # type: ignore[union-attr]
    return [(run, fork), (resumed[0], None)]


def proposals_reply(texts: list[str]) -> str:
    return "\n".join(f"PROPOSAL {letter}: {text}" for letter, text in zip(LETTERS, texts, strict=True))


def forecast_reply(rmses: list[float]) -> str:
    return "\n".join(f"FORECAST {letter}: {round(rmse)}" for letter, rmse in zip(LETTERS, rmses, strict=True))


def rotate(messages: list[Message], texts: list[str], rmses: list[float], k: int) -> tuple[list[Message], str]:
    order = [(i + k) % 4 for i in range(4)]
    rotated = [dict(m) for m in messages]
    reply = next(i for i in range(len(rotated) - 1, -1, -1) if rotated[i]["role"] == "assistant")
    rotated[reply]["content"] = proposals_reply([texts[i] for i in order])
    return rotated, forecast_reply([rmses[i] for i in order])


def decision_records(folder: Path) -> dict[int, dict[str, Any]]:
    return {
        r["decision"]: r
        for r in json.loads((folder / "forecasts" / "decisions.json").read_text())["records"]
        if r.get("decision") is not None
    }


def points(seed: int, label: str, max_rmse: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """A seed's complete decision points and the ones left out."""
    kept, excluded = [], []
    parts = run_parts(seed, label)
    for folder, upto in parts:
        records = decision_records(folder)
        if folder != parts[0][0]:
            # a resumed branch restores its first decision without that decision's prompts: the run has them
            fork = int(RESUMED.fullmatch(folder.name).group(1))  # type: ignore[union-attr]
            records[fork] = records[fork] | {"forecast_prompt": decision_records(parts[0][0])[fork]["forecast_prompt"]}
        for point in json.loads((folder / "outcomes.json").read_text())["points"]:
            if upto is not None and point["decision"] >= upto:
                continue
            source = {"seed": seed, "folder": str(folder.relative_to(REPO)), "decision": point["decision"]}
            if not point["complete"]:
                excluded.append(source | {"reason": "not all four proposals measured"})
                continue
            rmses = [p["rmse"] for p in point["proposals"]]
            if max(rmses) > max_rmse:
                excluded.append(source | {"reason": f"measured RMSE above {max_rmse:.0f}", "rmses": rmses})
                continue
            record = records[point["decision"]]
            ids = [p["id"] for p in point["proposals"]]
            if ids != list(LETTERS) or [p["id"] for p in record["proposals"]] != ids:
                msg = f"Unexpected proposal ids at {source}: {ids}"
                raise ValueError(msg)
            checkpoint = json.loads((folder / record["choice_state"]).read_text())
            kept.append(
                source
                | {
                    "record": record,
                    "checkpoint": checkpoint,
                    "texts": [p["text"] for p in point["proposals"]],
                    "rmses": rmses,
                    "forecasts": [p["forecast_rmse"] for p in point["proposals"]],
                    "choice": point["choice"],
                }
            )
    return kept, excluded


def compact_forecast_prompt(point: dict[str, Any]) -> list[Message]:
    messages, _ = compact_messages(point["checkpoint"], point["record"]["forecast_prompt"], last=FORECAST)
    original_reply = next(m for m in reversed(messages) if m["role"] == "assistant")["content"].strip()
    if original_reply != proposals_reply(point["texts"]):
        msg = f"The proposals reply at {point['folder']} d{point['decision']} does not match its parsed proposals."
        raise ValueError(msg)
    return messages


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="collection seeds to train on")
    parser.add_argument("--heldout", type=int, nargs="*", default=[], help="collection seeds held out for checking")
    parser.add_argument("--label", default="jm62-collect")
    parser.add_argument("--rotations", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--max_rmse", type=float, default=100_000)
    parser.add_argument("--reasoning_effort", default="low", help="the effort MLGym requests at serving")
    parser.add_argument("--tokenizer", type=Path, help="local Inkling 2 Mini tokenizer, for exact lengths")
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if set(args.seeds) & set(args.heldout):
        parser.error("a seed cannot be both trained on and held out")

    length = Lengths(args.tokenizer)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, audit, excluded, heldout = [], [], [], []
    longest = 0
    for seed in args.seeds:
        kept, left_out = points(seed, args.label, args.max_rmse)
        excluded += left_out
        for point in kept:
            compact = compact_forecast_prompt(point)
            for k in range(args.rotations):
                messages, reply = rotate(compact, point["texts"], point["rmses"], k)
                tokens = length(messages, reply)
                longest = max(longest, tokens)
                if tokens > args.max_length:
                    msg = f"Seed {seed} d{point['decision']} rotation {k}: {tokens} tokens, over {args.max_length}."
                    raise ValueError(msg)
                rows.append(
                    {
                        "messages": [*messages, {"role": "assistant", "content": reply}],
                        "reasoning_effort": args.reasoning_effort,
                    }
                )
                audit.append(
                    {k2: point[k2] for k2 in ("seed", "folder", "decision", "rmses", "forecasts", "choice")}
                    | {"rotation": k, "tokens": tokens, "tokens_exact": length.exact}
                )
    for seed in args.heldout:
        kept, left_out = points(seed, args.label, args.max_rmse)
        excluded += [e | {"heldout": True} for e in left_out]
        for point in kept:
            heldout.append(
                {k2: point[k2] for k2 in ("seed", "folder", "decision", "texts", "rmses", "forecasts", "choice")}
                | {
                    "forecast_prompt": point["record"]["forecast_prompt"],
                    "compact_prompt": compact_forecast_prompt(point),
                    "reasoning_effort": args.reasoning_effort,
                }
            )

    for name, items in (("train", rows), ("audit", audit), ("heldout", heldout), ("excluded", excluded)):
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(item) + "\n" for item in items))
    print(
        f"train: {len(rows)} rows from {len(rows) // args.rotations} points, longest {longest} tokens"
        f"{'' if length.exact else ' (estimated)'}; heldout: {len(heldout)} points; excluded: {len(excluded)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
