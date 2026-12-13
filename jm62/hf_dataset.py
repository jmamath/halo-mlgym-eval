"""The JM-62 forecaster dataset for Hugging Face: pack it from the local data, or unpack it for the GRPO sampler.

    python jm62/hf_dataset.py pack [--out build/jm62_dataset]
    python jm62/hf_dataset.py unpack <dataset>/decision_points.jsonl --seeds 201 202 203 204 205 208 --out <dir>

`pack` writes
- `decision_points.jsonl`: the 58 decision points, one row each: the compact forecast prompt, the four proposals and
  their measured validation RMSEs, and the forecasts and choice of the collection run;
- `train.jsonl`: the 116 offline GRPO groups the final adapter trained on, as Halo read them;
- `README.md`: the dataset card, from `jm62/dataset_card.md`.
It checks that unpacking the decision points gives back the sampler inputs the groups came from, and that every
group's prompt is one of those rows.

`unpack` writes `train.jsonl` and `audit.jsonl`, the input of `sample_forecast_grpo.py --train <dir>`: four rows per
decision point, one per rotation of its proposals (`build_forecast_sft.rotate`).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from build_forecast_sft import rotate  # noqa: E402

# Sampler inputs (`build_forecast_sft.py`) and the groups sampled from them, in training order.
SOURCES = [
    (REPO / "data/jm62_sft/holdout", REPO / "data/jm62_grpo/round1/groups.jsonl"),
    (REPO / "data/jm62_sft/seeds_206_207", REPO / "data/jm62_grpo/final_extra/groups.jsonl"),
]
TRAIN = REPO / "data/jm62_grpo/final/train/train.jsonl"
CARD = REPO / "jm62/dataset_card.md"
PROPOSAL = re.compile(r"^PROPOSAL [A-D]: (.*)$", re.M)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(item) + "\n" for item in items))


def points_of(folder: Path) -> list[dict[str, Any]]:
    points = []
    for row, src in zip(read_jsonl(folder / "train.jsonl"), read_jsonl(folder / "audit.jsonl"), strict=True):
        if src["rotation"] != 0:
            continue
        prompt = row["messages"][:-1]
        reply = next(m for m in reversed(prompt) if m["role"] == "assistant")["content"]
        points.append(
            {
                "seed": src["seed"],
                "decision": src["decision"],
                "prompt": prompt,
                "proposals": PROPOSAL.findall(reply),
                "measured_rmse": src["rmses"],
                "collection_forecasts": src["forecasts"],
                "collection_choice": src["choice"],
                "reasoning_effort": row["reasoning_effort"],
            }
        )
    return points


def unpack(points: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows, audit = [], []
    for p in points:
        for k in range(4):
            messages, reply = rotate(p["prompt"], p["proposals"], p["measured_rmse"], k)
            rows.append(
                {
                    "messages": [*messages, {"role": "assistant", "content": reply}],
                    "reasoning_effort": p["reasoning_effort"],
                }
            )
            audit.append(
                {
                    "seed": p["seed"],
                    "decision": p["decision"],
                    "rmses": p["measured_rmse"],
                    "forecasts": p["collection_forecasts"],
                    "choice": p["collection_choice"],
                    "rotation": k,
                }
            )
    return rows, audit


def pack(out: Path) -> None:
    points: list[dict[str, Any]] = []
    for folder, groups_path in SOURCES:
        mine = points_of(folder)
        rows, audit = unpack(mine)
        if rows != read_jsonl(folder / "train.jsonl"):
            raise SystemExit(f"Unpacking the points of {folder.name} does not give back its train.jsonl.")
        kept = ("seed", "decision", "rmses", "forecasts", "choice", "rotation")
        if audit != [{k: a[k] for k in kept} for a in read_jsonl(folder / "audit.jsonl")]:
            raise SystemExit(f"Unpacking the points of {folder.name} does not give back its audit.jsonl.")
        prompts = {
            (a["seed"], a["decision"], a["rotation"]): r["messages"][:-1] for r, a in zip(rows, audit, strict=True)
        }
        for g in read_jsonl(groups_path):
            if prompts.get((int(g["seed"]), int(g["decision"]), int(g["rotation"]))) != g["prompt"]:
                raise SystemExit(f"A group of {groups_path} has a prompt no decision point gives.")
        points += mine
    groups = [g for _, path in SOURCES for g in read_jsonl(path)]
    train = read_jsonl(TRAIN)
    train_keys = ("prompt", "completions", "rewards", "reasoning_effort")
    if train != [{k: g[k] for k in train_keys} for g in groups]:
        raise SystemExit("The training file is not the groups in order.")

    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "decision_points.jsonl", sorted(points, key=lambda p: (p["seed"], p["decision"])))
    shutil.copyfile(TRAIN, out / "train.jsonl")
    shutil.copyfile(CARD, out / "README.md")
    print(
        f"{out}: {len(points)} decision points, {len(train)} groups, {sum(len(g['completions']) for g in train)} completions"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--out", type=Path, default=REPO / "build" / "jm62_dataset")
    u = sub.add_parser("unpack")
    u.add_argument("points", type=Path)
    u.add_argument("--seeds", type=int, nargs="+", required=True, help="collection seeds to unpack, in this order")
    u.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.out)
        return
    points = read_jsonl(args.points)
    chosen = [p for s in args.seeds for p in points if p["seed"] == s]
    rows, audit = unpack(chosen)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "train.jsonl", rows)
    write_jsonl(args.out / "audit.jsonl", audit)
    print(f"{args.out}: {len(rows)} rows from {len(chosen)} decision points")


if __name__ == "__main__":
    main()
