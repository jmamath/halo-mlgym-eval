"""Check the GRPO training groups against the test labels and the evaluation runs.

1. Test labels: does any prompt or completion mention the private answer files, or a test-house price that no
   training or validation house has?
2. Evaluation runs: for each decision point of the evaluation and tree runs, how close are its four proposals to
   the closest training decision point? Closeness is the Jaccard similarity of their word 5-gram sets; 1 means the
   same text. A proposal string that appears verbatim in training is counted too.

    python jm62/check_overlap.py [--out jm62/overlap.json]
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import statistics
from getpass import getuser
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
TRAJ = REPO / "trajectories" / getuser()
GROUPS = [REPO / "data/jm62_grpo/round1/groups.jsonl", REPO / "data/jm62_grpo/final_extra/groups.jsonl"]
TRAIN_FILE = REPO / "data/jm62_grpo/final/train/train.jsonl"
TASK = REPO / "data/housePriceHeldout"
EVAL_LABELS = ("jm62-eval-", "jm62-tree-s")
PROPOSAL = re.compile(r"^PROPOSAL ([A-D]):\s*(.*?)(?=^PROPOSAL [A-D]:|\Z)", re.M | re.S)


def shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + n]) for i in range(max(len(words) - n + 1, 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def proposals_of(text: str) -> list[str]:
    return [" ".join(m.group(2).split()) for m in PROPOSAL.finditer(text)]


def training_points() -> list[dict]:
    points = []
    for path in GROUPS:
        for line in path.read_text().splitlines():
            g = json.loads(line)
            if g["rotation"] != 0:
                continue
            reply = next(m["content"] for m in g["prompt"] if m["role"] == "assistant")
            points.append({"id": f"s{g['seed']}-d{g['decision']}", "proposals": proposals_of(reply)})
    return points


def eval_points() -> list[dict]:
    points = []
    for path in sorted(TRAJ.glob("*/**/forecasts/decisions.json")):
        run = path.parent.parent.relative_to(TRAJ).as_posix()
        if not any(label in run for label in EVAL_LABELS):
            continue
        for r in json.loads(path.read_text())["records"]:
            reply = r.get("proposal_response") or ""
            if isinstance(reply, str) and reply.startswith("["):
                reply = ast.literal_eval(reply)
            proposals = proposals_of(reply) if isinstance(reply, str) else []
            if proposals:
                points.append({"id": f"{run}#d{r['decision']}", "decision": int(r["decision"]), "proposals": proposals})
    return points


def label_check() -> dict:
    texts = []
    for line in TRAIN_FILE.read_text().splitlines():
        g = json.loads(line)
        texts += [m["content"] for m in g["prompt"]]
        texts += [m.get("content", "") + m.get("reasoning_content", "") for c in g["completions"] for m in c]
    blob = "\n".join(texts)
    answers = pd.read_csv(TASK / "private/answer.csv")
    seen = set(pd.read_csv(TASK / "data/train.csv")["SalePrice"]) | set(
        pd.read_csv(TASK / "private/validation_answer.csv")["SalePrice"]
    )
    only_test = sorted(set(answers["SalePrice"]) - seen)
    numbers = set(re.findall(r"(?<![\d.])\d{5,6}(?![\d.])", blob.replace(",", "")))
    hits = [p for p in only_test if str(p) in numbers]
    return {
        "mentions_answer_files": sorted({w for w in ("answer.csv", "validation_answer.csv", "private/") if w in blob}),
        "test_only_prices": len(only_test),
        "test_only_prices_found": hits,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO / "jm62" / "overlap.json")
    args = parser.parse_args()

    train = training_points()
    train_sh = [shingles(" ".join(p["proposals"])) for p in train]
    train_strings = {s for p in train for s in p["proposals"]}
    rows = []
    for p in eval_points():
        sh = shingles(" ".join(p["proposals"]))
        sims = [jaccard(sh, t) for t in train_sh]
        best = max(range(len(train)), key=sims.__getitem__)
        rows.append(
            {
                "eval_point": p["id"],
                "decision": p["decision"],
                "closest_training_point": train[best]["id"],
                "similarity": round(sims[best], 3),
                "verbatim_proposals": sum(s in train_strings for s in p["proposals"]),
            }
        )
    sims = [r["similarity"] for r in rows]
    first = [r["similarity"] for r in rows if r["decision"] == 1]
    within = [jaccard(train_sh[i], train_sh[j]) for i in range(len(train)) for j in range(i + 1, len(train))]
    result = {
        "training_points": len(train),
        "eval_points": len(rows),
        "test_labels": label_check(),
        "eval_vs_training": {
            "median_similarity": round(statistics.median(sims), 3),
            "max_similarity": max(sims),
            "points_above_0.5": sum(s > 0.5 for s in sims),
            "points_above_0.8": sum(s > 0.8 for s in sims),
            "first_decision_median": round(statistics.median(first), 3) if first else None,
            "verbatim_proposals": sum(r["verbatim_proposals"] for r in rows),
        },
        "training_pairs": {
            "median_similarity": round(statistics.median(within), 3),
            "max_similarity": round(max(within), 3),
            "pairs_above_0.8": sum(s > 0.8 for s in within),
        },
        "points": sorted(rows, key=lambda r: -r["similarity"]),
    }
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "points"}, indent=1))
    for r in result["points"][:8]:
        print(r)


if __name__ == "__main__":
    main()
