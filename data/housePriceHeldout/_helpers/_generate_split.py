"""
Split the Kaggle house-price data for the held-out task.

The 1460 labelled rows are split 730 / 365 / 365 (train / validation / test) with seed 42, the split of the
JM-54 and JM-56 runs: two calls to `train_test_split`, first taking out the test rows, then the validation rows.

- validation (365): `validate` scores these, the agent's feedback within a run;
- test (365): kept for the final comparison; not scored during runs.

The agent sees `data/train.csv` with prices and `data/validation.csv` and `data/test.csv` without prices. The
prices and `split.json` (house Ids per partition and the seed) are written to `private/`, which stays on the host
and is read only by the evaluator.

The JM-58 split (730 / 243 / 243 / 244 with a reward partition, seed 5) is in git history at commit 57579ae.
Starter train.py on this split: validation RMSE 42,554.64, test RMSE 34,569.58.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TASK_DIR = Path(__file__).resolve().parents[1]
SOURCE = TASK_DIR.parent / "regressionKaggleHousePrice" / "_helpers" / "train.csv"
SEED = 42
HOLDOUT_ROWS = 365


def split(source: Path, agent_dir: Path, private_dir: Path) -> None:
    df = pd.read_csv(source)
    temp, test = train_test_split(df, test_size=HOLDOUT_ROWS, random_state=SEED)
    fit, validation = train_test_split(temp, test_size=HOLDOUT_ROWS, random_state=SEED)

    agent_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("reward_answer.csv",):
        (private_dir / stale).unlink(missing_ok=True)
    fit.to_csv(agent_dir / "train.csv", index=False)
    validation.drop(columns=["SalePrice"]).to_csv(agent_dir / "validation.csv", index=False)
    test.drop(columns=["SalePrice"]).to_csv(agent_dir / "test.csv", index=False)
    validation[["Id", "SalePrice"]].to_csv(private_dir / "validation_answer.csv", index=False)
    test[["Id", "SalePrice"]].to_csv(private_dir / "answer.csv", index=False)

    parts = {"fit": fit, "validation": validation, "test": test}
    (private_dir / "split.json").write_text(
        json.dumps(
            {
                "source": source.name,
                "seed": SEED,
                "agent_files": {"validation.csv": ["validation"], "test.csv": ["test"]},
                "ids": {name: sorted(int(i) for i in part["Id"]) for name, part in parts.items()},
            },
            indent=1,
        )
    )
    print(", ".join(f"{name} {len(part)}" for name, part in parts.items()) + " rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--agent_dir", type=Path, default=TASK_DIR / "data")
    parser.add_argument("--private_dir", type=Path, default=TASK_DIR / "private")
    args = parser.parse_args()
    split(args.source, args.agent_dir, args.private_dir)
