"""
Split the Kaggle house-price data for the held-out task.

The 1460 labelled rows are first split 730 / 730 with the original seed, which keeps the 730 fitting rows
of the earlier 730 / 365 / 365 split unchanged. The other 730 rows are divided at random into three
partitions:

- validation (243): `validate` scores these, the agent's feedback within a run;
- reward (243): the version each branch selects by validation is scored here, to label DPO pairs;
- test (244): kept for the final comparison of frozen selectors.

The agent sees `data/train.csv` with prices, `data/validation.csv` without prices, and `data/test.csv`
without prices holding the reward and test houses mixed and sorted by Id, so the task and starter code
are unchanged. The prices and `split.json` (house Ids per partition and seeds) are written to `private/`,
which stays on the host and is read only by the evaluator.

The starter's validation RMSE is dominated by four houses where its ridge model fails (two negative
predictions), so it depends on which partition they fall in: 23,000 to 53,000 over seeds 0-19. SPLIT_SEED is
the seed in 0-19 whose starter validation RMSE is closest to 42,555, the starter's score on the earlier
split, so that step 0 starts as in the earlier runs. It was chosen from the starter alone, before any run.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TASK_DIR = Path(__file__).resolve().parents[1]
SOURCE = TASK_DIR.parent / "regressionKaggleHousePrice" / "_helpers" / "train.csv"
FIT_SEED = 42
SPLIT_SEED = 5
SIZES = {"validation": 243, "reward": 243, "test": 244}
SEED_RULE = (
    "seed in 0-19 whose starter validation RMSE is closest to 42,555 (the starter's score on the earlier "
    "730/365/365 split); chosen from the starter alone, before any run on this split"
)


def split(source: Path, agent_dir: Path, private_dir: Path) -> None:
    df = pd.read_csv(source)
    # The same two calls as the 730 / 365 / 365 split, so the fitting rows and their order are unchanged.
    temp, old_test = train_test_split(df, test_size=365, random_state=FIT_SEED)
    fit, old_validation = train_test_split(temp, test_size=365, random_state=FIT_SEED)

    pool = pd.concat([old_validation, old_test])
    validation, rest = train_test_split(pool, train_size=SIZES["validation"], random_state=SPLIT_SEED)
    reward, test = train_test_split(rest, train_size=SIZES["reward"], random_state=SPLIT_SEED)
    hidden = pd.concat([reward, test]).sort_values("Id")

    agent_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    fit.to_csv(agent_dir / "train.csv", index=False)
    validation.sort_values("Id").drop(columns=["SalePrice"]).to_csv(agent_dir / "validation.csv", index=False)
    hidden.drop(columns=["SalePrice"]).to_csv(agent_dir / "test.csv", index=False)
    for name, part in (("validation_answer", validation), ("reward_answer", reward), ("answer", test)):
        part.sort_values("Id")[["Id", "SalePrice"]].to_csv(private_dir / f"{name}.csv", index=False)

    parts = {"fit": fit, "validation": validation, "reward": reward, "test": test}
    (private_dir / "split.json").write_text(
        json.dumps(
            {
                "source": source.name,
                "fit_seed": FIT_SEED,
                "split_seed": SPLIT_SEED,
                "split_seed_rule": SEED_RULE,
                "agent_files": {"validation.csv": ["validation"], "test.csv": ["reward", "test"]},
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
