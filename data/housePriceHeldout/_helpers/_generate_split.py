"""
Split the Kaggle house-price data for the held-out task.

The rows match MLGym's bundled split (`regressionKaggleHousePrice/_helpers/_generate_split.py`,
random_state=42), so test scores stay comparable with the stock task. The difference is where the
labels go: the agent's `data/` folder gets prices for the training rows only, and the validation and
test prices are written to `private/`, which stays on the host and is read only by the evaluator.
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TASK_DIR = Path(__file__).resolve().parents[1]
SOURCE = TASK_DIR.parent / "regressionKaggleHousePrice" / "_helpers" / "train.csv"


def split(source: Path, agent_dir: Path, private_dir: Path, random_state: int = 42) -> None:
    df = pd.read_csv(source)
    features = df.drop(columns=["SalePrice"])
    labels = df[["Id", "SalePrice"]]

    x_temp, x_test, y_temp, y_test = train_test_split(features, labels, test_size=0.2, random_state=random_state)
    x_train, x_val, y_train, y_val = train_test_split(x_temp, y_temp, test_size=0.125, random_state=random_state)

    agent_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)

    pd.concat([x_train, y_train["SalePrice"]], axis=1).to_csv(agent_dir / "train.csv", index=False)
    x_val.to_csv(agent_dir / "validation.csv", index=False)
    x_test.to_csv(agent_dir / "test.csv", index=False)
    y_val.to_csv(private_dir / "validation_answer.csv", index=False)
    y_test.to_csv(private_dir / "answer.csv", index=False)

    print(f"train {len(x_train)}, validation {len(x_val)}, test {len(x_test)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--agent_dir", type=Path, default=TASK_DIR / "data")
    parser.add_argument("--private_dir", type=Path, default=TASK_DIR / "private")
    args = parser.parse_args()
    split(args.source, args.agent_dir, args.private_dir)
