"""
JM-62 test score of finished held-out runs: the RMSE of each run's selected version on the final test houses.

A held-out run ends by selecting the saved version with the best validation RMSE (`versions/submission.json`) and
keeps every version's `submission.csv` in `versions/vNNN/workspace.tar.gz`, but does not score the test houses. This
script scores the selected version's predictions against `<private_data_path>/answer.csv` on the host, as
`HeldoutCSVSubmissionTasks.score_test` does (no reward houses on this split). It runs no container and no model.

    python score_test.py trajectories/macbook/2026-12-11_*jm62-eval-* [--out <file.json>]
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

ANSWERS = Path(__file__).parent / "data" / "housePriceHeldout" / "private" / "answer.csv"
TARGET = "SalePrice"


def version_predictions(run: Path, version: int) -> pd.DataFrame:
    with tarfile.open(run / "versions" / f"v{version:03d}" / "workspace.tar.gz") as tar:
        member = tar.extractfile("./submission.csv")
        assert member is not None
        return pd.read_csv(io.BytesIO(member.read()))


def test_score(predictions: pd.DataFrame, labels: pd.DataFrame) -> dict[str, float]:
    merged = labels.merge(predictions[["Id", TARGET]], on="Id", how="left", suffixes=("_true", "_pred"))
    y_true = merged[f"{TARGET}_true"].to_numpy(dtype=float)
    y_pred = pd.to_numeric(merged[f"{TARGET}_pred"], errors="coerce").to_numpy(dtype=float)
    if predictions["Id"].duplicated().any() or len(predictions) != len(labels) or not np.isfinite(y_pred).all():
        msg = f"submission.csv must have one finite prediction for each of the {len(labels)} test Ids."
        raise ValueError(msg)
    residual = np.sum((y_true - y_pred) ** 2)
    return {
        "rmse": float(np.sqrt(residual / len(y_true))),
        "r2": float(1 - residual / np.sum((y_true - y_true.mean()) ** 2)),
    }


def score_run(run: Path, labels: pd.DataFrame) -> dict:
    submission = json.loads((run / "versions" / "submission.json").read_text())
    selected = submission["selected_version"]
    if selected is None:
        return {"run": run.name, "selected_version": None, "validation": None, "test": None}
    return {
        "run": run.name,
        "selected_version": selected["version"],
        "validation": selected["validation"],
        "test": test_score(version_predictions(run, selected["version"]), labels),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="run directories with a versions/submission.json")
    parser.add_argument("--out", type=Path, help="write the scores as JSON here")
    args = parser.parse_args()
    labels = pd.read_csv(ANSWERS)
    scores = [score_run(run, labels) for run in args.runs]
    for score in scores:
        test = score["test"]["rmse"] if score["test"] else float("nan")
        validation = score["validation"]["rmse"] if score["validation"] else float("nan")
        print(f"{score['run']}: version {score['selected_version']}, validation {validation:,.0f}, test {test:,.0f}")
    if args.out is not None:
        args.out.write_text(json.dumps(scores, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
