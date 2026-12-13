# amd64 check of the task image (13 December 2026)

The original runs used the arm64 image on a Mac. The judges' machines are amd64, so we built the same image for
amd64 and timed the slowest saved training workload on it.

- **Image:** `dockerfiles/heldout.dockerfile` with the versions in `heldout_conda_requirements.txt` and Python 3.11.18,
  pinned from `mlgym-heldout:slim`. Built natively in a Modal CPU sandbox (`runtime="vm"`, Docker 26, Intel Xeon
  Platinum 8375C) in 67–81 s, and on the Mac for arm64. Both have exactly the original image's packages.
- **Workload:** base seed 303, version 7 (step 45), whose steps were the slowest of all runs (518–547 s, each
  training twice). Its `train.py` ran with the `validate` command on 2 CPUs (`--cpuset-cpus 0-1`), as in the runs.
  `jm62/modal_time_workload.py` and `jm62/run_timed.sh`.

| | Seconds (limit 480) | Validation RMSE | Test RMSE |
|---|---|---|---|
| arm64, Mac | 269 | 27,918.87 | 24,454.88 |
| amd64, Modal (two runs) | 169, 186 | 27,922.14 | 24,451.11 |

The workload finishes well within the limit on amd64. The scores differ by a few dollars across architectures
(0.01%), so a rerun on amd64 will not match the arm64 numbers to the digit. The arm64 rebuild reproduced the
original validation RMSE exactly.
