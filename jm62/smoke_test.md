# Smoke test of the evaluation command (JM-55)

13 December 2026, commit `dfa3cc0`, from a clean checkout (`git archive`): seed 301, then seeds 302 and 303, each with
base forecasting and the trained forecaster, the episodes of one launch run at the same time.

- **MLGym:** Modal CPU sandbox with `runtime="vm"` (native x86_64, Docker 26.1.5), 8 CPUs. Each task container had its own
  2 CPUs (`--cpuset 0-1` and `2-3`). The task image built from the pinned requirements in 68 s.
- **Model:** Modal H200 sandbox serving Inkling 2 Mini with the adapter as `grpo-final`, from the pinned vLLM image,
  prefix cache off, behind a one-off API key. Modal offers no GPU in VM sandboxes, so `evaluate.py` used `--host_url`
  instead of starting vLLM itself.
- **Budget and limits:** $0.06 per episode, the 480 s training limit, temperature 0.7, four proposals.

```
python jm62/modal_smoke_test.py --checkout <clean checkout> --adapter <grpo-final vLLM adapter> --seeds 301 --out <dir>
python jm62/modal_smoke_test.py --checkout <clean checkout> --adapter <grpo-final vLLM adapter> --seeds 302 303 --out <dir>
# runs, in the CPU sandbox:
python jm62/evaluate.py --seed 301 --host_url <GPU sandbox>/v1 --cpuset 0-1
python jm62/evaluate.py --seed 301 --host_url <GPU sandbox>/v1 --cpuset 2-3 --adapter grpo-final
```

Test RMSE of the selected version, next to the original runs of the same seed (MLGym on the Mac, arm64, 11 December):

| Seed | Base, Mac | Base, Modal | Trained, Mac | Trained, Modal |
|---|---|---|---|---|
| 301 | 26,519 | 25,363 | 23,837 | 25,663 |
| 302 | 25,905 | 24,676 | 25,576 | 23,771 |
| 303 | 24,498 | 157,814 | 25,365 | 25,878 |

All six Modal episodes ended with exit 0, a selected version, its test RMSE and a spend of $0.060–0.061 (53–61 model
calls), in 10–23 minutes. The two launches used 25 and 26 minutes of H200 and VM time. Logs: `logs/smoke_*.log`.

Base on seed 303 selected v012, with validation RMSE 29,014 but test RMSE 157,814. Its last experiments added
interaction features such as lot area times lot frontage; one unusual test house sending a prediction far off is
the likely cause, not checked. The evaluation scored what the run selected, as it should.

Otherwise the Modal runs fall in the range of the Mac runs, and per seed they differ by up to about 1,800 in either
direction: with sampling at temperature 0.7 on a shared server, the same seed does not replay the same episode.
This checks the pipeline, not the result; the reported comparison rests on nine seeds.

Earlier attempts found two gaps in a clean install, both fixed before this run: the split needs scikit-learn
(`0705eac`), and an unpinned simple-parsing 0.1.9 broke `run.py` (`dfa3cc0` pins MLGym's direct dependencies).

Rerun from the Halo fork's copy of this repository (`competition/mlgym` of Halo fork `56d36157`, from `git archive`),
seed 301, 11 minutes: base 24,821, trained 28,065 test RMSE, spend $0.061 each, both exit 0. Logs:
`logs/smoke_fork_*_s301.log`.
