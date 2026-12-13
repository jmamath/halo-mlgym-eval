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

## The data pipeline of the write-up

`modal_pipeline_check.py` runs the write-up's data commands from a clean checkout (`git archive` of `600700d`), with
`--host_url` to a Modal H200 serving base Inkling 2 Mini, and MLGym in a Modal amd64 VM with Docker:

1. the split, then `collect_outcomes.py --seeds 201 --max_steps 40`, `build_forecast_sft.py --seeds 201 --tokenizer`
   and `sample_forecast_grpo.py --rotations 0 2 --seed 1`. The 40-step cap stops the main run early instead of at
   the end of the $0.06 budget, so it checks that the code runs, not the data: 5 decision points, 3 complete after
   12 replays, 12 prompts, 6 groups in Halo's offline GRPO format, mean reward 0.50, in 13 minutes;
2. in parallel, on the same server, the shortcut from the published `decision_points.jsonl`:
   `hf_dataset.py unpack --seeds 206 207` gives 60 prompts from 15 decision points, and sampling gives 30 groups,
   mean reward 0.52.

The launch took 17 minutes of H200 time on the `postraining` workspace. Logs: `logs/pipeline_*.log` and
`logs/pipeline_outputs.txt`. Earlier launches found that collection needs the split first (now in the setup) and
that a 20-step cap leaves no complete point; `transformers` is pinned for `build_forecast_sft.py --tokenizer`
(`7fb0099`). On the Mac, rebuilding the prompts from the original collection runs, and unpacking all 58 published
decision points, both give the training prompts byte for byte.
