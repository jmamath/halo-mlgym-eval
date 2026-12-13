# Smoke test of the evaluation command (JM-55)

13 December 2026, commit `dfa3cc0`, from a clean checkout (`git archive`), seed 301, base forecasting and the trained
forecaster, run at the same time.

- **MLGym:** Modal CPU sandbox with `runtime="vm"` (native x86_64, Docker 26.1.5), 8 CPUs. Each task container had its own
  2 CPUs (`--cpuset 0-1` and `2-3`). The task image built from the pinned requirements in 68 s.
- **Model:** Modal H200 sandbox serving Inkling 2 Mini with the adapter as `grpo-final`, from the pinned vLLM image,
  prefix cache off, behind a one-off API key. Modal offers no GPU in VM sandboxes, so `evaluate.py` used `--host_url`
  instead of starting vLLM itself.
- **Budget and limits:** $0.06 per episode, the 480 s training limit, temperature 0.7, four proposals.

```
python jm62/modal_smoke_test.py --checkout <clean checkout> --adapter <grpo-final vLLM adapter> --seed 301 --out <dir>
# runs, in the CPU sandbox:
python jm62/evaluate.py --seed 301 --host_url <GPU sandbox>/v1 --cpuset 0-1
python jm62/evaluate.py --seed 301 --host_url <GPU sandbox>/v1 --cpuset 2-3 --adapter grpo-final
```

| Forecaster | Episode | Selected version | Validation RMSE | Test RMSE | Spend | Model calls |
|---|---|---|---|---|---|---|
| Base | 10 min | v003 | 27,457 | 25,363 | $0.0604 | 53 |
| Trained (`grpo-final`) | 19 min | v003 | 28,854 | 25,663 | $0.0605 | 60 |

Both runs ended with exit 0 and a scored version. Whole test: 25 minutes of H200 and VM time.
Logs: `logs/smoke_base_s301.log`, `logs/smoke_adapter_s301.log`.

This checks the pipeline, not the result: one episode per forecaster at temperature 0.7 on different hardware
differs from the original seed-301 runs. The reported comparison rests on nine seeds.

Earlier attempts found two gaps in a clean install, both fixed before this run: the split needs scikit-learn
(`0705eac`), and an unpinned simple-parsing 0.1.9 broke `run.py` (`dfa3cc0` pins MLGym's direct dependencies).
