---
license: cc-by-nc-4.0
language: en
pretty_name: Inkling 2 Mini forecaster data (Halo Competition)
tags: [halo-competition, grpo, forecasting, agents, mlgym]
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.jsonl
  - config_name: decision_points
    data_files:
      - split: train
        path: decision_points.jsonl
---

# Inkling 2 Mini forecaster data

Training data for a LoRA adapter that helps an Inkling 2 Mini research agent forecast which of its four proposals will score best. Made for the White Circle Halo Competition, track `ft-inkling`.

## The task

An Inkling 2 Mini agent works on the Kaggle House Prices task in MLGym with a $0.06 budget. At each decision point it writes four proposals for what to try next, forecasts the validation RMSE of each, and picks one. The adapter answers the forecast call.

## Files

- `decision_points.jsonl`: 58 decision points from 8 collection runs (seeds 201–208). Each row holds the forecast prompt, the four proposals, and the validation RMSE each proposal reached when implemented (`measured_rmse`, lower is better). `collection_forecasts` and `collection_choice` are what base Inkling forecast and picked during collection.
- `train.jsonl`: the 116 offline GRPO groups the adapter was trained on, exactly as Halo read them. Each group is one decision point with its proposals in one of two orders, 8 replies sampled from base Inkling 2 Mini at temperature 1.0, and the reward of each reply.
- `recipe.yaml`: the Halo offline GRPO recipe the adapter was trained with, a copy of `examples/grpo/offline/inkling2/offline-grpo-inkling2-mini-1gpu-lora-mlgym-forecast.yaml` in the Halo fork. It reads `train.jsonl` from this dataset; the submission's `run.command` downloads it to run the first training steps.

## How it was made

1. **Collection.** Each run followed the agent's own choices to the end of its budget. Each proposal it did not pick was then replayed from the state saved before the choice, until its first successful validation or at most 15 steps. That gives a measured RMSE for all four proposals. Points where a replay never scored, or scored above 100,000 because of a bug in the agent's code, were left out: 58 of 68 remain.
2. **Prompts.** The forecast prompt is compacted to fit 8,192 tokens: the instructions and task, the methods tried so far with their scores, the current state, and the four proposals.
3. **Groups.** For each decision point in two orders of its proposals, base Inkling 2 Mini answered 8 times. A reply's reward is the share of the 6 proposal pairs its forecasts order like the measured RMSEs, a tie counting half and an invalid reply 0.

Because the replies are sampled, regenerating the groups gives different replies. `train.jsonl` is the set the adapter learned from.

## Reproduce

The code is in the MLGym fork: `jm62/hf_dataset.py` (this dataset), `sample_forecast_grpo.py` (the groups), `forecast_ranking.py` (the reward), `build_forecast_sft.py` (the prompts from the runs), and `jm62/README.md` (all steps). To sample the groups again from the decision points:

```bash
python jm62/hf_dataset.py unpack decision_points.jsonl --seeds 201 202 203 204 205 208 --out prompts/a
python jm62/hf_dataset.py unpack decision_points.jsonl --seeds 206 207 --out prompts/b
python sample_forecast_grpo.py --host_url <vLLM server>/v1 --model inkling-2-mini --train prompts/a --rotations 0 2 --seed 1 --out groups/a
python sample_forecast_grpo.py --host_url <vLLM server>/v1 --model inkling-2-mini --train prompts/b --rotations 0 2 --seed 1 --out groups/b
cat groups/a/train/train.jsonl groups/b/train/train.jsonl > train.jsonl
```

## Checks

- No prompt or reply mentions the evaluator's answer files or a test-house price.
- None of the 342 decision points of the evaluation runs repeats a training decision point: the closest pair shares 7% of its wording (`jm62/check_overlap.py`).

## Sources and limits

- House data: the Kaggle House Prices competition, built on the Ames Housing dataset (De Cock, 2011). The prompts quote the task and some of the agent's output on it.
- Replies and proposals: Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`).
- License: CC BY-NC 4.0, because the prompts include the text of MLGym's task (CC BY-NC 4.0).
- One task, one model, one budget. The measured RMSEs come from single replays, so they carry run-to-run noise.
