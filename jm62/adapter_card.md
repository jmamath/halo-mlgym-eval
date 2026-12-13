---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
library_name: peft
tags: [halo-competition, grpo, lora, forecasting, agents, mlgym]
datasets: [jmamath/inkling2-mini-forecast-grpo]
---

# Inkling 2 Mini house-price forecaster (LoRA, offline GRPO)

A LoRA adapter for `thinkingmachines/Inkling-2-Mini`, made for the White Circle Halo Competition, track `ft-inkling`.

An Inkling 2 Mini research agent works on Kaggle House Prices in MLGym with a $0.06 budget. At each decision point it
writes four proposals for what to try next, forecasts the validation RMSE of each, and picks one. This adapter answers
the forecast call only; every other call stays with base Inkling 2 Mini. It was trained with Halo's offline GRPO on
`jmamath/inkling2-mini-forecast-grpo`, rewarding the share of proposal pairs its forecasts order like the measured
RMSEs.

## Files

- `adapter_config.json`, `adapter_model.safetensors`: the adapter as vLLM serves it (SHA-256 of the weights
  `27c27aa3aaec620232bd707e5250ca345f0b5fa9620dabad28a8d1392c22f674`). The LoRA scaling is folded into the weights and
  the tensor names are vLLM's.
- `halo_checkpoint/`: Halo's checkpoint after the 115 training steps (SHA-256 of the weights
  `71a853a47f017420d9e5adba90d1314eb31c7f27c9ee28b6449cb2a0eb0bf8cc`). `convert_adapter.py` in the MLGym fork turns it
  into the files above.

## Use

```bash
vllm serve thinkingmachines/Inkling-2-Mini --served-model-name inkling-2-mini --reasoning-parser inkling \
  --enable-lora --max-lora-rank 16 --lora-modules grpo-final=<this repository, downloaded>
```

The agent sends the forecast call to `grpo-final`. The evaluation command of the submission
(`bash competition/jm62_eval.sh --seed <seed> --adapter jmamath/inkling2_mini_house_price_forecaster_adapter_grpo`
in the Halo fork) downloads and serves it.

## Training

One H200, Halo 1.3.0 (`hopper-1.3.0` image), recipe
`examples/grpo/offline/inkling2/offline-grpo-inkling2-mini-1gpu-lora-mlgym-forecast.yaml`: LoRA on the attention layers,
learning rate 2e-5 with a cosine schedule, one epoch over 116 groups of 8 replies (Halo kept 115), no KL penalty, seed 42.
38 minutes of training.
