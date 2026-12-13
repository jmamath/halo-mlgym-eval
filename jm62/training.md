# How the submitted adapter was trained

The adapter served as `grpo-final` came from one offline GRPO job on 11 December 2026. `jm62_grpo_final.sh` launched it.

## The run

- **Command**, run in the training job:
  `halo launch grpo/offline /configs/offline-grpo-inkling2-mini-1gpu-lora-mlgym-forecast.yaml --output_dir=/outputs/jm62-grpo/final`
  with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Config:** `examples/grpo/offline/inkling2/offline-grpo-inkling2-mini-1gpu-lora-mlgym-forecast.yaml` in the Halo fork. It trains LoRA on the attention layers with learning rate 2e-5, cosine schedule, one epoch, no KL, 8 rows per optimizer step.
- **Seed:** 42. The config sets none, so Transformers' default applies.
- **Model:** `thinkingmachines/Inkling-2-Mini`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, as the log shows. The config does not pin a revision.
- **Image:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, with Transformers 5.24.1. The tag resolved to `sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5` minutes before the run and still did on 13 December. `jm62/env.sh` pins it.
- **Hardware:** one H200 (Hugging Face Jobs, flavor `h200`).
- **Time:** job `6b1bf2227e960a4a63392d5e` ran from 12:52:58 to 13:32:14 UTC, 39 minutes. Training itself took 38 minutes: 115 steps of about 20 seconds.
- **Log:** `jm62/logs/grpo_final_train.log`, with the download and progress bars removed. It has the loss and reward statistics of every step.

## The data

The job mounts a folder at `/data`, and the config reads `/data/train.jsonl`. That file is `train.jsonl` of the published dataset, the same as `data/jm62_grpo/final/train/train.jsonl` here. It has 116 groups. Halo kept 115, dropping one whose 8 replies all had the same reward, so it had nothing to learn from.

## From checkpoint to served adapter

1. Halo saved `checkpoint-115` to `/outputs/jm62-grpo/final/`. The adapter is `adapter_config.json` with `adapter_model.safetensors`, SHA-256 `71a853a47f017420d9e5adba90d1314eb31c7f27c9ee28b6449cb2a0eb0bf8cc`.
2. `python convert_adapter.py <checkpoint-115> <out>` renames the tensors to what vLLM expects and folds the LoRA scaling into the weights. Halo's own exporter refuses Inkling 2 Mini. The result, `adapter_model.safetensors`, has SHA-256 `27c27aa3aaec620232bd707e5250ca345f0b5fa9620dabad28a8d1392c22f674`. Rerunning the conversion on 13 December gave the same bytes.
3. vLLM serves it with `--enable-lora --max-lora-rank 16 --lora-modules grpo-final=<out>`. MLGym's agent calls it as `hosted_vllm/grpo-final` for the forecast call only.

## The training command for the judges

```
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch grpo/offline examples/grpo/offline/inkling2/offline-grpo-inkling2-mini-1gpu-lora-mlgym-forecast.yaml
```

Run from the root of a clean checkout of the Halo fork, in `hopper-1.3.0` (the image of the base commit's Halo release),
on one H200. Since Halo fork commit `4db0690a` the recipe reads the 116 groups from the Hugging Face dataset
`jmamath/inkling2-mini-forecast-grpo` (Halo takes no `--dataset` override), so the command needs no mount. Our Halo changes
are only recipe files, so the base commit's code is the code that runs.

Checked on 13 December with `jm62/modal_train_check.py`: the first 3 steps on a Modal H200, from a `git archive` of
`4db0690a` placed at `/workspace`, with the dataset still private (the token was passed for that run only). Halo kept
115 of 116 groups and 920 examples, as in the original run, and the loss, gradient norm and learning rate of the
3 steps equal the original run's to every printed digit. 4 minutes in all; the full 115 steps took 38 minutes.
Log: `logs/train_check_3steps.log`.
