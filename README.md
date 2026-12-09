# Halo MLGym eval

This project focuses on the post training track of the Halo competition.
Our goal is to improve the ability of candidate models to perform a machine learning task: House Price Prediction from the Kaggle Competition. We are using a modified version of MLGym to do that.
Candidate models are gpt-oss, Gemma, Muse Spark Open, Mistral, Inkling 2 Mini, Nemotron 3.5 Lightning.

The 4 main steps of this project are

1. Evaluate one candidate model at the task to get a baseline to beat.
2. Collect and format data from the trajectories
3. Post-train the candidate model and evaluate the post-trained candidate model
4. Analyze results and iterate on step 2-4.


#### Current state
Evaluating a model uses our forked branch of MLGym
I am working on evaluating Inkling 2 Mini, but it is possible and encouraged to try other models. We want to find a recipe that generalizes to different architectures.
Adding a new model might require some code changes to MLGym
I am still working on the harness.

Results so far, on the earlier 730 / 365 / 365 split (RMSE, lower is better):

| | Validation | Test |
|---|---|---|
| Ridge baseline (`train.py` as given) | 42,555 | 34,570 |
| Inkling 2 Mini, one 50-step run (4 Dec) | 26,793 | 27,775 |

The Inkling run used all 50 steps, saved 36 versions, and cost $0.05 at market token prices. Its best version came at step 46.

On the current split (below), the ridge baseline scores 41,662 on validation.

## The task and how it is scored

The task is `housePriceHeldout`. The 1460 labelled Kaggle rows are split 730 / 243 / 243 / 244 into train, validation, reward and test. The 730 training rows are the same as in the earlier 730 / 365 / 365 split; the other 730 are split at random (seed 5, chosen as described in `_generate_split.py`).

- The agent sees `data/train.csv` with prices, `data/validation.csv` without prices, and `data/test.csv` without prices, which holds the reward and test houses mixed together. All hidden prices stay on the host, outside the agent's container, with the house Ids of each partition in `private/split.json`.
- `train.py` is the agent's entry point. Run as `python train.py`, it must write `validation_submission.csv` and `submission.csv`.
- `validate` deletes old prediction files, runs `train.py` with fixed seeds, scores the validation predictions, and saves the workspace as a version.
- When the run ends, the harness scores the version with the best validation RMSE on the reward houses, which label the DPO pairs. The agent does not choose what to submit. The test houses are not scored during runs; every version keeps its predictions so they can be scored at the final evaluation.
- The agent's budget is its number of steps. Model calls are priced at Inkling 2 Mini's public rate ($0.06 / $0.24 per million input / output tokens) with a $1 cap per run.

## Setup

Built and tested on an Apple Silicon Mac.

1. Create the environment. Pin `simple-parsing`: version 0.1.9 breaks `run.py`.
```bash
conda create -y -n mlgym python=3.11
conda activate mlgym
pip install -e .
pip install simple-parsing==0.1.7
```
2. Generate the data. The CSVs are not in git. This writes the agent's files to `data/housePriceHeldout/data/` and the hidden prices to `data/housePriceHeldout/private/` (gitignored).
```bash
python data/housePriceHeldout/_helpers/_generate_split.py
```
3. Build the task image (about 6.5 GB).
```bash
docker build -f dockerfiles/heldout.dockerfile -t mlgym-heldout:slim .
```

## Start your own model server

The model runs on a GPU you rent through Hugging Face Jobs and pay for from your own HF credit.

1. One-time setup. Create a fine-grained token at huggingface.co → Settings → Access Tokens with **Jobs: start and manage jobs** and **Repos: read access to public repos**. Then log in with it:
```bash
hf auth login --force
```
2. Start the server. The output gives a job id; your server's address is `https://<job_id>--8000.hf.jobs/v1`. `--timeout 60m` is a hard stop, so a forgotten job ends by itself after an hour. `--no-enable-prefix-caching` makes the server give the same reply to the same request every time, so a run can be resumed from any step (see issue #1).
```bash
hf jobs run --detach --flavor h200 --timeout 60m --expose 8000 vllm/vllm-openai@sha256:4d062f862c8e905f99e5a0927d2833d042982e39e0ae2287b50e2500d0532cca vllm serve thinkingmachines/Inkling-2-Mini --served-model-name inkling-2-mini --reasoning-parser inkling --max-model-len 131072 --enable-lora --no-enable-prefix-caching --port 8000
```
3. Wait until it answers, about 2.5 minutes. `200` means ready. To follow the startup, use `hf jobs logs -f <job_id>`.
```bash
curl -s -o /dev/null -w "%{http_code}\n" -H "Authorization: Bearer $(python -c 'from huggingface_hub import get_token; print(get_token())')" https://<job_id>--8000.hf.jobs/v1/models
```
4. Run MLGym against it (next section). Only your own token can reach your server.
5. Stop it as soon as the run ends:
```bash
hf jobs cancel <job_id>
```
An H200 costs about $5 an hour, billed from the moment the job starts, including the startup. A 50-step run takes about 10 minutes in total.

#### How to launch a job ?

With your server running:
```bash
HOSTED_VLLM_API_KEY=$(python -c "from huggingface_hub import get_token; print(get_token())") python run.py --container_type docker --image_name mlgym-heldout:slim --model litellm:hosted_vllm/inkling-2-mini --host_url https://<job_id>--8000.hf.jobs/v1 --max_steps 100 --per_instance_cost_limit 0.06 --gpus -1 --aliases_file ./dockerfiles/aliases.sh
```
Pass the token through `HOSTED_VLLM_API_KEY`, not `--api_key`, which is written to the run's `args.yaml`. Each run gets its own folder, named by start time, model, step cap and an optional `--run_label`, for example `trajectories/<user>/2026-12-05_1138__inkling-2-mini__50steps__forecast/`.

#### Where to find the evaluation ?

Each run is in `trajectories/<user>/<run>/`:
- `housePriceHeldout.traj`: the full history of the run;
- `versions/vNNN/`: each saved version, with `workspace.tar.gz` (code and predictions) and `meta.json` (validation score and step);
- `forecasts/decisions.json`: each decision, with its forecast and choice prompts and replies;
- `forecasts/choices/dNNN.json`: the state right before each choice prompt was sent (the exact messages, the history, the budget used, and which workspace tarball holds the files);
- `versions/submission.json`: the selected version and its reward score (its test score on runs from the earlier split).

To check that a version reproduces, restore it in a fresh container and re-score it:
```bash
python restore.py trajectories/<user>/<run>/versions/v002
```

#### How to build DPO pairs ?

1. Grow a tree of forks from a finished run. At each choice where the model and greedy (lowest forecast) disagree, `collect.py` replays greedy's choice from the saved checkpoint with the same remaining budget. Both runs end by scoring their validation-selected version on the reward houses.
   ```bash
   python collect.py trajectories/<user>/<run> --host_url https://<job_id>--8000.hf.jobs/v1 --parallel 4 --target 10
   ```
2. Export the finished forks as Halo DPO pairs. The choice whose model scored better on the reward houses is `chosen`; reward ties and near ties (a gap under 25 RMSE, `--min_gap`) are left out. A prompt longer than 8,192 tokens with its reply is replaced by a compact one (`compact.py`: system prompt, task, a short summary, the decision prompt, the proposals and the choice prompt). The length check needs a local copy of the model's tokenizer.
   ```bash
   python export.py trajectories/<user>/<run> [...] --tokenizer <tokenizer dir> --out <dir>
   ```
   `<dir>/pairs.jsonl` is the file for Halo's DPO `dataset` setting. Each pair also carries `reasoning_effort: "low"`, the effort MLGym requests, which Halo renders through `reasoning_effort_field`. `audit.jsonl` lists, line for line, where each pair comes from, with both outcomes and the original prompt. `excluded.jsonl` lists the forks left out.
3. Train a LoRA adapter with Halo's DPO script, then convert it for vLLM. Halo saves the adapter under the model's module names, while vLLM reads the checkpoint's; Halo's own exporter refuses Inkling 2 Mini, so `convert_adapter.py` renames the attention adapters and folds the LoRA scaling into B.
   ```bash
   python convert_adapter.py <halo run>/checkpoint-<step> <adapter dir>/inkling-2-mini-dpo
   ```
   Serve it beside the base by adding `--max-lora-rank 16 --lora-modules inkling-2-mini-dpo=<adapter dir>/inkling-2-mini-dpo` to the `vllm serve` command (on HF Jobs, mount the folder with `-v <adapter dir>:/adapters:ro`), and run MLGym with `--model litellm:hosted_vllm/inkling-2-mini-dpo`. A name containing `inkling-2-mini` gets the base model's price and request settings.

#### How to add a model ?

Usually four places:
1. the `vllm serve` flags, such as the model's reasoning parser;
2. the price and request defaults in `mlgym/backend/litellm.py` (`SELF_SERVED_PRICES_PER_MILLION`, `SELF_SERVED_REQUEST_DEFAULTS`);
3. a parser in `mlgym/agent/parsing.py` if the model replies in its own tool-call format, as Inkling does (`InklingToolCallParser`), set as `output_parser` in `configs/agents/heldout.yaml`;
4. a short run (`--max_steps 5`) to catch format errors before a full one.

#### How to visualize a trajectory ?

```bash
python -m mlgym.viewer.build_view --all
```
Then open `trajectories/index.html` in a browser. No server is needed. See `mlgym/viewer/README.md`.

## Halo rules that shape the design

- Submission cutoff: 10 Dec 2026, 11:59 PM CET.
- The organizers rerun submissions from a clean checkout of a Halo fork on the public Halo image, with no tokens and nothing installed. Training and evaluation have 30 minutes each, and one `eval_command` runs on the base and tuned models with 3 seeds.
- Open question: our eval currently uses Docker and a Hugging Face Jobs server. Whether that can run inside the Halo setup is not settled yet.

## Known issues

- A malformed model reply costs one step; nothing runs, and the model sees the format error next.
- The file editor's `edit` and `insert` commands are removed, because Inkling could not use them; the model writes files with bash.
- Late in a run the model tends to nudge one setting at a time, back and forth, which tunes to the validation set.
- The task image is built for ARM (Apple Silicon) and has only been tested there.
- Library versions in the image are not pinned, so a rebuild can change scores slightly.

### Challenges
Data

- House Prices is a public Kaggle dataset, so candidate models may have seen it in training. Anyone with this repo can also regenerate the hidden prices.

#### Potential post training methods
LoRA SFT
DPO

## Contributing

Open an issue or a pull request on this repository, branching from `jm-54-house-price`. Run outputs (`trajectories/`) and the hidden prices (`data/**/private`) are gitignored; keep them out of commits.

## Built on MLGym

This repository is a modified version of [MLGym](https://github.com/facebookresearch/MLGym) by Meta, trimmed to the house-price task. Like MLGym, it is licensed under CC BY-NC 4.0 (Attribution-NonCommercial 4.0 International); see `LICENSE`. Portions from SWE-Agent and Modded-NanoGPT are under the MIT license, and Gymnax and Gymnax-blines under Apache 2.0.

```tex
@misc{nathani2025mlgymnewframeworkbenchmark,
      title={MLGym: A New Framework and Benchmark for Advancing AI Research Agents},
      author={Deepak Nathani and Lovish Madaan and Nicholas Roberts and Nikolay Bashlykov and Ajay Menon and Vincent Moens and Amar Budhiraja and Despoina Magka and Vladislav Vorotilov and Gaurav Chaurasia and Dieuwke Hupkes and Ricardo Silveira Cabral and Tatiana Shavrina and Jakob Foerster and Yoram Bachrach and William Yang Wang and Roberta Raileanu},
      year={2025},
      eprint={2502.14499},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2502.14499},
}
```
