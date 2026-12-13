# JM-62: an offline GRPO forecaster for Inkling 2 Mini

These scripts produced the Halo submission's data, adapter, evaluation and figures. Run them from any directory; each finds the repository root itself. They save runs, logs and adapters under `trajectories/<user>/`, as `run.py` does, and that folder is not tracked.

## Setup

- The MLGym environment (`pip install -e .`), Docker, and the task image `mlgym-heldout:slim`.
- The Hugging Face CLI with `jobs` and `buckets`, logged in to an account that can run H200 jobs. The agent authenticates to the vLLM job with the same token.
- `HF_NAMESPACE` set to your Hugging Face username. `PYTHON` and `HF_CLI` override the `python` and `hf` on `PATH`.
- For training, `HALO_DIR` set to a checkout of the Halo fork, which holds the recipe `examples/grpo/offline/inkling2/offline-grpo-inkling2-mini-1gpu-lora-mlgym-forecast.yaml`. Checkpoints go to `HALO_OUTPUTS` (default `hf://buckets/$HF_NAMESPACE/halo-runs`).

`env.sh` holds these settings and the pinned vLLM and Halo images.

## Order

1. `jm62_collect.sh --seeds 201 202 203 204`, then `205 206 207 208`: collection runs and replays of the proposals not chosen. `jm62_resume.sh` resumed seeds 204 and 205 after the unclosed-heredoc fix.
2. `build_forecast_sft.py` (repository root) turns the runs into forecast prompts with measured scores, in `data/jm62_sft/`. GRPO samples and checks on these prompts. The folder name dates from an earlier SFT attempt.
3. `jm62_grpo_rounds.sh`: offline GRPO rounds with held-out checks. `jm62_heldout_t07.sh` repeats the check at temperature 0.7.
4. `jm62_grpo_final.sh`: the submitted adapter, the round-1 recipe on all 8 seeds, converted for vLLM as `grpo-final`.
5. `jm62_eval.sh` and `jm62_tree.sh`: evaluation runs and disagreement trees. Test RMSE comes from `score_test.py` and `tree_analysis.py`.
6. Figures and numbers. `export_results.py` and `jm58_forecast_errors.py` copy what the write-up uses from the raw runs into `jm62/results/` (per-seed test scores, the run tree, collection run 201, the held-out checks, base forecast errors). From there, without the raw runs:

   ```
   python jm62/jm62_hierarchy_plot.py               # Figure 1
   python jm62/jm62_collection_tree_plot.py         # Figure 2
   python jm62/jm58_forecast_error_density_plot.py  # Figure 3
   python jm62/writeup_numbers.py                   # Tables 1 and 2 and the other numbers of the results
   ```

   Figures are written to `jm62/figures/`.

**One evaluation command** (`jm62/evaluate.py`): one seed, one episode, its test RMSE and spend, with base forecasting or `--adapter`. It serves the model on the local GPU, or uses `--host_url`.

Figure 3 uses the earlier JM-58 runs from `jm58_collect.sh`, on a 730/243/243/244 split and an earlier commit.
