# Settings shared by the jm62/*.sh scripts. Each script sets REPO to the repository root and sources this file.
#
# Required:
#   HF_NAMESPACE   your Hugging Face username; the H200 jobs run, and are cancelled, under it.
# Optional:
#   PYTHON         Python of the MLGym environment (default: python on PATH).
#   HF_CLI         Hugging Face CLI with `jobs` and `buckets` (default: hf on PATH).
# The training scripts also need HALO_DIR (a checkout of the Halo fork) and use HALO_OUTPUTS (default below).

PY=${PYTHON:-python}
HF=${HF_CLI:-hf}
HF_NAMESPACE=${HF_NAMESPACE:?set HF_NAMESPACE to your Hugging Face username}
# vLLM nightly that serves Inkling 2 Mini with the inkling reasoning parser, pinned by digest.
VLLM=vllm/vllm-openai@sha256:4d062f862c8e905f99e5a0927d2833d042982e39e0ae2287b50e2500d0532cca
# Halo training image of the competition base, pinned to the digest the training run used.
HALO_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
# Halo writes checkpoints and logs to this Hugging Face bucket (mounted at /outputs in the training job).
HALO_OUTPUTS=${HALO_OUTPUTS:-hf://buckets/$HF_NAMESPACE/halo-runs}
# run.py saves runs under trajectories/<user>; the scripts read and write there.
TRAJ=trajectories/$(whoami)
