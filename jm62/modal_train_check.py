"""Check the submission's training command on a Modal H200: the first steps, from a clean Halo checkout, in the image.

The checkout (`git archive` of the Halo fork) is placed at /workspace, where `whitehalo launch` mounts it, and the
command runs from there in `hopper-1.3.0`, the image of the base commit's Halo release. The recipe reads its dataset from
the Hugging Face Hub; while it is private, the local Hugging Face token is passed to the sandbox for this run only.

    git -C <halo fork> archive HEAD | tar -x -C <checkout>
    python jm62/modal_train_check.py --checkout <checkout> --steps 3
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import modal
from huggingface_hub import get_token

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
RECIPE = "examples/grpo/offline/inkling2/offline-grpo-inkling2-mini-1gpu-lora-mlgym-forecast.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    app = modal.App.lookup("jm55-train-check", create_if_missing=True)
    image = modal.Image.from_registry(HALO_IMAGE).entrypoint([]).add_local_dir(args.checkout, "/workspace")
    secrets = [modal.Secret.from_dict({"HF_TOKEN": get_token() or ""})]
    command = f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch grpo/offline {RECIPE}"
    check = f"{command} --max_steps={args.steps} --output_dir=/tmp/check"
    script = (
        "cd /workspace && nvidia-smi -L && python -c 'import halo, sys; print(\"halo from\", halo.__file__)' && "
        f"echo '$ {check}' && {check} 2>&1 && ls -la /tmp/check /tmp/check/* 2>&1 | tail -20"
    )
    started = time.time()
    sb = modal.Sandbox.create(
        "bash", "-c", script, app=app, image=image, gpu="H200", secrets=secrets, timeout=5400, workdir="/workspace"
    )
    print(f"sandbox {sb.object_id}; judge command:\n  {command}", flush=True)
    try:
        sb.wait()
        log = sb.stdout.read() + "\n--- stderr\n" + sb.stderr.read()
    finally:
        sb.terminate()
    args.out.write_text(f"exit {sb.returncode} after {time.time() - started:.0f} s\n{log}")
    print(f"exit {sb.returncode} after {(time.time() - started) / 60:.0f} min; log {args.out}")


if __name__ == "__main__":
    main()
