"""Check the submission's run.command on a Modal H200: in a clean checkout of the base commit, then of the submission.

Both checkouts (`git archive`) run in `hopper-1.3.0`, the image of the base commit's Halo release, from /workspace,
where `whitehalo launch` mounts a checkout. run.command downloads the recipe from the Hugging Face dataset and runs
the first 3 training steps; while the dataset is private, the local token is passed to the sandbox for this run only.

    git -C <halo fork> archive <base_commit> | tar -x -C <base>
    git -C <halo fork> archive HEAD | tar -x -C <ours>
    python jm62/modal_train_check.py --base <base> --ours <ours> --out <log>
"""

from __future__ import annotations

import argparse
import shlex
import time
from pathlib import Path

import modal
from huggingface_hub import get_token

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
RUN_COMMAND = (
    "rm -rf /tmp/jm62 && python -c \"from huggingface_hub import hf_hub_download; hf_hub_download('jmamath/inkling2-mini-forecast-grpo', "
    "'recipe.yaml', repo_type='dataset', local_dir='/tmp/jm62')\" && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
    "halo launch grpo/offline /tmp/jm62/recipe.yaml --max_steps=3 --output_dir=/tmp/jm62/out"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    app = modal.App.lookup("jm55-train-check", create_if_missing=True)
    image = (
        modal.Image.from_registry(HALO_IMAGE)
        .entrypoint([])
        .add_local_dir(args.base, "/checkouts/base")
        .add_local_dir(args.ours, "/checkouts/ours")
    )
    secrets = [modal.Secret.from_dict({"HF_TOKEN": get_token() or ""})]
    steps = []
    for side in ("base", "ours", "ours"):
        steps.append(
            f"echo '=== {side}'; rm -rf /workspace; cp -r /checkouts/{side} /workspace; cd /workspace; "
            f"python -c 'import halo; print(\"halo from\", halo.__file__)'; t=$(date +%s); "
            f'bash -c {shlex.quote(RUN_COMMAND)}; echo "=== {side} exit $? after $(( $(date +%s) - t )) s"'
        )
    script = "nvidia-smi -L; " + "; ".join(steps)
    started = time.time()
    sb = modal.Sandbox.create("bash", "-c", script, app=app, image=image, gpu="H200", secrets=secrets, timeout=5400)
    print(f"sandbox {sb.object_id}; run.command:\n  {RUN_COMMAND}", flush=True)
    try:
        sb.wait()
        log = sb.stdout.read() + "\n--- stderr\n" + sb.stderr.read()
    finally:
        sb.terminate()
    args.out.write_text(f"exit {sb.returncode} after {time.time() - started:.0f} s\n{log}")
    print(f"exit {sb.returncode} after {(time.time() - started) / 60:.0f} min; log {args.out}")


if __name__ == "__main__":
    main()
