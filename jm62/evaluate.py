"""Evaluate one forecasting agent on the held-out house-price task: one seed, one episode, its test RMSE and spend.

Base Inkling 2 Mini writes the proposals, makes the choice and runs every experiment, at temperature 0.7 under a
$0.06 budget, with four proposals per decision point. The forecast call goes to base Mini, or to `--adapter` when
given. At the end the run selects its version with the best validation RMSE, and this scores that version on the
365 test houses, whose prices never enter the agent's container.

    python jm62/evaluate.py --seed 301                                  # base forecasting
    python jm62/evaluate.py --seed 301 --adapter <HF repo or local dir>  # the trained forecaster

Steps:
1. Recreate the seed-42 split (730 / 365 / 365) from the Kaggle data in the repository; test prices go to
   `data/housePriceHeldout/private/`, which stays on the host.
2. Build the task image `mlgym-heldout:slim` if it is missing (`dockerfiles/heldout.dockerfile`).
3. Serve Inkling 2 Mini, with the adapter as a LoRA module, on this machine's GPU with vLLM (prefix cache off, as in
   every run). `--host_url` uses a server that is already running instead; it must serve `inkling-2-mini` and, with
   an adapter, `grpo-final`.
4. Run the episode with `run.py`, its container pinned to `--cpuset` (2 CPUs, the setting the 480 s training limit
   was designed for).
5. Score the selected version with `score_test.py` and print one JSON line: seed, forecaster, selected version,
   validation and test RMSE, spend. A failed run, a run with no selected version or a missing score is an error.

Needs Docker, an NVIDIA GPU with the NVIDIA container runtime (unless `--host_url`), and the MLGym environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from getpass import getuser
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from score_test import ANSWERS, score_run  # noqa: E402

VLLM = "vllm/vllm-openai@sha256:4d062f862c8e905f99e5a0927d2833d042982e39e0ae2287b50e2500d0532cca"
MODEL = "thinkingmachines/Inkling-2-Mini"
TASK_IMAGE = "mlgym-heldout:slim"
ADAPTER_NAME = "grpo-final"
SPLIT = REPO / "data/housePriceHeldout/_helpers/_generate_split.py"
EXPECTED_ROWS = {"fit": 730, "validation": 365, "test": 365}
SPLIT_IDS_SHA256 = "285a7e27bcd7654119490953505b233c915d67e74639cf886279014686763a53"


def say(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", file=sys.stderr, flush=True)


def fail(message: str) -> None:
    say(f"FAILED: {message}")
    raise SystemExit(1)


def call(command: list[str], **kwargs: object) -> None:
    status = subprocess.call(command, **kwargs)  # type: ignore[call-overload]
    if status != 0:
        fail(f"exit {status}: {' '.join(command[:4])} ...")


def recreate_split() -> None:
    call([sys.executable, str(SPLIT)], stdout=sys.stderr)
    split = json.loads((REPO / "data/housePriceHeldout/private/split.json").read_text())
    rows = {name: len(ids) for name, ids in split["ids"].items()}
    if split["seed"] != 42 or rows != EXPECTED_ROWS:
        fail(f"unexpected split: seed {split['seed']}, rows {rows}")
    if hashlib.sha256(json.dumps(split["ids"], sort_keys=True).encode()).hexdigest() != SPLIT_IDS_SHA256:
        fail("the recreated split's house Ids differ from the seed-42 split of the reported runs")


def ensure_task_image() -> None:
    if subprocess.call(
        ["docker", "image", "inspect", TASK_IMAGE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ):
        say(f"building {TASK_IMAGE}")
        call(["docker", "build", "-f", "dockerfiles/heldout.dockerfile", "-t", TASK_IMAGE, "."], cwd=REPO)


def adapter_dir(adapter: str) -> Path:
    path = Path(adapter)
    if path.is_dir():
        return path.resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(adapter))


def serve(adapter: Path | None, port: int) -> str:
    command = ["docker", "run", "-d", "--rm", "--gpus", "all", "--ipc", "host", "-p", f"{port}:8000"]
    command += ["-v", f"{Path.home() / '.cache/huggingface'}:/root/.cache/huggingface"]
    lora: list[str] = []
    if adapter is not None:
        command += ["-v", f"{adapter}:/adapters/{ADAPTER_NAME}:ro"]
        lora = ["--enable-lora", "--max-lora-rank", "16", "--max-loras", "1"]
        lora += ["--lora-modules", f"{ADAPTER_NAME}=/adapters/{ADAPTER_NAME}"]
    command += [VLLM, "vllm", "serve", MODEL, "--served-model-name", "inkling-2-mini", "--reasoning-parser", "inkling"]
    command += ["--max-model-len", "131072", "--no-enable-prefix-caching", "--port", "8000", *lora]
    container = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
    say(f"vLLM container {container[:12]} starting")
    return container


def wait_for(url: str, adapter: bool, minutes: int = 30) -> None:
    wanted = {"inkling-2-mini", *([ADAPTER_NAME] if adapter else [])}
    request = urllib.request.Request(
        f"{url}/models", headers={"Authorization": f"Bearer {os.environ['HOSTED_VLLM_API_KEY']}"}
    )
    for _ in range(minutes * 4):
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                served = {m["id"] for m in json.load(response)["data"]}
            if wanted <= served:
                say(f"server ready: {sorted(served)}")
                return
            fail(f"server lacks {sorted(wanted - served)}")
        except OSError:
            time.sleep(15)
    fail(f"no server at {url} after {minutes} minutes")


def run_episode(args: argparse.Namespace, url: str, label: str) -> Path:
    command = [
        sys.executable, "run.py",
        "--container_type", "docker",
        "--image_name", TASK_IMAGE,
        "--model", "litellm:hosted_vllm/inkling-2-mini",
        "--host_url", url,
        "--agent_config_path", "configs/agents/heldout_jm62.yaml",
        "--max_steps", "100",
        "--per_instance_cost_limit", "0.06",
        "--gpus", "-1",
        "--aliases_file", "./dockerfiles/aliases.sh",
        "--num_proposals", "4",
        "--temperature", "0.7",
        "--sampling_seed", str(args.seed),
        "--container_cpuset", args.cpuset,
        "--run_label", label,
        *(["--forecast_model", f"hosted_vllm/{ADAPTER_NAME}"] if args.adapter else []),
    ]  # fmt: skip
    started = time.time()
    log = REPO / "trajectories" / getuser() / f"{label}.out"
    log.parent.mkdir(parents=True, exist_ok=True)
    say(f"episode {label} running, log {log.relative_to(REPO)}")
    with log.open("w") as out:
        status = subprocess.call(command, cwd=REPO, stdout=out, stderr=subprocess.STDOUT)
    if status != 0:
        fail(f"run.py exited {status}; see {log}")
    runs = [p for p in (REPO / "trajectories" / getuser()).glob(f"*__{label}") if p.stat().st_mtime >= started]
    if len(runs) != 1:
        fail(f"expected one new run folder for {label}, found {len(runs)}")
    say(f"episode ended after {(time.time() - started) / 60:.0f} min")
    return runs[0]


def result(run: Path, args: argparse.Namespace) -> dict:
    try:
        score = score_run(run, pd.read_csv(ANSWERS))
    except (OSError, ValueError, KeyError) as error:
        fail(f"cannot score {run.name}: {error}")
    if score["selected_version"] is None or score["test"] is None or score["validation"] is None:
        fail(f"{run.name} has no scored version")
    stats = json.loads((run / "housePriceHeldout.traj").read_text())["info"]["model_stats"]
    return {
        "seed": args.seed,
        "forecaster": args.adapter or "base",
        "run": run.name,
        "selected_version": score["selected_version"],
        "validation_rmse": score["validation"]["rmse"],
        "test_rmse": score["test"]["rmse"],
        "spend_usd": stats["total_cost"],
        "api_calls": stats["api_calls"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True, help="sampling seed of every model call")
    parser.add_argument("--adapter", help="forecaster adapter: a Hugging Face repo or a local vLLM adapter folder")
    parser.add_argument("--host_url", help="an OpenAI-compatible server already running, e.g. http://host:8000/v1")
    parser.add_argument("--port", type=int, default=8000, help="local port of the vLLM server this starts")
    parser.add_argument("--cpuset", default="0-1", help="CPUs of the task container")
    parser.add_argument("--label", default="jm62-evaluate")
    parser.add_argument("--out", type=Path, help="also write the result as JSON here")
    args = parser.parse_args()
    os.environ.setdefault("HOSTED_VLLM_API_KEY", "EMPTY")

    recreate_split()
    ensure_task_image()
    container = None
    try:
        if args.host_url:
            url = args.host_url.rstrip("/")
        else:
            container = serve(adapter_dir(args.adapter) if args.adapter else None, args.port)
            url = f"http://localhost:{args.port}/v1"
        wait_for(url, adapter=bool(args.adapter))
        label = f"{args.label}-{'adapter' if args.adapter else 'base'}-s{args.seed}"
        run = run_episode(args, url, label)
    finally:
        if container:
            subprocess.call(["docker", "stop", container], stdout=subprocess.DEVNULL)
    line = json.dumps(result(run, args))
    print(line)
    if args.out:
        args.out.write_text(line + "\n")


if __name__ == "__main__":
    main()
