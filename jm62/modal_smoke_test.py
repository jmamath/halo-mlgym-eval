"""Smoke-test `jm62/evaluate.py` on Modal: base forecasting and the trained forecaster, one seed, from a clean checkout.

A GPU sandbox (H200) serves Inkling 2 Mini with the adapter as a LoRA module, as `evaluate.py` would on the judges'
GPU, behind a one-off API key. A CPU VM sandbox (amd64, Docker) holds a clean checkout of this repository, builds
the task image and runs `evaluate.py --host_url` for both forecasters at once (with `--host_url`, `--adapter` only names
the served adapter), each task container on its own 2
CPUs. Modal does not offer GPUs in VM sandboxes, so `evaluate.py`'s own local serving is not exercised here.

    git archive <commit> | tar -x -C <checkout>
    python jm62/modal_smoke_test.py --checkout <checkout> --adapter <vLLM adapter dir> --seeds 301 --out <dir>
"""

from __future__ import annotations

import argparse
import base64
import secrets
import threading
import time
from pathlib import Path

import modal

VLLM = "vllm/vllm-openai@sha256:4d062f862c8e905f99e5a0927d2833d042982e39e0ae2287b50e2500d0532cca"
MODEL = "thinkingmachines/Inkling-2-Mini"


def say(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def run(sb: modal.Sandbox, cmd: str, env: dict[str, str] | None = None) -> tuple[int, str]:
    p = sb.exec("bash", "-c", cmd, env=env)
    p.wait()
    return p.returncode, p.stdout.read() + p.stderr.read()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[301])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    key = secrets.token_urlsafe(24)
    app = modal.App.lookup("jm55-smoke", create_if_missing=True)

    gpu_image = modal.Image.from_registry(VLLM).entrypoint([]).add_local_dir(args.adapter, "/adapters/grpo-final")
    serve = [
        "vllm", "serve", MODEL, "--served-model-name", "inkling-2-mini", "--reasoning-parser", "inkling",
        "--max-model-len", "131072", "--no-enable-prefix-caching", "--port", "8000", "--api-key", key,
        "--enable-lora", "--max-lora-rank", "16", "--max-loras", "1", "--lora-modules", "grpo-final=/adapters/grpo-final",
    ]  # fmt: skip
    cpu_image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("docker.io", "iptables", "procps", "git")
        .add_local_dir(args.checkout, "/mlgym", copy=True)
        .run_commands("pip install -e /mlgym")
    )

    started = time.time()
    gpu = modal.Sandbox.create(*serve, app=app, image=gpu_image, gpu="H200", timeout=4 * 3600, encrypted_ports=[8000])
    cpu = modal.Sandbox.create(
        app=app,
        image=cpu_image,
        runtime="vm",
        cpu=4 * len(args.seeds) + 2,
        memory=16384 * len(args.seeds),
        timeout=4 * 3600,
    )
    say(f"GPU sandbox {gpu.object_id}, CPU sandbox {cpu.object_id}")
    try:
        url = gpu.tunnels()[8000].url + "/v1"
        status, text = run(
            cpu,
            "(dockerd > /tmp/dockerd.log 2>&1 &); for i in $(seq 60); do docker info >/dev/null 2>&1 && break; "
            "sleep 1; done; uname -m; docker info --format '{{.ServerVersion}} {{.Architecture}}'",
        )
        say(f"docker: {text.strip()}")
        t = time.time()
        status, text = run(
            cpu, "cd /mlgym && docker build -q -f dockerfiles/heldout.dockerfile -t mlgym-heldout:slim ."
        )
        say(f"task image built in {time.time() - t:.0f} s (exit {status})")
        if status:
            raise SystemExit(text[-3000:])

        results: dict[str, tuple[int, str, float]] = {}

        def evaluate(name: str, seed: int, extra: str, cpuset: str, delay: int) -> None:
            time.sleep(delay)
            t0 = time.time()
            cmd = (
                f"cd /mlgym && python jm62/evaluate.py --seed {seed} --host_url {url} --cpuset {cpuset} "
                f"--label jm55-smoke {extra}"
            )
            results[name] = (*run(cpu, cmd, env={"HOSTED_VLLM_API_KEY": key}), time.time() - t0)
            say(f"{name} ended: exit {results[name][0]} after {results[name][2] / 60:.0f} min")

        threads = []
        for i, seed in enumerate(args.seeds):
            for j, (arm, extra) in enumerate([("base", ""), ("adapter", "--adapter grpo-final")]):
                lane = 2 * i + j
                job = (f"{arm}-s{seed}", seed, extra, f"{2 * lane}-{2 * lane + 1}", 45 * lane)
                threads.append(threading.Thread(target=evaluate, args=job))
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for name, (status, text, seconds) in results.items():
            (args.out / f"{name}.log").write_text(f"exit {status} after {seconds:.0f} s\n{text}")
            say(f"{name}: exit {status}, last line: {text.strip().splitlines()[-1] if text.strip() else ''}")
        _, listing = run(
            cpu, "cd /mlgym && ls -d trajectories/*/*jm55-smoke* && cat trajectories/*/*jm55-smoke*.out | tail -5"
        )
        (args.out / "runs.txt").write_text(listing)
        p = cpu.exec(
            "bash",
            "-c",
            "cd /mlgym && tar czf - trajectories/*/*jm55-smoke*/*.traj trajectories/*/*jm55-smoke*/results.json | base64 -w0",
        )
        archive = p.stdout.read()
        p.wait()
        (args.out / "trajectories.tar.gz").write_bytes(base64.b64decode(archive))
    finally:
        cpu.terminate()
        gpu.terminate()
        say(f"sandboxes terminated after {(time.time() - started) / 60:.0f} min")


if __name__ == "__main__":
    main()
