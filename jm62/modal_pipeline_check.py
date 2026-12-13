"""Check the data pipeline of the write-up on Modal, from a clean checkout, on a few decision points.

The write-up's reproducibility section collects data, builds forecast prompts and samples GRPO groups with
`collect_outcomes.py`, `build_forecast_sft.py` and `sample_forecast_grpo.py` against a vLLM server the reader starts.
This runs those three commands as written, except that collection stops the main run at `--max_steps` (20 by default,
about 1 to 3 decision points) instead of at the end of the $0.06 budget. The point is that the code runs end to end
and writes groups in Halo's offline GRPO format, not to reproduce the data. In parallel, on the same server, it runs the
write-up's shortcut: unpack the published `decision_points.jsonl` (`--decision_points`, seeds 206 and 207) and sample
their groups.

A GPU sandbox (H200) serves base Inkling 2 Mini behind a one-off API key. A CPU VM sandbox (amd64, Docker) holds the
clean checkout, builds the task image and runs the commands with `--host_url`. Modal does not offer GPUs in VM
sandboxes, so the server and the task containers are on two machines here instead of one.

    git archive <commit> | tar -x -C <checkout>
    python jm62/modal_pipeline_check.py --checkout <checkout> --decision_points <dataset>/decision_points.jsonl --out <dir>
"""

from __future__ import annotations

import argparse
import secrets
import threading
import time
from pathlib import Path

import modal

VLLM = "vllm/vllm-openai@sha256:4d062f862c8e905f99e5a0927d2833d042982e39e0ae2287b50e2500d0532cca"
MODEL = "thinkingmachines/Inkling-2-Mini"
TOKENIZER = (
    "python -c \"from huggingface_hub import snapshot_download; print(snapshot_download('thinkingmachines/Inkling-2-Mini', "
    "allow_patterns=['*.json', '*.jinja', '*.txt', '*.model', '*.py']))\""
)
CHECK_GROUPS = """python - <<'EOF'
import json
rows = [json.loads(line) for line in open('data/check/{name}/train/train.jsonl')]
assert rows, 'no groups'
for row in rows:
    assert set(row) >= {'prompt', 'completions', 'rewards'}, sorted(row)
    assert len(row['completions']) == len(row['rewards']) == 8
    assert all(0 <= r <= 1 for r in row['rewards'])
print(len(rows), 'groups in the offline GRPO format; columns', sorted(rows[0]))
print('mean reward', round(sum(sum(r['rewards']) for r in rows) / (8 * len(rows)), 3))
EOF"""


def say(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def run(sb: modal.Sandbox, cmd: str, env: dict[str, str] | None = None) -> tuple[int, str]:
    p = sb.exec("bash", "-c", cmd, env=env)
    p.wait()
    return p.returncode, p.stdout.read() + p.stderr.read()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=201)
    parser.add_argument("--max_steps", type=int, default=20)
    parser.add_argument("--decision_points", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    key = secrets.token_urlsafe(24)
    app = modal.App.lookup("jm55-smoke", create_if_missing=True)

    gpu_image = modal.Image.from_registry(VLLM).entrypoint([])
    serve = [
        "vllm", "serve", MODEL, "--served-model-name", "inkling-2-mini", "--reasoning-parser", "inkling",
        "--max-model-len", "131072", "--no-enable-prefix-caching", "--port", "8000", "--api-key", key,
    ]  # fmt: skip
    cpu_image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("docker.io", "iptables", "procps", "git", "curl")
        .add_local_dir(args.checkout, "/mlgym", copy=True)
        .add_local_file(args.decision_points, "/tmp/decision_points.jsonl", copy=True)
        .run_commands("pip install -e /mlgym")
    )

    started = time.time()
    gpu = modal.Sandbox.create(*serve, app=app, image=gpu_image, gpu="H200", timeout=3 * 3600, encrypted_ports=[8000])
    cpu = modal.Sandbox.create(app=app, image=cpu_image, runtime="vm", cpu=10, memory=49152, timeout=3 * 3600)
    say(f"GPU sandbox {gpu.object_id}, CPU sandbox {cpu.object_id}")
    try:
        url = gpu.tunnels()[8000].url + "/v1"
        env = {"HOSTED_VLLM_API_KEY": key}
        status, text = run(
            cpu,
            "(dockerd > /tmp/dockerd.log 2>&1 &); for i in $(seq 60); do docker info >/dev/null 2>&1 && break; "
            "sleep 1; done; uname -m; docker info --format '{{.ServerVersion}} {{.Architecture}}'",
        )
        say(f"docker: {text.strip()}")
        status, text = run(cpu, "cd /mlgym && docker build -q -f dockerfiles/heldout.dockerfile -t mlgym-heldout:slim .")
        say(f"task image: exit {status}")
        if status:
            raise SystemExit(text[-3000:])
        status, text = run(cpu, f"for i in $(seq 120); do curl -sf -H 'Authorization: Bearer {key}' {url}/models "
                                "> /dev/null && echo up && exit 0; sleep 15; done; exit 1")  # fmt: skip
        say(f"vLLM server: {text.strip() or 'not up'}")
        if status:
            raise SystemExit("the vLLM server did not come up")
        chains = {
            "pipeline": [
                ("split", "python data/housePriceHeldout/_helpers/_generate_split.py"),
                ("collect", f"python collect_outcomes.py --host_url {url} --seeds {args.seed} --max_steps {args.max_steps}"),
                ("prompts", f"TOK=$({TOKENIZER}) && python build_forecast_sft.py --seeds {args.seed} --tokenizer $TOK "
                            "--out data/check/prompts && wc -l data/check/prompts/*.jsonl"),
                ("groups", f"python sample_forecast_grpo.py --host_url {url} --model inkling-2-mini "
                           "--train data/check/prompts --rotations 0 2 --seed 1 --out data/check/groups"),
                ("check", CHECK_GROUPS.replace("{name}", "groups")),
            ],
            "published": [
                ("unpack", "python jm62/hf_dataset.py unpack /tmp/decision_points.jsonl --seeds 206 207 "
                           "--out data/check/published_prompts"),
                ("groups", f"python sample_forecast_grpo.py --host_url {url} --model inkling-2-mini "
                           "--train data/check/published_prompts --rotations 0 2 --seed 1 --out data/check/published_groups"),
                ("check", CHECK_GROUPS.replace("{name}", "published_groups")),
            ],
        }  # fmt: skip

        def run_chain(chain: str) -> None:
            for name, cmd in chains[chain]:
                t = time.time()
                status, text = run(cpu, f"cd /mlgym && {cmd}", env=env)
                shown = cmd.replace(url, "<server>/v1")
                log = f"$ {shown}\nexit {status} after {time.time() - t:.0f} s\n{text}"
                (args.out / f"{chain}_{name}.log").write_text(log)
                last = text.strip().splitlines()[-1:]
                say(f"{chain} {name}: exit {status} after {(time.time() - t) / 60:.1f} min; {last}")
                if status:
                    return

        threads = [threading.Thread(target=run_chain, args=(chain,)) for chain in chains]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        _, text = run(
            cpu,
            "cd /mlgym && cat trajectories/*/*jm62-collect-s*/outcomes.json; echo; "
            "tail -n +1 trajectories/*/jm62-collect_logs/*.out | tail -40; ls -R data/check",
        )
        (args.out / "outputs.txt").write_text(text)
    finally:
        cpu.terminate()
        gpu.terminate()
        say(f"sandboxes terminated after {(time.time() - started) / 60:.0f} min")


if __name__ == "__main__":
    main()
