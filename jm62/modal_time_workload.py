"""Build mlgym-heldout for amd64 in a Modal VM sandbox and time one training workload in it on 2 CPUs.

    python jm62/modal_time_workload.py <MLGym repo> <workload dir> <out dir>

<workload dir>/workspace holds the saved train.py, data/ (train, validation and test CSVs without prices) and
jm62/run_timed.sh. Needs a Modal login (`modal token new`). The predictions come back to <out dir>.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import modal

repo, workload, out = (Path(a) for a in sys.argv[1:4])
COMMAND = (
    "PYTHONHASHSEED=42 python -c 'import random, numpy, runpy; random.seed(42); numpy.random.seed(42); "
    'runpy.run_path("train.py", run_name="__main__")\''
)
app = modal.App.lookup("jm55-amd64", create_if_missing=True)
image = (
    modal.Image.debian_slim()
    .apt_install("docker.io", "iptables", "procps")
    .add_local_dir(repo / "dockerfiles", "/ctx/dockerfiles")
    .add_local_dir(workload / "workspace", "/work/workspace")
)


def run(sb: modal.Sandbox, cmd: str) -> str:
    t = time.time()
    p = sb.exec("bash", "-c", cmd)
    p.wait()
    text = p.stdout.read() + p.stderr.read()
    print(f"$ {cmd[:90]} -> exit {p.returncode} in {time.time() - t:.0f} s")
    if p.returncode != 0:
        print(text[-3000:])
        raise SystemExit(1)
    return text


sb = modal.Sandbox.create(app=app, image=image, runtime="vm", cpu=4, memory=16384, timeout=3600)
print("sandbox", sb.object_id)
try:
    print(run(sb, "uname -m; nproc; lscpu | grep -E 'Model name|Thread|Core'"))
    run(
        sb,
        "(dockerd > /tmp/dockerd.log 2>&1 &); for i in $(seq 60); do docker info >/dev/null 2>&1 && exit 0; sleep 1; done; exit 1",
    )
    log = run(sb, "cd /ctx && docker build -f dockerfiles/heldout.dockerfile -t mlgym-heldout:slim . 2>&1 | tail -5")
    print(log)
    print(
        run(sb, "docker run --rm mlgym-heldout:slim bash -c '/home/agent/miniconda3/envs/mlgym_generic/bin/pip freeze'")
    )
    run(sb, "chmod -R a+rwX /work/workspace")
    timed = run(
        sb,
        "docker run --rm --cpuset-cpus 0-1 -v /work/workspace:/home/agent/workspace -w /home/agent/workspace "
        "-e PATH=/home/agent/miniconda3/envs/mlgym_generic/bin:/usr/bin:/bin mlgym-heldout:slim bash run_timed.sh",
    )
    print(timed)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("submission.csv", "validation_submission.csv", "train.out"):
        (out / name).write_text(run(sb, f"cat /work/workspace/{name}"))
    (out / "timing.txt").write_text(timed)
finally:
    sb.terminate()
