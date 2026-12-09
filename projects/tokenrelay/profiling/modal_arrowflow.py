"""Replay ArrowFlow with the pinned official kit on one Modal H100 node."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

BASE = "b33183caa566f75af85d7d9d71b53f28ac91bd47"
HEAD = "6ae81330cbb14fa01eadfbff6078d4cd65b68520"
ROW = "qwen3-4b-data-processing-cpu16"
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
app = modal.App("tokenrelay-arrowflow-replay", include_source=False)
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .add_local_file(__file__, "/root/modal_arrowflow.py")
)


@app.function(
    image=image,
    gpu="H100",
    cpu=(16, 16),
    memory=(65536, 65536),
    retries=0,
    max_containers=1,
    timeout=1800,
)
def replay():
    record = {
        "call": modal.current_function_call_id(),
        "image": IMAGE,
        "row": ROW,
        "arms": {},
        "start": time.time(),
        "base": BASE,
        "head": HEAD,
    }
    try:
        record["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tree = root / "halo"
            tree.mkdir()
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(tree))
            subprocess.run(["git", "init", "-q"], cwd=tree, check=True)
            subprocess.run(
                [
                    "git",
                    "fetch",
                    "--depth=1",
                    "https://github.com/sdivyanshu90/halo.git",
                    BASE,
                    HEAD,
                ],
                cwd=tree,
                check=True,
            )
            kit = [sys.executable, "scripts/benchmarks/reference/compare.py"]
            for arm, commit in (("aa", BASE), ("candidate", HEAD)):
                subprocess.run(
                    ["git", "checkout", "--detach", "-q", commit], cwd=tree, check=True
                )
                out = root / arm
                command = [
                    *kit,
                    "run",
                    ROW,
                    "--base",
                    BASE,
                    "--repeats",
                    "3",
                    "--root",
                    str(root / "scratch"),
                    "--out",
                    str(out),
                ]
                summary = record["arms"][arm] = {"command": command, "commit": commit}
                with (root / "console").open("w") as log:
                    proc = subprocess.run(
                        command,
                        cwd=tree,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                summary["console"] = (root / "console").read_text(errors="replace")[
                    -60000:
                ]
                summary["returncode"] = proc.returncode
                result = out / "result.json"
                if result.exists():
                    summary["result"] = json.loads(result.read_text())
                    report = subprocess.run(
                        [*kit, "report", str(out)],
                        cwd=tree,
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    summary["report"] = report.stdout + report.stderr
                    summary["report_code"] = report.returncode
                if proc.returncode or summary.get("report_code") != 0:
                    summary["launch_errors"] = {
                        str(p.relative_to(out)): p.read_text(errors="replace")[-5000:]
                        for p in sorted(out.rglob("launch.log"))
                    }
                    break
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        record["error"] = str(error)
    record["end"] = time.time()
    return record


@app.local_entrypoint()
def start(ticket: str):
    with Path(ticket).open("x") as stream:
        call = replay.spawn()
        stream.write(call.object_id + "\n")
        print(f"Submitted {call.object_id}", flush=True)
