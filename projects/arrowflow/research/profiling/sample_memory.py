"""Sample the process tree during one official row. AF_ROW names the public reference row."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil


def main(side: str, checkout: str) -> int:
    output = Path("/tmp/af-proof") / side
    output.mkdir()
    env = dict(os.environ, PYTHONPATH=checkout)
    command = [
        sys.executable,
        "scripts/benchmarks/reference/compare.py",
        "measure",
        env["AF_ROW"],
        "--root",
        f"/tmp/af-mem-{side}",
        "--out",
        str(output),
    ]
    child = subprocess.Popen(command, cwd=checkout, env=env)
    root = psutil.Process(child.pid)
    samples = []
    start = time.monotonic()
    while child.poll() is None:
        try:
            workers = [root, *root.children(recursive=True)]
        except psutil.NoSuchProcess:
            break
        rss = pss = 0
        for worker in workers:
            try:
                memory = worker.memory_full_info()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            rss += memory.rss
            pss += memory.pss
        samples.append(
            dict(seconds=round(time.monotonic() - start, 2), processes=len(workers), rss_bytes=rss, pss_bytes=pss)
        )
        time.sleep(1)
    (output / "memory.json").write_text(json.dumps(samples))
    return child.wait()


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
