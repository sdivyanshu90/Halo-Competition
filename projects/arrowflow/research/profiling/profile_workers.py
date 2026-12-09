"""Profile workers of a separate production bake on a bounded input prefix."""
import cProfile
import json
import os
import pstats
import runpy
import sys
import time
from pathlib import Path

import multiprocess.util as worker_util
import pyarrow.parquet as pq
import yaml


def start_worker_profile(directory):
    profile = cProfile.Profile(timer=time.process_time)

    def save():
        profile.disable()
        stats = pstats.Stats(profile).stats
        rows = []
        for (file, line, func), (_, calls, own, cumulative, _) in stats.items():
            rows.append(dict(file=file, line=line, function=func, calls=calls,
                             self_cpu_s=own, cumulative_cpu_s=cumulative))
        # Keep each worker's hottest exclusive and inclusive frames.
        top = {}
        for key in ("self_cpu_s", "cumulative_cpu_s"):
            for row in sorted(rows, key=lambda item: item[key], reverse=True)[:50]:
                top[row["file"], row["line"], row["function"]] = row
        (directory / f"worker-{os.getpid()}.json").write_text(json.dumps(list(top.values())))

    worker_util.Finalize(None, save, exitpriority=20)
    profile.enable()


if __name__ == "__main__":
    full, destination = map(Path, sys.argv[1:])
    destination.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(full.read_text())
    sample = next(pq.ParquetFile(config["input"]).iter_batches(batch_size=8192))
    from pyarrow import Table
    source = destination / "sample.parquet"
    pq.write_table(Table.from_batches([sample]), source)
    config.update(input=str(source), output=str(destination / "baked"), num_proc=16)
    recipe = destination / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(config))
    allowed = sorted(os.sched_getaffinity(0))
    assert len(allowed) >= 16
    for thread in os.listdir("/proc/self/task"):
        os.sched_setaffinity(int(thread), allowed[:16])
    # The hook follows the existing Linux fork pools without modifying Halo or the kit.
    class ProfileDirectory:
        pass
    marker = ProfileDirectory()
    worker_util.register_after_fork(marker, lambda _: start_worker_profile(destination))
    sys.argv = ["scripts/before_training/prepare_dataset.py", str(recipe)]
    runpy.run_path(sys.argv[0], run_name="__main__")
    print("Profiled prefix rows:", sample.num_rows, "worker profiles:", len(list(destination.glob("worker-*.json"))))
