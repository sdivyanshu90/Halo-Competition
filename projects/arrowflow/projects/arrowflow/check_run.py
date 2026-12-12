"""Recompute the one-point rate ratio and verify all ten launches plus both standalone replays."""

import hashlib
import json
import math
import os
import statistics
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def require(test, message):
    if not test:
        raise ValueError(message)


def kit_entry(path):
    """The kit also records missing parent __init__ files and the targets of symlinks."""
    if path.is_symlink():
        return hashlib.sha256(b"symlink\0" + os.readlink(path).encode()).hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def check_study(folder, model):
    study = json.loads((folder / "piece_study.json").read_text())
    require(study["model"] == model and study["affinity_count"] == 1, "different model or CPU count")
    for path, key in [
        ("halo/data/pipeline/text_pieces.py", "implementation_sha256"),
        ("projects/arrowflow/piece_study.py", "study_sha256"),
    ]:
        require(kit_entry(ROOT / path) == study[key], path)
    require(set(study["workloads"]) == {"prose", "repeated", "distinct"}, "missing workload")
    for name, item in study["workloads"].items():
        seconds = item["elapsed_s"]
        require(item["order"] == ["whole", "auto", "auto", "whole"] * 2, name)
        require(set(seconds) == {"whole", "auto"}, name)
        require(all(len(times) == 4 and min(times) > 0 for times in seconds.values()), name)
        require(0 <= item["rows_in_dictionary_batches"] <= item["documents"], name)
        require(item["documents"] == (4096 if name == "prose" else 1024), name)
        require(len(bytes.fromhex(item["offsets_and_ids_sha256"])) == 32, name)
        ratio = statistics.median(seconds["whole"]) / statistics.median(seconds["auto"])
        require(math.isclose(ratio, item["ratio"]), name)
    require(study["workloads"]["distinct"]["rows_in_dictionary_batches"] == 0, "high-cardinality fallback")


def check(folder):
    result = json.loads((folder / "result.json").read_text())
    metadata = json.loads((folder / "metadata.json").read_text())
    require(result["verdict"]["pass"] and result["points_complete"], "incomplete comparison")
    require(
        not (result["kit_modified"] or result["head_changed_during_run"] or result["head"]["modified"]), "dirty tree"
    )
    require(
        result["head_commit"] == metadata["candidate"] and result["base_commit"] == metadata["base"], "wrong commit"
    )
    require(result["row"] == metadata["row"] and result["repeats"] == 4, "row or repeat count")
    checks = json.loads((folder / "checks.json").read_text())
    require(checks["files"] == metadata["files"], "test and measurement sources differ")
    require(all(item["exit_code"] == 0 for item in checks["tests"].values()), "CPU tests failed")
    methods = json.loads((folder / "start_methods.json").read_text())
    require(set(methods) == {"fork", "spawn", "forkserver"}, "start methods")
    require(all(item["exit_code"] == 0 for item in methods.values()), "worker tests failed")
    screen = json.loads((folder / "screen.json").read_text())["models"]
    require(len(screen) == 7 and all(v["supported"] and v["checked"] for v in screen.values()), "tokenizer checks")
    require(sum(v["model"] == result["model"] for v in screen.values()) == 1, "untested tokenizer")
    check_study(folder, result["model"])
    for name, expected in metadata["files"].items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name)
    for name, digests in result["kit"].items():
        require(digests["head"] == digests["base"] == kit_entry(ROOT / name), name)
    (point,) = result["points"]
    require(all(c["pass"] for c in point["checks"].values()), "failed check")
    inputs = point["checks"]["inputs"]["base"]
    totals = set()
    rates = {}
    with tarfile.open(folder / "evidence.tar.gz") as archive:
        require(json.load(archive.extractfile("bench/result.json")) == result, "archived result changed")
        for arm in ("base", "head"):
            observed = []
            wall = []
            for trial in range(5):
                key = f"{arm}-{trial}" if trial else "warm-up-" + arm
                row = json.load(archive.extractfile(f"bench/sample/{key}/recording.json"))
                launch = json.load(archive.extractfile(f"bench/sample/{key}/launch.json"))
                require(row["cpus_pinned"] == inputs["cpus_pinned"], key)
                require(row["input_rows"] == 100000 and row["workers"] == len(row["cpus_pinned"]) == 16, key)
                require(
                    row["sample"]["file_sha256"] == inputs["sample_sha256"] == result["data_sha256"]["file_sha256"],
                    key,
                )
                require(row["tokenizer_sha256"] == inputs["tokenizer_sha256"], key)
                require(row["digest_columns"] == ["input_ids", "seq_lengths"] and row["batch_digests"]["0"], key)
                # Same rank-ordered encoding as the digest_sha256 used by the reference kit.
                blocks = sorted(row["batch_digests"].items(), key=lambda pair: int(pair[0]))
                fingerprint = hashlib.sha256(json.dumps(blocks, separators=(",", ":")).encode()).hexdigest()
                totals.add((row["content_sha256"], fingerprint, row["output_rows"], row["output_tokens"]))
                require(abs(row["total_s"] - row["input_rows"] / row["input_rows_per_second"]) < 0.001, key)
                if trial:
                    observed.append(row["input_rows_per_second"])
                    receipt = point[arm + "_launches"][trial - 1]
                    for field in ("total_s", "input_rows_per_second", "cpu_seconds", "cgroup_cpu_seconds"):
                        require(receipt[field] == row[field], key)
                    require(receipt["launch_seconds"] == launch["seconds"], key)
                    wall.append(launch["seconds"])
            require(statistics.median(wall) == point[arm + "_launch_seconds"], arm)
            rates[arm] = statistics.median(observed)
            require(observed == point[arm + "_repeats"] and rates[arm] == point[arm + "_rate"], arm)
    require(len(totals) == 1, "preparation outputs differ")
    content, fingerprint, count, tokens = totals.pop()
    ratio = rates["head"] / rates["base"]
    gain = 1.0 if point["within_noise"] else ratio
    require(math.isclose(gain, result["verdict"]["gain"]), "gain")
    replay = json.loads((folder / "measure.json").read_text())
    for side in ("stock", "candidate"):
        launch = replay[side]
        run = launch["measurement"]
        require(not launch["returncode"] and run["row"] == result["row"], side)
        require(run["batch_digests_sha256"] == fingerprint and run["data_sha256"] == result["data_sha256"], side)
        require(all(run[k] == v for k, v in inputs.items()), side)
        require(run["kit"] == {k: v["head"] for k, v in result["kit"].items()}, side)
    return {
        "row": result["row"],
        "rows_per_second": rates,
        "gain": gain,
        "output_rows": count,
        "output_tokens": tokens,
        "content_sha256": content,
        "batch_digests_sha256": fingerprint,
    }


if __name__ == "__main__":
    evidence = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts/arrowflow"
    summary = check(evidence)
    saved = json.loads((evidence / "run.json").read_text())
    require(all(saved[k] == v for k, v in summary.items()), "run summary disagrees with the launches")
    require(kit_entry(evidence / "piece_study.json") == saved["local_single_cpu_check_sha256"], "local check hash")
    require(kit_entry(evidence / "evidence.tar.gz") == saved["comparison_archive_sha256"], "archive hash")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
