"""Replay the published measurements or generate predictions in the Halo image."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    root = Path(__file__).absolute().parent
    data = root.parent
    seeds = (73, 193, 911)
    model_id = os.environ.get("MODEL", "sdivyanshu90/datasuture-ministral-14b")
    if sys.argv[1:] == ["replay"]:
        arms = ("base", "layout")
    elif sys.argv[1:] == ["live"]:
        arms = ("base" if model_id in ("base", "mistralai/Ministral-3-14B-Instruct-2512-BF16") else "layout",)
        if "SEED" in os.environ:
            seeds = (int(os.environ["SEED"]),)
    else:
        raise SystemExit("pass replay or live")
    with tempfile.TemporaryDirectory() as tmp:
        for arm in arms:
            scores = []
            for seed in seeds:
                name = f"{arm}-{seed}.jsonl"
                preds = data / "evidence" / name
                if sys.argv[1] == "live":
                    preds = Path(tmp) / name
                    command = [sys.executable, "-m", "datasuture.training", "predict",
                               str(data / "evaluation/transfer.jsonl"), str(preds), "--seed", str(seed),
                               "--profile", "ministral", "--compact-json", "--max-new-tokens", "1024",
                               "--batch-size", "8"]
                    if arm == "layout":
                        from huggingface_hub import snapshot_download
                        adapter = snapshot_download(model_id, revision="2521a2e1ceeac890ecfcd6ee8da6ce2cd40c19c0") if model_id == "sdivyanshu90/datasuture-ministral-14b" else model_id
                        command.extend(["--adapter", adapter])
                    subprocess.run(command, cwd=root, check=True)
                cases = json.loads(subprocess.check_output(
                    [sys.executable, "-m", "datasuture.portable_transfer", str(preds)], cwd=root))
                scores.append(sum(row["success"] for row in cases))
            print(json.dumps({"arm": arm, "seeds": seeds, "successes": scores,
                              "cases_per_seed": 10, "accuracy": sum(scores)/(len(scores)*10)}), flush=True)


if __name__ == "__main__":
    main()
