"""Run the development profile in one transient Modal container after budget approval."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"

app = modal.App("tokenrelay-stock-profile", include_source=False)
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .add_local_file(__file__, "/root/modal_stock.py")
    .add_local_file(
        Path(__file__).with_name("stock_profile.py"), "/root/stock_profile.py"
    )
)


@app.function(
    image=image,
    cpu=(4, 4),
    memory=(12288, 12288),
    max_containers=1,
    timeout=900,
)
def stock_profile():
    import runpy

    from huggingface_hub import snapshot_download

    script = "/root/stock_profile.py"
    constants = runpy.run_path(script)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        checkout = root / "halo"
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)
        git = ["git", "-C", str(checkout)]
        subprocess.run(
            [
                *git,
                "fetch",
                "-q",
                "--depth=1",
                "https://github.com/whitecircle/halo.git",
                constants["BASE"],
            ],
            check=True,
        )
        subprocess.run([*git, "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
        tokenizer = snapshot_download(
            constants["MODEL"],
            revision=constants["REVISION"],
            allow_patterns=list(constants["FILES"]),
            local_dir=root / "tokenizer",
            token=False,
        )
        reports = []
        for distribution in ("shuffled", "clustered", "clustered", "shuffled"):
            command = [
                sys.executable,
                script,
                "--checkout",
                str(checkout),
                "--tokenizer",
                tokenizer,
                "--distribution",
                distribution,
            ]
            completed = subprocess.run(
                command, check=True, stdout=subprocess.PIPE, text=True
            )
            report = json.loads(completed.stdout.splitlines()[-1])
            report.update(modal_call=modal.current_function_call_id(), image=IMAGE)
            reports.append(report)
        return reports


@app.local_entrypoint()
def main(output: str, resume: str = ""):
    path = Path(output)
    with path.open("x") as stream:
        call = modal.FunctionCall.from_id(resume) if resume else stock_profile.spawn()
        print(f"Modal call {call.object_id}", flush=True)
        path.with_suffix(".call").write_text(call.object_id + "\n")
        for report in call.get():
            print(json.dumps(report), file=stream, flush=True)
