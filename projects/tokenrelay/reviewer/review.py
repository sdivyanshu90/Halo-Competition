"""Serve the local evidence review or export a self-contained offline copy."""

import argparse
import csv
import json
import secrets
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from check_replay import provenance_errors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "research"


def load_json(path):
    return json.loads(path.read_text())


def evidence():
    records = sorted(DATA.glob("arrowflow-*.json"), key=lambda p: p.stat().st_mtime_ns)
    records = [p for p in records if p.name != "arrowflow-original.json"]
    profiles = [
        DATA / "modal-stock-02.jsonl",
        *(DATA / "review-runs").glob("*/verified.jsonl"),
    ]
    modal_file = max(profiles, key=lambda p: p.stat().st_mtime_ns)
    from_dir = DATA / "stock-development"
    with (DATA / "summary.csv").open() as stream:
        pilot = list(csv.DictReader(stream))
    original = load_json(DATA / "arrowflow-original.json")
    replays = [load_json(p) for p in records]
    for record in replays:
        record["provenance_errors"] = provenance_errors(record, original)
    return {
        "original": original,
        "replays": replays,
        "scheduler": {
            "pilot": pilot,
            "modal": [json.loads(s) for s in modal_file.read_text().splitlines()],
            "local": [
                json.loads(p.read_text().splitlines()[-1])
                for p in sorted(from_dir.glob("*.stdout"))
            ],
        },
        "fixture": load_json(HERE / "fixture.json"),
        "billing": load_json(DATA / "review-billing.json")
        if (DATA / "review-billing.json").exists()
        else {},
    }


def render(token=""):
    data = json.dumps(evidence(), ensure_ascii=False).replace("<", "\\u003c")
    return (
        (HERE / "page.html")
        .read_text()
        .replace("__DATA__", data)
        .replace("__LOCAL_TOKEN__", token)
    )


class ReviewServer(ThreadingHTTPServer):
    def __init__(self, port, python):
        super().__init__(("127.0.0.1", port), ReviewHandler)
        self.python = python
        self.token = secrets.token_urlsafe(24)
        self.lock = threading.Lock()
        self.state = {"phase": "idle"}

    def run_case(self, case, run_id):
        directory = DATA / "review-runs" / run_id
        try:
            directory.mkdir(parents=True)
            ticket = directory / "replay.call"
            output = directory / "result.jsonl"
            with (directory / "console.log").open("w") as log:

                def execute(args):
                    subprocess.run(
                        [self.python, *args],
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )

                if case == "arrowflow":
                    execute(
                        [
                            "-m",
                            "modal",
                            "run",
                            "--detach",
                            "profiling/modal_arrowflow.py",
                            "--ticket",
                            str(ticket),
                        ]
                    )
                    result = DATA / f"arrowflow-{run_id}.json"
                    execute(["profiling/collect_replay.py", str(ticket), str(result)])
                    arms = load_json(result)["arms"]
                    if not all(
                        arms.get(k, {}).get("report_code") == 0
                        for k in ("aa", "candidate")
                    ):
                        raise ValueError(
                            "Official comparison incomplete. Download the recorded diagnostics."
                        )
                else:
                    execute(
                        [
                            "-m",
                            "modal",
                            "run",
                            "--detach",
                            "profiling/modal_stock.py",
                            "--output",
                            str(output),
                        ]
                    )
                    execute(
                        [
                            "profiling/verify_modal.py",
                            str(DATA / "stock-development"),
                            str(output),
                        ]
                    )
            state = {
                "phase": "complete",
                "run": run_id,
                "case": case,
                "file": str(directory),
            }
            if case == "scheduler":
                output = output.rename(directory / "verified.jsonl")
                state["reports"] = [
                    json.loads(s) for s in output.read_text().splitlines()
                ]
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            state = {
                "phase": "failed",
                "run": run_id,
                "case": case,
                "error": str(error),
                "file": str(directory),
            }
        with self.lock:
            self.state = state


class ReviewHandler(BaseHTTPRequestHandler):
    def send_body(self, code, body, kind="application/json"):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def allowed_host(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def do_GET(self):
        if not self.allowed_host():
            self.send_body(403, "{}")
        elif self.path == "/":
            self.send_body(200, render(self.server.token), "text/html")
        elif self.path == "/state":
            with self.server.lock:
                self.send_body(200, json.dumps(self.server.state))
        else:
            self.send_body(404, "{}")

    def do_POST(self):
        server = self.server
        if (
            not self.allowed_host()
            or self.headers.get("Origin") != f"http://127.0.0.1:{server.server_port}"
            or self.headers.get("X-Review-Token") != server.token
        ):
            return self.send_body(403, "{}")
        if self.path not in ("/replay/arrowflow", "/replay/scheduler"):
            return self.send_body(404, "{}")
        case = self.path.split("/")[-1]
        with server.lock:
            if server.state["phase"] == "running":
                return self.send_body(409, '{"error":"A replay is already running."}')
            run_id = uuid.uuid4().hex
            server.state = {"phase": "running", "case": case, "run": run_id}
            threading.Thread(
                target=server.run_case, args=(case, run_id), daemon=True
            ).start()
        self.send_body(202, json.dumps({"run": run_id}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--modal-python",
        default=sys.executable,
        help="Python environment with the Modal CLI",
    )
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export:
        args.export.write_text(render())
    else:
        with ReviewServer(args.port, args.modal_python) as server:
            print(f"http://127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()
