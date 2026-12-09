"""Run a pinned GGUF baseline via a local llama.cpp server."""

import argparse
import json
from pathlib import Path
import subprocess
from time import monotonic, sleep, time_ns
from urllib.error import URLError
from urllib.request import Request, urlopen

from .io import digest, json_line, read_rows


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("server", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("prompts", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seed", type=int, default=73)
    cli.add_argument("--port", type=int, default=18491)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--request-timeout", type=float, default=300)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    address = f"http://127.0.0.1:{args.port}"
    prompts = list(read_rows(args.prompts))
    previous = list(read_rows(args.output)) if args.resume else []
    if [row["id"] for row in previous] != [row["id"] for row in prompts[:len(previous)]]:
        raise ValueError("existing responses must be a prefix of this prompt set")
    logfile = args.output.with_suffix(f".server-{len(previous)}-{time_ns()}.log")
    if args.output.exists() and not args.resume:
        raise ValueError("prediction output already exists")
    start = monotonic()
    counters = {key: sum(row["inference"][key] for row in previous)
                for key in ("prompt_tokens", "completion_tokens")}
    with logfile.open("x") as log, subprocess.Popen([
        str(args.server.resolve()), "--model", str(args.model.resolve()), "--host", "127.0.0.1",
        "--port", str(args.port), "--ctx-size", "4096", "--parallel", "1", "--n-gpu-layers", "0",
        "--threads", str(args.threads),
    ], stdout=log, stderr=log) as process:
        try:
            deadline = monotonic() + 120
            while monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited, see {logfile}")
                try:
                    with urlopen(address + "/health", timeout=1) as response:
                        if response.status == 200 and process.poll() is None:
                            break
                except URLError:
                    sleep(0.2)
            else:
                raise RuntimeError(f"llama-server did not become ready, see {logfile}")

            def replies():
                for index, row in enumerate(prompts[len(previous):], len(previous)):
                    tick = monotonic()
                    body = {"messages": row["messages"], "max_tokens": 480,
                            "temperature": 0, "seed": args.seed}
                    request = Request(address + "/v1/chat/completions",
                                      data=json.dumps(body).encode(),
                                      headers={"Content-Type": "application/json"})
                    try:
                        with urlopen(request, timeout=args.request_timeout) as response:
                            payload = json.load(response)
                    except (URLError, TimeoutError) as error:
                        print(f"{index + 1}/{len(prompts)} {row['id']} transport failure", flush=True)
                        yield {"id": row["id"], "response": None, "inference": {
                            **dict.fromkeys(counters, 0), "seconds": round(monotonic()-tick, 4),
                            "stop": type(error).__name__,
                        }}
                        if process.poll() is not None:
                            raise RuntimeError(f"llama-server stopped, see {logfile}") from error
                        continue
                    choice, = payload["choices"]
                    inference = {key: payload["usage"][key] for key in counters}
                    inference.update(seconds=round(monotonic()-tick, 4), stop=choice["finish_reason"])
                    for key in counters:
                        counters[key] += inference[key]
                    print(f"{index + 1}/{len(prompts)} {row['id']}", flush=True)
                    yield {"id": row["id"], "response": choice["message"]["content"], "inference": inference}
            with args.output.open("a" if args.resume else "x", encoding="utf-8") as output:
                for reply in replies():
                    output.write(json_line(reply) + "\n")
                    output.flush()
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
    print(json.dumps({"prompts_sha256": digest(prompts), "tasks": len(prompts), "temperature": 0,
                      "seed": args.seed, "max_tokens": 480, "seconds": monotonic()-start, **counters}))


if __name__ == "__main__":
    main()
