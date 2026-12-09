"""Score-facing inference for pilot prompts using local vLLM or the hosted OpenRouter API.

Example: python -m projects.track_pilots.predict prompts.jsonl predictions.jsonl
--model ADAPTER_NAME --server local --seed 73. Only evaluation messages are accepted.
"""

import argparse
import json
import os
from pathlib import Path
from urllib.request import Request, build_opener

from .__main__ import indexed
from .cases import canonical
from .foundry import NoRedirect


def api_messages(row):
    if len(row["messages"]) != 1 or row["messages"][0]["role"] != "user":
        raise ValueError("expected one evaluation prompt without an answer")
    content = row["messages"][0]["content"]
    if isinstance(content, list):
        parts = []
        for part in content:
            if part["type"] == "text":
                parts.append({"type": "text", "text": part["text"]})
            elif part["type"] == "image":
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + part["base64"]},
                    }
                )
            else:
                raise ValueError("unsupported content part")
        content = parts
    return [
        {
            "role": "system",
            "content": "Answer with one JSON object using exactly the requested fields.",
        },
        {"role": "user", "content": content},
    ]


def predict(path, output, server, model, seed, limit, max_tokens):
    if max_tokens < 1 or (limit is not None and limit < 1):
        raise ValueError("positive token and row limits required")
    prompts = list(indexed(path).values())
    if limit is not None:
        prompts = prompts[:limit]
    messages = [(row["id"], api_messages(row)) for row in prompts]
    headers = {"Content-Type": "application/json"}
    url = "http://127.0.0.1:8000/v1/chat/completions"
    if server == "openrouter":
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers["Authorization"] = "Bearer " + os.environ["OPENROUTER_API_KEY"]
    with output.open("x") as dest:
        for key, conversation in messages:
            payload = {
                "model": model,
                "messages": conversation,
                "max_tokens": max_tokens,
                "seed": seed,
                "temperature": 0.2,
                "top_p": 0.95,
                "response_format": {"type": "json_object"},
            }
            request = Request(url, headers=headers, data=canonical(payload).encode())
            with build_opener(NoRedirect()).open(request, timeout=90) as response:
                result = json.load(response)
            choice = result["choices"][0]
            raw = choice["message"].get("content")
            try:
                answer = json.loads(raw)
            except (ValueError, TypeError):
                answer = None
            print(
                canonical(
                    {
                        "id": key,
                        "answer": answer,
                        "raw": raw,
                        "model": result["model"],
                        "server": server,
                        "seed": seed,
                        "max_tokens": max_tokens,
                        "finish_reason": choice.get("finish_reason"),
                        "usage": result.get("usage"),
                    }
                ),
                file=dest,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", choices=("local", "openrouter"), default="local")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()
    predict(
        args.prompts,
        args.output,
        args.server,
        args.model,
        args.seed,
        args.limit,
        args.max_tokens,
    )
