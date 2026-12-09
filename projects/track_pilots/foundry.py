"""Sample one development CounterProof pair and verify each teacher answer locally."""

import argparse
import json
import os
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener

from . import counterproof
from .cases import canonical

TEACHERS = {
    "nebius": (
        "https://api.tokenfactory.nebius.com/v1/chat/completions",
        "NEBIUS_API_KEY",
    ),
    "openrouter": (
        "https://openrouter.ai/api/v1/chat/completions",
        "OPENROUTER_API_KEY",
    ),
}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def post(url, token, payload):
    request = Request(
        url,
        data=canonical(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + token,
        },
    )
    with build_opener(NoRedirect()).open(request, timeout=75) as response:
        return json.load(response)


def sample(provider, model, world, output):
    url, variable = TEACHERS[provider]
    token = os.environ[variable]
    with output.open("x") as stream:
        for case in counterproof.cases(world):
            response = post(
                url,
                token,
                {
                    "model": model,
                    "temperature": 0,
                    "max_tokens": 256,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {
                            "role": "user",
                            "content": "Return only a JSON object. " + case.prompt,
                        }
                    ],
                },
            )
            raw = response["choices"][0]["message"]["content"]
            try:
                answer = json.loads(raw)
            except (TypeError, ValueError):
                answer = None
            row = {
                "id": case.id,
                "group": case.group,
                "provider": provider,
                "model": response["model"],
                "raw_answer": raw,
                "answer": answer,
                "valid": case.accepts(answer),
                "usage": response.get("usage"),
                "finish_reason": response["choices"][0].get("finish_reason"),
            }
            print(canonical(row), file=stream, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=TEACHERS)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--world", type=int, default=0)
    args = parser.parse_args()
    sample(args.provider, args.model, args.world, args.output)
