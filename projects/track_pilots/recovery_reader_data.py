"""Generate training-only service capability statements for the separate reader adapter."""

import argparse
import json
import os
from pathlib import Path
from urllib.request import Request, build_opener

from .http_policy import NoRedirect

TOPICS = {
    "status": "whether the merchant exposes a definitive way to check whether an earlier operation completed. Positive: that capability exists. Negative: there is no way to query or retrieve the definitive outcome. Availability of data unrelated to outcome does not count.",
    "dedup": "whether reusing an original still-valid reference guarantees that a purchase cannot be executed a second time. Positive: further attempts are suppressed, collapsed, or guaranteed to cause at most one effect. Negative: a second attempt can lead to another effect or another charge even with the same still-valid reference.",
}


def generate(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for topic, meaning in TOPICS.items():
        for domain in (
            "payments",
            "reservations",
            "order-fulfillment",
            "transaction-processing",
        ):
            dest = directory / f"teacher-{topic}-{domain}.json"
            if dest.exists():
                continue
            prompt = f"Create 16 clearly labeled minimal sentence pairs of IT service capability descriptions in the {domain} domain. The capability is {meaning} Each pair consists of two short independent factual sentences, one that clearly asserts and one that clearly denies the capability. Each sentence must convey the assertion without any extra context. Vary wording across business, support and distributed-systems perspectives, including negated negations, vendor-specific nouns, unambiguous short fragments, and technical prose. Do not recommend actions, report actual transaction outcomes, introduce unrelated conditions, or use time measurements. Output a JSON object with key pairs, array of exactly 16 objects with string fields yes and no. No markdown."
            payload = {
                "model": "openai/gpt-4o-mini",
                "temperature": 0.9,
                "max_tokens": 2100,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": prompt}],
            }
            req = Request(
                "https://openrouter.ai/api/v1/chat/completions",
                data=json.dumps(payload).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
                },
            )
            with build_opener(NoRedirect()).open(req, timeout=75) as stream:
                response = json.load(stream)
            pairs = json.loads(response["choices"][0]["message"]["content"])["pairs"]
            if not 10 <= len(pairs) <= 20 or any(
                set(p) != {"yes", "no"}
                or not all(isinstance(t, str) and len(t) > 15 for t in p.values())
                for p in pairs
            ):
                raise ValueError("teacher returned invalid pairs")
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "topic": topic,
                        "pairs": pairs,
                        "model": response["model"],
                        "cost": response["usage"].get("cost"),
                    }
                )
            )
            tmp.replace(dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    generate(cli.parse_args().directory)
