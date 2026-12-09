"""Collect one explicitly licensed, version-pinned release document through Firecrawl."""

import argparse
import hashlib
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from .cases import canonical
from .foundry import post


def collect(url, license_id):
    # Pin a GitHub blob to its commit so a case can be regenerated later.
    uri = urlsplit(url)
    if (
        uri.scheme != "https"
        or uri.netloc != "github.com"
        or uri.query
        or uri.fragment
        or not re.fullmatch(r"/[\w.-]+/[\w.-]+/blob/[0-9a-f]{40}/[\w./-]+", uri.path)
    ):
        raise ValueError("supply an immutable HTTPS GitHub blob URL")
    if not license_id.strip():
        raise ValueError("supply the verified source license")
    result = post(
        "https://api.firecrawl.dev/v2/scrape",
        os.environ["FIRECRAWL_API_KEY"],
        {"url": url, "formats": ["markdown"], "onlyMainContent": True},
    )
    body = result["data"]["markdown"]
    if not result.get("success") or not body.strip():
        raise ValueError("scrape produced no document")
    return {
        "source": url,
        "license": license_id,
        "text": body,
        "sha256": hashlib.sha256(body.encode()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("license")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        print(canonical(collect(args.url, args.license)), file=stream)
