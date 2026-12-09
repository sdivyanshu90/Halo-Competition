"""Verify and unpack the two profiling bundles from an HF Jobs console log."""
import argparse
import base64
import hashlib
import io
from pathlib import Path
import tarfile


def unpack(log: Path, output: Path, name: str) -> None:
    chunks = {}
    digest = None
    for line in log.read_text().splitlines():
        if line.startswith(f"AF_HASH {name} "):
            digest = line.split()[2]
        elif line.startswith(f"AF_CHUNK {name} "):
            _, _, offset, payload = line.split()
            chunks[int(offset)] = payload
    parts = []
    length = 0
    for offset, payload in sorted(chunks.items()):
        if length != offset:
            raise ValueError(f"Missing {name} data at offset {length}")
        length += len(payload)
        parts.append(payload)
    blob = base64.b64decode("".join(parts), validate=True)
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch or missing bundle: {name}")
    dest = output / name
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        for member in archive:
            if not member.isfile() or Path(member.name).name != member.name:
                raise ValueError(f"Unexpected archive entry: {member.name}")
            (dest / member.name).write_bytes(archive.extractfile(member).read())
    print(name, digest, len(blob), "compressed bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("name", choices=["full", "workers"])
    args = parser.parse_args()
    unpack(args.log, args.out, args.name)
