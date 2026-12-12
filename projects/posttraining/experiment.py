"""Dispatch a portfolio command to the runner from that family's measured Halo branch."""

import runpy
import sys
from pathlib import Path

RUNNERS = {"gpt": "experiment_gpt.py", "inkling": "experiment_inkling.py", "muse": "experiment_muse.py"}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in RUNNERS:
        help_text = "Usage: python experiment.py {gpt,inkling,muse} [options]\nUse FAMILY --help for runner flags."
        stream = sys.stdout if sys.argv[1:] in (["-h"], ["--help"]) else sys.stderr
        stream.write(help_text + "\n")
        return 0 if stream is sys.stdout else 2
    path = Path(__file__).resolve().with_name(RUNNERS[sys.argv[1]])
    runpy.run_path(str(path), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
