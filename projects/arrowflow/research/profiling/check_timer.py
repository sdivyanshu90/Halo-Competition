"""Measure cProfile perturbation of the pinned pure-Python mixed-type scan."""
import argparse
import ast
import cProfile
import hashlib
import json
import platform
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path, help="datasets 5.0.1 src/datasets/utils/json.py")
args = parser.parse_args()
source = args.source.read_bytes()
# Load only this self-contained function. The unrelated JSON codecs import pandas.
tree = ast.parse(source)
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
            and n.name == "find_mixed_struct_types_field_paths")
scope = {}
exec(compile(ast.Module(body=[node], type_ignores=[]), str(args.source), "exec"), scope)
scan = scope[node.name]
ids = [list(range(900)) for _ in range(512)]
masks = [[1] * 900 for _ in range(512)]
runs = []
for instrumented in (False, True, True, False, False, True):
    profile = cProfile.Profile(timer=time.process_time)
    start = time.perf_counter()
    if instrumented:
        profile.enable()
    assert scan(ids, allow_root=True) == scan(masks, allow_root=True) == []
    if instrumented:
        profile.disable()
    runs.append(dict(profiled=instrumented, seconds=time.perf_counter() - start))
print(json.dumps(dict(python=platform.python_version(), source_sha256=hashlib.sha256(source).hexdigest(),
                      rows=len(ids), tokens_per_row=900, columns=2, runs=runs), indent=2))
