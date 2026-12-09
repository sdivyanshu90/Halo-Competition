set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
base=b33183caa566f75af85d7d9d71b53f28ac91bd47
row=qwen3-4b-data-processing-cpu16
mkdir -p /tmp/arrowflow-tree
cd /tmp/arrowflow-tree
git init -q
git fetch -q --depth=1 https://github.com/whitecircle/halo.git "$base"
git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$base"
export PYTHONPATH="$PWD"
python3 -c 'import os,platform,halo; from pathlib import Path; print("source",halo.__file__,platform.platform(),"allowed CPUs",len(os.sched_getaffinity(0))); assert Path(halo.__file__).resolve().is_relative_to(Path.cwd())'
git status --short
driver=scripts/benchmarks/reference/compare.py
out=/tmp/arrowflow-results
python3 "$driver" show "$row"
set +e
python3 "$driver" run "$row" --base "$base" --repeats 3 --root /tmp/arrowflow-scratch --out "$out"
rc=$?
if test -f "$out/result.json"; then
    python3 "$driver" report "$out"
    python3 - "$out/result.json" <<'PY'
import base64,gzip,hashlib,pathlib,sys
data=pathlib.Path(sys.argv[1]).read_bytes()
print('ARROWFLOW_SHA256', hashlib.sha256(data).hexdigest())
encoded=base64.b64encode(gzip.compress(data)).decode()
for offset in range(0,len(encoded),768):
    print('ARROWFLOW_RESULT',offset,encoded[offset:offset+768])
PY
fi
exit "$rc"
