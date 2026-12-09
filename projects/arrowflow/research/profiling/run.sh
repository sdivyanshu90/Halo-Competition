set -eu
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
base=b33183caa566f75af85d7d9d71b53f28ac91bd47
row=qwen3-4b-data-processing-cpu16
mkdir -p /tmp/arrowflow-tree /tmp/af-evidence/full /tmp/af-evidence/workers
cd /tmp/arrowflow-tree
git init -q
git fetch -q --depth=1 https://github.com/whitecircle/halo.git "$base"
git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$base"
export PYTHONPATH="$PWD"
python3 -c 'from pathlib import Path; import halo; print(halo.__file__); assert Path(halo.__file__).resolve().is_relative_to(Path.cwd())'
export_bundle() {
    python3 - "$1" <<'PY'
from pathlib import Path
import base64,gzip,hashlib,io,sys,tarfile
root=Path("/tmp/af-evidence")
folder=root/sys.argv[1]
buf=io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for f in sorted(folder.iterdir()):
        if f.is_file() and f.suffix in {".json",".yaml",".log"}:
            tar.add(f,arcname=f.name,recursive=False)
data=buf.getvalue()
print("AF_HASH",folder.name,hashlib.sha256(data).hexdigest())
encoded=base64.b64encode(data).decode()
for i in range(0,len(encoded),2000):
    print("AF_CHUNK",folder.name,i,encoded[i:i+2000])
PY
}
rc=0
python3 scripts/benchmarks/reference/compare.py measure "$row" --root /tmp/af-scratch --out /tmp/af-evidence/full || rc=$?
export_bundle full
test "$rc" = 0 || exit "$rc"
export HALO_DATASET_NUM_PROC=16 HALO_DATA_ROOT=/tmp/af-profile-home HF_DATASETS_CACHE=/tmp/af-profile-cache
python3 /tmp/af-workers.py /tmp/af-evidence/full/config.yaml /tmp/af-evidence/workers > /tmp/af-evidence/workers/bake.log 2>&1 || rc=$?
export_bundle workers
tail -c 1200 /tmp/af-evidence/workers/bake.log
exit "$rc"
