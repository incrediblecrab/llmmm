#!/usr/bin/env bash
# Runs inside a Hugging Face Job started by cloud/hf_job.py, from a clone of the repository at the launched commit.
# The private backup is mounted read-only at $BACKUP and the output bucket read-write at $OUT's parent; the job holds
# no token. Writes job.log as it goes, then copies every new or changed file under results/ and training/ and a
# receipt.json into $OUT, also when a step fails.
set -euo pipefail
cd "$(dirname "$0")/.."  # model/
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
export START STEP
START=$(date -u +%FT%TZ)
STEP=start
step() { STEP=$1; echo "== $(date -u +%FT%TZ) $1"; }

finish() {
  code=$?
  echo "== $(date -u +%FT%TZ) finished with exit $code during: $STEP"
  mkdir -p "$OUT/files"
  git ls-files -z --others --modified -- results training | tar --null -T - -cf - | tar -xf - -C "$OUT/files" || true
  pip freeze > "$OUT/pip-freeze.txt" 2>/dev/null || true
  python - "$code" <<'EOF' || true
import json, os, platform, subprocess, sys
receipt = {
    "exit_code": int(sys.argv[1]), "failed_step": None if sys.argv[1] == "0" else os.environ.get("STEP"),
    "started": os.environ["START"], "finished": subprocess.run(["date", "-u", "+%FT%TZ"], capture_output=True, text=True).stdout.strip(),
    "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "experiment": os.environ["EXPERIMENT"], "units": os.environ["UNITS"].split(),
    "backup_revision": os.environ["BACKUP_REVISION"], "image": os.environ["JOB_IMAGE"], "flavor": os.environ["JOB_FLAVOR"],
    "cpus": os.cpu_count(), "python": platform.python_version(), "platform": platform.platform(),
}
with open(os.path.join(os.environ["OUT"], "receipt.json"), "w") as handle:
    json.dump(receipt, handle, indent=2)
EOF
}
trap finish EXIT

step install
pip install -q --index-url https://download.pytorch.org/whl/cpu torch
pip install -q -e '.[dev]' 'huggingface-hub>=1.0'  # the hub client is for scripts/private_backup.py

step restore
args=()
for unit in $UNITS; do args+=(--unit "$unit"); done
python scripts/private_backup.py restore .. --from "$BACKUP" "${args[@]}"

step gate
python -m ingredient_model.cli gate

step train
threads=$(nproc)
OMP_NUM_THREADS=$threads VECLIB_MAXIMUM_THREADS=$threads python -u -m ingredient_model.cli sweep "$EXPERIMENT"
step finished
