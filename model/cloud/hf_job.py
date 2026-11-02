"""Train an experiment file on Hugging Face Jobs instead of this machine.

    keychain-env run -- .venv/bin/python -m cloud.hf_job experiments/train-v2-20260909.yaml --dry-run
    keychain-env run -- .venv/bin/python -m cloud.hf_job experiments/train-v2-20260909.yaml --flavor cpu-upgrade

The job clones the public repository at the current commit, so that commit must be pushed and the tracked tree clean.
It mounts the private backup read-only, pinned to its current revision, and restores only the units training needs
with `scripts/private_backup.py restore --from`, which checks every file against the manifest. `cloud/hf_train.sh`
then runs `im gate` and `im sweep` and writes the log, every new or changed file under `results/` and `training/`,
and a receipt to `hf://buckets/<bucket>/<label>/`. The bucket is created private if it does not exist and the launch
refuses if it is not private. The job gets no token: Hugging Face mounts both volumes for the account that launched it.

A launch spends the account's prepaid Jobs credit; `--dry-run` prints the configuration and submits nothing.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml
from huggingface_hub import HfApi, Volume

from scripts.private_backup import REPO as BACKUP

MODEL = Path(__file__).resolve().parent.parent
REMOTE = "https://github.com/incrediblecrab/llmmm.git"
BUCKET = "incrediblecrab/llmmm-runs"
IMAGE = "python:3.13-slim"
UNITS = ("model/data/cache", "model/data/catalog", "model/data/graphs", "model/data/hf_cache", "model/data/recipes",
         "prior-study/data")


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(MODEL), *args], capture_output=True, text=True, check=True).stdout.strip()


def pushed_commit(strict: bool) -> str:
    """The commit the job will clone; refuse local edits or unpushed commits, which the job would silently lack."""
    commit = git("rev-parse", "HEAD")
    git("fetch", "-q", "origin")
    problems = []
    if git("status", "--porcelain", "--untracked-files=no"):
        problems.append("tracked files have uncommitted changes")
    if subprocess.run(["git", "-C", str(MODEL), "merge-base", "--is-ancestor", commit, "origin/main"]).returncode:
        problems.append(f"{commit[:12]} is not on origin/main")
    for problem in problems:
        print(("refusing to launch: " if strict else "warning: ") + problem + "; the job clones what GitHub has")
    if problems and strict:
        sys.exit(2)
    return commit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="experiment file relative to model/, e.g. experiments/train-v2-20260909.yaml")
    parser.add_argument("--flavor", default="cpu-upgrade", help="see `hf jobs hardware`; training here is CPU-only")
    parser.add_argument("--timeout", default="4h", help="the job is stopped after this, e.g. 90m or 4h")
    parser.add_argument("--unit", action="append", help=f"backup unit to restore (repeatable); default {', '.join(UNITS)}")
    parser.add_argument("--dry-run", action="store_true", help="print the job and submit nothing")
    args = parser.parse_args()

    experiment = (MODEL / args.experiment).resolve()
    if not experiment.is_file() or MODEL not in experiment.parents:
        sys.exit(f"no experiment file at model/{args.experiment}")
    relative = str(experiment.relative_to(MODEL))
    name = yaml.safe_load(experiment.read_text())["name"]
    commit = pushed_commit(strict=not args.dry_run)

    api = HfApi()
    backup = api.dataset_info(BACKUP)
    if not backup.private:
        sys.exit(f"{BACKUP} is not private")
    try:
        bucket_private = api.bucket_info(BUCKET).private
    except Exception:
        bucket_private = None
    if bucket_private is False:
        sys.exit(f"refusing to launch: bucket {BUCKET} is not private")

    label = f"{name}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
    units = args.unit or list(UNITS)
    env = {"EXPERIMENT": relative, "UNITS": " ".join(units), "BACKUP": "/backup", "BACKUP_REVISION": backup.sha,
           "OUT": f"/out/{label}", "JOB_IMAGE": IMAGE, "JOB_FLAVOR": args.flavor}
    bootstrap = ("set -euo pipefail; apt-get update -qq; "
                 "apt-get install -y -qq --no-install-recommends git zstd ca-certificates >/dev/null; "
                 f"git clone -q {REMOTE} /work; cd /work; git checkout -q {commit}; exec bash model/cloud/hf_train.sh")
    volumes = [Volume(type="dataset", source=BACKUP, mount_path="/backup", revision=backup.sha),
               Volume(type="bucket", source=BUCKET, mount_path="/out")]

    print(f"experiment  {relative} ({name})\ncommit      {commit}\nbackup      {BACKUP}@{backup.sha[:12]} -> /backup (read-only)"
          f"\nunits       {' '.join(units)}\noutput      hf://buckets/{BUCKET}/{label}/"
          + ("" if bucket_private else " (bucket will be created private)")
          + f"\nhardware    {args.flavor}, timeout {args.timeout}, image {IMAGE}")
    if args.dry_run:
        print("dry run: nothing submitted")
        return 0
    if bucket_private is None:
        api.create_bucket(BUCKET, private=True)
        if not api.bucket_info(BUCKET).private:
            sys.exit(f"bucket {BUCKET} was created but is not private; not launching")
    job = api.run_job(image=IMAGE, command=["bash", "-c", bootstrap], env=env, flavor=args.flavor, timeout=args.timeout,
                      name=label, labels={"experiment": name}, volumes=volumes)
    print(f"job         {job.id}\nfollow      hf jobs logs {job.id}\nurl         {job.url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
