#!/usr/bin/env python3
"""Resubmit the eval jobs that have no result, e.g. after they were preempted on a shared partition.

usage: resubmit_missing.py EXP_NAME [EXP_NAME ...] [--submit] [--sbatch=OPTION ...]

Goes through the job scripts that make_eval_jobs.py wrote to slurm/jobs/<exp-name>/. A job is
missing if its --save_dir has no trial_<seed>_*/result_*.txt for its task (whatever its logs say)
and it is not in the queue. Each missing job is listed with the state SLURM recorded for its last
run (sacct): PREEMPTED or CANCELLED jobs only need a rerun, OUT_OF_MEMORY or TIMEOUT ones more
memory or time (e.g. --sbatch=--mem-per-gpu=10G), FAILED ones a look at their .err log first.
Without --submit nothing is submitted. Trial dirs left without a result are ignored by the counts.
"""

import argparse
import getpass
import re
import subprocess
from glob import glob
from pathlib import Path

from summarize_results import queued_jobs

REPO_DIR = Path(__file__).resolve().parents[1]


def last_states():
    """Job name -> state of its last run in the past 30 days (sacct); None if sacct fails."""
    try:
        proc = subprocess.run(["sacct", "-u", getpass.getuser(), "-X", "-n", "-P", "-S", "now-30days",
                               "--format=JobName,State"], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    # in job id order, so a later run of the same job name overrides an earlier one
    return dict(line.split("|", 1) for line in proc.stdout.splitlines() if "|" in line)


def job_args(script):
    """--save_dir, --seed, --task_domain and --task_name of a job script."""
    text = script.read_text()
    return {key: re.search(rf"--{key} (\S+)", text).group(1)
            for key in ("save_dir", "seed", "task_domain", "task_name")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exp_names", nargs="+", help="e.g. ours baseline long_horizon scaling_3000")
    parser.add_argument("--submit", action="store_true", help="sbatch the missing jobs")
    parser.add_argument("--sbatch", action="append", default=[],
                        help="extra sbatch option for the resubmission, e.g. --sbatch=--mem-per-gpu=10G (repeatable)")
    parser.add_argument("--quiet", action="store_true", help="only the counts, not each missing job")
    args = parser.parse_args()

    queued = queued_jobs()
    if queued is None:
        parser.error("squeue failed; without the queue, jobs still pending or running would be resubmitted")

    missing = []
    for exp in args.exp_names:
        scripts = sorted(p for p in (REPO_DIR / "slurm" / "jobs" / exp).glob("*.sh") if p.name != "submit_all.sh")
        if not scripts:
            parser.error(f"no job scripts in slurm/jobs/{exp}/")
        n_done = n_queued = 0
        for script in scripts:
            a = job_args(script)
            if glob(f"{a['save_dir']}/{a['task_domain']}_{a['task_name']}/trial_{a['seed']}_*/result_*.txt"):
                n_done += 1
            elif script.stem in queued:
                n_queued += 1
            else:
                missing.append(script)
        print(f"{exp}: {len(scripts)} jobs, {n_done} with a result, {n_queued} in the queue, "
              f"{len(scripts) - n_done - n_queued} missing")

    states = last_states() if missing and not args.quiet else {}
    failed = 0
    for script in missing:
        if not args.quiet:
            state = "unknown (sacct failed)" if states is None else states.get(script.stem, "not found by sacct")
            print(f"  {script.stem}: last run {state}")
        if args.submit:
            out = subprocess.run(["sbatch", *args.sbatch, str(script)], capture_output=True, text=True)
            failed += out.returncode != 0
            message = (out.stdout or out.stderr).strip()
            if not args.quiet:
                print(f"      {message}")
            elif out.returncode != 0:
                print(f"  {script.stem}: {message}")
    if missing and args.submit:
        print(f"submitted {len(missing) - failed} jobs" + (f", {failed} failed to submit" if failed else ""))
    elif missing:
        print(f"{len(missing)} missing jobs; add --submit to sbatch them")


if __name__ == "__main__":
    main()
