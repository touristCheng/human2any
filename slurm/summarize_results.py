#!/usr/bin/env python3
"""Summarize every experiment in a sim eval results root, e.g. to compare with the paper.

usage: summarize_results.py [RESULTS_ROOT] [--seeds 0:50] > summary.txt

RESULTS_ROOT (default: eval_results/) holds the --save_dir of each experiment, as written by the
jobs of make_eval_jobs.py: <exp-name>/<task_domain>_<task_name>/trial_<seed>_<time>/result_*.txt.
A seed counts only once it has such a result file. Per task it prints the seeds with a result, the
success rate and the seeds without a result: those still in the queue (squeue), and the others,
which slurm/resubmit_missing.py reruns. A seed that ran more than once counts once, with the trial
that started first (by the time in its dir name), whatever its outcome; for those tasks the rate
over all trials, which count_results.py reports, is printed too.
"""

import argparse
import getpass
import subprocess
from collections import defaultdict
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]


def queued_jobs():
    """Job name -> state (PENDING, RUNNING, ...) of the user's queued jobs; None if squeue fails."""
    try:
        proc = subprocess.run(["squeue", "-h", "-u", getpass.getuser(), "-o", "%j %T"],
                              capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return dict(line.split(maxsplit=1) for line in proc.stdout.splitlines() if " " in line)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_root", nargs="?", type=Path, default=REPO_DIR / "eval_results")
    parser.add_argument("--seeds", default="0:50", help="seeds expected per task, START:STOP")
    args = parser.parse_args()
    seeds = set(range(*[int(x) for x in args.seeds.split(":")]))
    if not args.results_root.is_dir():
        parser.error(f"no results dir {args.results_root}")

    commit = subprocess.run(["git", "-C", str(REPO_DIR), "log", "-1", "--format=%h %ad", "--date=short"],
                            capture_output=True, text=True).stdout.strip()
    print(f"code: {REPO_DIR} at {commit or 'unknown commit'}")
    print(f"results: {args.results_root.resolve()}")
    queued = queued_jobs()
    if queued is None:
        print("squeue failed: seeds still in the queue are listed as not in the queue")
        queued = {}

    for exp in sorted(p for p in args.results_root.iterdir() if p.is_dir()):
        tasks = sorted(p for p in exp.iterdir() if p.is_dir())
        if not tasks:
            continue
        print(f"\n{exp.name}")
        print(f"  {'task':32s} {'seeds':>7s} {'success':>8s}")
        rates = []
        for task in tasks:
            results = defaultdict(list)  # seed -> (start time, success) of each of its trials
            for result in task.glob("trial_*/result_*.txt"):
                _, seed, start = result.parent.name.split("_", 2)  # trial_<seed>_<MMDD_HHMMSS>
                results[int(seed)].append((start, result.name == "result_True.txt"))
            firsts = [min(trials, key=lambda t: t[0])[1] for trials in results.values()]
            rate = f"{sum(firsts) / len(firsts):8.2f}" if firsts else f"{'-':>8s}"
            if firsts:
                rates.append(sum(firsts) / len(firsts))
            reruns = sum(len(trials) > 1 for trials in results.values())
            all_trials = [ok for trials in results.values() for _, ok in trials]
            note = (f"  (ran more than once: {reruns}, counted once each; all {len(all_trials)} trials: "
                    f"{sum(all_trials) / len(all_trials):.2f})") if reruns else ""
            print(f"  {task.name:32s} {len(results):>3d}/{len(seeds):<3d} {rate}{note}")

            # seeds without a result, by queue state
            waiting = defaultdict(list)
            for seed in sorted(seeds - set(results)):
                state = queued.get(f"{exp.name}_{task.name}_{seed}")
                waiting[f"in the queue ({state})" if state else "not in the queue"].append(seed)
            for where, missing in waiting.items():
                print(f"      no result, {where}: seeds {' '.join(map(str, missing))}")
        if rates:
            print(f"  {'mean over tasks':32s} {'':7s} {sum(rates) / len(rates):8.2f}")


if __name__ == "__main__":
    main()
