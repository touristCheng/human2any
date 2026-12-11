#!/usr/bin/env python3
"""Where the time of the sim eval trials goes, from the file times in their trial dirs.

usage: trial_times.py RESULTS_DIR [--flag GLOB]

RESULTS_DIR is an eval --save_dir, e.g. eval_results/ours, or batch_test of the original runs;
--flag selects trial dirs by the start time in their name, as in count_results.py (e.g. '05*').
Per task, over the trials with a result, the median and max minutes of
    setup    start (args.txt) -> scene built (init_0.png): imports, mimiclabs' import lock, assets
    episode  scene built -> result written: loading the samplers, then sampling, planning, execution
and of the skills' wall time in durations.json (part of the episode). Trials whose job is running
(squeue, job names as make_eval_jobs.py writes them) are listed with the stage of the running
attempt (their newest trial dir) and its minutes, and how many earlier attempts were killed.
"""

import argparse
import json
import statistics
import time
from collections import defaultdict
from fnmatch import fnmatch
from pathlib import Path

from summarize_results import queued_jobs


def mtime(path):
    return path.stat().st_mtime if path.exists() else None


def minutes(values):
    if not values:
        return f"{'-':>15s}"
    return f"{statistics.median(values) / 60:7.1f} {max(values) / 60:7.1f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--flag", default="*", help="glob on the trial dir suffix (start time MMDD_HHMMSS)")
    args = parser.parse_args()
    if not args.results_dir.is_dir():
        parser.error(f"no results dir {args.results_dir}")
    queued = queued_jobs() or {}
    now = time.time()

    print(f"{args.results_dir.resolve()}  (minutes: median max)")
    print(f"  {'task':32s} {'trials':>6s} {'setup':>15s} {'episode':>15s} {'skills':>15s}")
    for task in sorted(p for p in args.results_dir.iterdir() if p.is_dir()):
        setup, episode, skills = [], [], []
        unfinished = defaultdict(list)  # seed of a running job -> its trial dirs without a result
        for trial in sorted(task.glob("trial_*")):
            if not fnmatch(trial.name.split("_", 2)[-1], args.flag):
                continue
            start, scene = mtime(trial / "args.txt"), mtime(trial / "init_0.png")
            results = list(trial.glob("result_*.txt"))
            if results and start and scene:
                setup.append(scene - start)
                episode.append(mtime(results[0]) - scene)
                if (trial / "durations.json").exists():
                    durations = json.loads((trial / "durations.json").read_text())
                    # older eval versions wrote a list of per-skill seconds instead of {"wall_time": [...]}
                    skills.append(sum(durations["wall_time"] if isinstance(durations, dict) else durations))
            elif not results and start:
                seed = trial.name.split("_")[1]
                if queued.get(f"{args.results_dir.name}_{task.name}_{seed}") == "RUNNING":
                    unfinished[seed].append(trial)
        if setup or unfinished:
            print(f"  {task.name:32s} {len(setup):>6d} {minutes(setup)} {minutes(episode)} {minutes(skills)}")
        # the newest trial dir of a seed is the running attempt; older ones are attempts that were killed
        for seed, trials in sorted(unfinished.items(), key=lambda kv: int(kv[0])):
            trial = max(trials, key=lambda t: t.name.split("_", 2)[-1])
            start, scene = mtime(trial / "args.txt"), mtime(trial / "init_0.png")
            stage, since = ("episode", scene) if scene else ("setup", start)
            earlier = f", {len(trials) - 1} earlier attempts killed" if len(trials) > 1 else ""
            print(f"      running, seed {seed}: {stage} for {(now - since) / 60:.0f} min{earlier}")


if __name__ == "__main__":
    main()
