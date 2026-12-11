#!/usr/bin/env python3
"""Group sim eval trials by the arguments and the eval script they ran with.

usage: runs_by_args.py RESULTS_DIR [RESULTS_DIR ...] [--flag GLOB]

Each trial dir holds args.txt (the eval's argparse namespace) and a copy of the eval script. Per
task (the same task dir name across all RESULTS_DIRs), the trials with a result are grouped by
results dir, arguments (except seed and save_dir) and the sha256 of the script copy. Each group is
printed with its start times, trials, seeds and success rate, followed by the arguments that differ
between the groups. Use it to see which configuration and code the trials of a dir ran with, e.g.
the original batch_test dir, where several experiments share one dir, against eval_results/ours.
"""

import argparse
import ast
import hashlib
from collections import defaultdict
from fnmatch import fnmatch
from pathlib import Path

IGNORED = {"seed", "save_dir"}


def read_args(path):
    """Argument -> repr of its value, from args.txt (str(argparse.Namespace(...)))."""
    call = ast.parse(path.read_text().strip(), mode="eval").body
    return {kw.arg: ast.unparse(kw.value) for kw in call.keywords if kw.arg not in IGNORED}


def script_id(trial):
    scripts = sorted(trial.glob("*.py"))
    if not scripts:
        return "no script copy"
    return f"{scripts[0].name} {hashlib.sha256(scripts[0].read_bytes()).hexdigest()[:8]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dirs", nargs="+", type=Path)
    parser.add_argument("--flag", default="*", help="glob on the trial dir suffix (start time MMDD_HHMMSS)")
    args = parser.parse_args()

    groups = defaultdict(lambda: defaultdict(list))  # task -> (dir, args, script) -> [(start, seed, ok)]
    no_args = defaultdict(int)  # results dir -> trials with a result but without args.txt
    for results_dir in args.results_dirs:
        if not results_dir.is_dir():
            parser.error(f"no results dir {results_dir}")
        for trial in results_dir.glob("*/trial_*"):
            if not fnmatch(trial.name.split("_", 2)[-1], args.flag):
                continue
            results = list(trial.glob("result_*.txt"))
            if not results:
                continue
            if not (trial / "args.txt").exists():
                no_args[results_dir.name] += 1
                continue
            key = (results_dir.name, tuple(sorted(read_args(trial / "args.txt").items())), script_id(trial))
            _, seed, start = trial.name.split("_", 2)
            groups[trial.parent.name][key].append((start, int(seed), results[0].name == "result_True.txt"))

    for dir_name, n in no_args.items():
        print(f"{dir_name}: {n} trials with a result but no args.txt, left out")
    for task in sorted(groups):
        print(f"\n{task}")
        keys = sorted(groups[task], key=lambda k: min(t[0] for t in groups[task][k]))
        for i, (dir_name, _, script) in enumerate(keys):
            trials = groups[task][keys[i]]
            starts = sorted(t[0] for t in trials)
            rate = sum(t[2] for t in trials) / len(trials)
            print(f"  [{i}] {dir_name}: {starts[0]} .. {starts[-1]}, {len(trials)} trials, "
                  f"{len({t[1] for t in trials})} seeds, success {rate:.2f}  ({script})")
        values = [dict(k[1]) for k in keys]
        for name in sorted(set().union(*values)):
            per_group = [v.get(name, "(absent)") for v in values]
            if len(set(per_group)) > 1:
                print(f"      {name}: " + "  ".join(f"[{i}] {v}" for i, v in enumerate(per_group)))


if __name__ == "__main__":
    main()
