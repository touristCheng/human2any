#!/usr/bin/env python3
"""Print the success rate of every task in a sim eval results dir.

usage: count_results.py RESULTS_DIR [--seeds 0:50] [--flag GLOB]

RESULTS_DIR is an eval --save_dir, e.g. eval_results/ours; each {task_domain}_{task_name}
subdir holds trial_{seed}_{time}/result_{True,False}.txt.
"""
import argparse
import os.path
from fnmatch import fnmatch
from glob import glob


def trial_results(root_dir, task_dir, flag="*", name="result_*.txt"):
	"""Result files of the trials whose start time (trial_<seed>_<MMDD_HHMMSS>) matches flag."""
	return [p for p in glob(f"{root_dir}/{task_dir}/trial_*/{name}")
			if fnmatch(os.path.basename(os.path.dirname(p)).split("_", 2)[-1], flag)]


def check_results(root_dir, task_dir, flag="*", all_seeds=None):
	if all_seeds is None:
		all_seeds = list(range(50))
	all_trials = trial_results(root_dir, task_dir, flag)
	all_succ_trials = trial_results(root_dir, task_dir, flag, "result_True.txt")
	success_rate = float(len(all_succ_trials)) / len(all_trials)

	finished_ids = [int(os.path.basename(os.path.dirname(x)).split("_")[1]) for x in all_trials]

	remaining_ids = sorted(set(all_seeds) - set(finished_ids))

	print(f"Total trials: {len(finished_ids)} - Success rate: {success_rate:.2f}")
	print(f"Remaining ids: {remaining_ids}")


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("results_dir")
	parser.add_argument("--seeds", default="0:50", help="seeds expected per task, START:STOP")
	parser.add_argument("--flag", type=str, default="*", help="glob on the trial dir suffix (run timestamp)")
	args = parser.parse_args()

	all_seeds = list(range(*[int(x) for x in args.seeds.split(":")]))
	task_dirs = sorted(os.path.basename(os.path.dirname(p)) for p in glob(f"{args.results_dir}/*/trial_*"))
	for task_dir in sorted(set(task_dirs)):
		if not trial_results(args.results_dir, task_dir, args.flag):
			continue
		print(f"{args.results_dir} - {task_dir}")
		check_results(args.results_dir, task_dir, flag=args.flag, all_seeds=all_seeds)


if __name__ == "__main__":
	main()
