import os.path
from glob import glob
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt


def gather_result(task_dir, all_ids):
	time_per_id = []
	res_per_id = []
	for id_ in all_ids:
		task_inst_dir = sorted(glob(f"{task_dir}/trial_{id_}_*"))[0]

		time_log = f"{task_inst_dir}/durations.json"
		if not os.path.exists(time_log):
			continue

		time_data = json.load(open(time_log))["cpu_time"]
		used_time = sum(time_data)
		time_per_id.append(used_time)

		res_log = glob(f"{task_inst_dir}/result_*.txt")[0]
		res = float(eval(open(res_log).read().strip()))
		res_per_id.append(res)

	# print(time_per_id)
	# print(res_per_id)

	return time_per_id, res_per_id

def draw_curve(time_list, res_list, fig=None, ax=None):
	assert len(time_list) == len(res_list)
	total_cnt = len(time_list)

	time_list = np.array(time_list)
	res_list = np.array(res_list)

	success_rates = []

	time_probe = np.linspace(0, 120, 10)
	for time_pb in time_probe:
		idx = time_list < time_pb
		good_cnt = np.sum(res_list[idx])
		success_rate_at_time = float(good_cnt) / total_cnt

		success_rates.append(success_rate_at_time)

	if ax is None:
		if fig is None:
			fig, ax = plt.subplots()
		else:
			ax = fig.gca()
	elif fig is None:
		fig = ax.figure

	ax.plot(time_probe, success_rates)
	ax.set_xticks(time_probe)
	ax.set_ylim(0, 1)

	return fig, ax


parser = argparse.ArgumentParser(
		description="Plot success rate against CPU time per task domain, one curve per results dir."
	)
parser.add_argument("--task_domain", type=int)
parser.add_argument("--task_name", type=str)
parser.add_argument("--flag", type=str, default="*")
parser.add_argument("--results_dirs", nargs="+", default=["eval_results/baseline", "eval_results/ours"],
                    help="eval --save_dir of each method")
args = parser.parse_args()


task_domains = ["pour_in_bowl", "hang_mug_tree", "prepare_table"]
task_names = ["task1", "task2", "task3"]


def plot_per_domain():
	for i in range(3):
		fig, ax = None, None
		
		for partition in args.results_dirs:
			merge_time_list = []
			merge_res_list = []

			for j in range(3):
				args.task_domain = i
				args.task_name = j
				task_domain = task_domains[int(args.task_domain)]
				task_name = task_names[int(args.task_name)]

				flag = args.flag
				print(f"{partition} - {task_domain} - {task_name}")

				root_dir = partition

				task_dir = f"{root_dir}/{task_domain}_{task_name}"
				task_ids = range(50)
				time_per_id, res_per_id = gather_result(task_dir=task_dir,
											 all_ids=task_ids)
				
				merge_time_list += time_per_id
				merge_res_list += res_per_id

			fig, ax = draw_curve(time_list=merge_time_list, 
						 res_list=merge_res_list, fig=fig, ax=ax)


			total_success = sum(merge_res_list)
			total_time = sum(merge_time_list)
			throughput = float(total_success) / total_time * 3600.

			print(f"total trial: {len(merge_res_list)} - total success: {total_success} - total time: {total_time}")
			print(f"throughput: {throughput}")


		file_name = f"plots/success_rate_curve_{task_domain}_{task_name}.png"
		save_dir = os.path.dirname(file_name)
		if save_dir:
			os.makedirs(save_dir, exist_ok=True)
		fig.savefig(file_name)
		plt.close(fig)


plot_per_domain()
