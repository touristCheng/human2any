import gc
import os
from datetime import datetime

import imageio.v2 as imageio
import numpy as np
import torch

# from robosuite import load_composite_controller_config
import argparse

from termcolor import cprint
import random
from PIL import Image

import time
import shutil
import json
import yaml


from human2any.utils.data_structure import Skill
from human2any.planning.joint_diffusion import load_diffusion_models

import robosuite
from human2any.planning.joint_diffusion import save_predictions
from human2any.planning.joint_diffusion_parallel import ParallelJointDiffusionPlanner
from human2any.planning.mplib_planner import MPLibPlanner
from human2any.utils.action_utils import pose_traj_to_action, get_controller_robot_pose
from human2any.utils.perception_utils import get_perception
from robosuite.controllers import load_controller_config
from human2any.utils.trajectory_interpolation import resample_pose_traj

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TASK_CONFIG = os.path.join(REPO_DIR, "configs", "sim_tasks.yaml")
DEFAULT_TASK_SUITE_DIR = os.path.join(REPO_DIR, "human2any", "envs", "human2any_suite")

def set_seed(seed: int = 0, deterministic: bool = True):
	# Python & NumPy
	random.seed(seed)
	os.environ["PYTHONHASHSEED"] = str(seed)
	np.random.seed(seed)

	# PyTorch (CPU & CUDA)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)

	# cuDNN / kernels
	if deterministic:
		torch.use_deterministic_algorithms(True)  # may raise on nondet ops
		torch.backends.cudnn.benchmark = False
		torch.backends.cudnn.deterministic = True
		# Optional but often helpful on Ampere+ to avoid TF32 variation
		torch.backends.cuda.matmul.allow_tf32 = False
		torch.backends.cudnn.allow_tf32 = False

		# For deterministic cuBLAS (matrix mult) on NVIDIA GPUs:
		# pick one of these workspace configs (set before CUDA context init)
		os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")  # or ":4096:8"
	else:
		torch.use_deterministic_algorithms(False)
		torch.backends.cudnn.benchmark = True  # faster, but non-deterministic

def create_task_env(args):

	import human2any.envs.mimiclabs_ext  # noqa: F401  registers the human2any problems and objects
	import mimiclabs.mimiclabs.envs.bddl_utils as BDDLUtils
	from mimiclabs.mimiclabs.envs.bddl_base_domain import TASK_MAPPING

	robot_names = ["Panda"]

	bddl_file_name = os.path.join(args.task_suite_dir, args.task_domain, f"{args.task_name}.bddl")

	if not os.path.exists(bddl_file_name):
		raise FileNotFoundError(f"BDDL file not found: {bddl_file_name}")

	# Parse the BDDL to get environment class
	parsed_problem = BDDLUtils.robosuite_parse_problem(bddl_file_name)
	env_class = TASK_MAPPING[parsed_problem["problem_name"]]
	env_name = env_class.__name__

	print(f"Found environment class: {env_name}")
	print(f"BDDL file: {bddl_file_name}")

	if args.control == "joint":
		# use absolute joint position control
		# config = load_composite_controller_config(controller="BASIC")
		# config["body_parts"]["right"]["type"] = "JOINT_POSITION"
		# config["body_parts"]["right"]["input_type"] = "absolute"
		# config["body_parts"]["left"]["type"] = "JOINT_POSITION"
		# config["body_parts"]["left"]["input_type"] = "absolute"
		config = None
	else:
		config = load_controller_config(default_controller="OSC_POSE")

	# Environment kwargs for MimicLabs tasks
	env_kwargs = {
		"bddl_file_name": bddl_file_name,
		"robots": robot_names,
		"has_renderer": False,  # No on-screen rendering
		"has_offscreen_renderer": True,  # Enable camera capture
		"camera_names": ["agentview", "birdview", "sideview"],  # We want agentview images
		"camera_heights": args.cam_h,
		"camera_widths": args.cam_w,
		"control_freq": 20,
		"horizon": 1000,
		"ignore_done": True,
		# "hard_reset": False,
		"controller_configs": config
	}


	print(f"Creating environment: {env_name}")
	print(f"Environment kwargs: {env_kwargs}")

	# Create environment
	try:
		env = robosuite.make(env_name, **env_kwargs)
		print("Environment created successfully!")
	except Exception as e:
		print(f"Error creating environment: {e}")
		raise

	return env

def construct_observation(scene_graph, obj_models):
	def transform_pts(pose, pts):
		ones = np.ones((len(pts), 1))
		pts_t = np.concatenate([pts, ones], axis=1)[..., None]  # (N, 4, 1)
		pts_t = pose[None] @ pts_t  # (N, 4, 1)
		return pts_t[:, :3, 0]

	scene = {}
	for k in scene_graph.keys():
		pose = scene_graph[k]  # (4, 4)
		pts = obj_models[k].pts  # (N, 3)
		pts_new = transform_pts(pose, pts)

		print(f"pts: {k}", pts_new.shape)
		scene[k] = pts_new

	return scene

def step_zero_actions(env, n_step):
	for _ in range(n_step):
		action = np.zeros((7, ))
		action[-1] = -1
		env.step(action)


def exec_with_osc_control(args, env, traj_segment, grip_segment,
								num_substeps, view_name="frontview"):
	images = []
	for i in range(len(traj_segment)):
		target_pose = traj_segment[i]
		grip_cmd = grip_segment[i]
		for _ in range(num_substeps):
			res = pose_traj_to_action(env,
									  target_pos=target_pose[:3, 3],
									  target_rot=target_pose[:3, :3],
									  ratio=args.control_limit_ratio)
			actions = res["action"]
			actions = actions.tolist() + [grip_cmd]

			obs, _, _, _ = env.step(actions)
			images.append(obs[f"{view_name}_image"][::-1])

			if res["path_len"] <= 2:
				break

	return images

def extend_motions(post_action_type, traj_segments: list, grip_segments: list,
				   reset_hand_orientation):
	assert post_action_type in ["stop", "up", "local_up", "reverse", "none"]
	if post_action_type == "stop":
		num_actions = 3
		traj_segment_release = traj_segments[-1][-1][None].repeat(repeats=num_actions, axis=0)
		grip_segment_release = [-1] * num_actions
		traj_segments.append(traj_segment_release)
		grip_segments.append(grip_segment_release)
	elif post_action_type == "up":
		num_release_actions = 3
		num_up_actions = 5

		last_pose = traj_segments[-1][-1][None].copy()
		assert last_pose.ndim == 3, last_pose.shape
		goal_pose = last_pose.copy()
		goal_pose[0, 2, 3] += 0.1

		up_traj = resample_pose_traj(traj=np.concatenate([last_pose, goal_pose], axis=0),
		                                  target_len=num_release_actions)
		release_traj = last_pose.repeat(repeats=num_release_actions, axis=0)

		traj_segment_release = np.concatenate([release_traj, up_traj], axis=0)
		grip_segment_release = [-1] * (num_release_actions + num_up_actions)
		traj_segments.append(traj_segment_release)
		grip_segments.append(grip_segment_release)

		pass
	elif post_action_type == "local_up":
		num_release_actions = 3
		num_up_actions = 5
		num_reset_actions = 5

		last_pose = traj_segments[-1][-1][None].copy()
		assert last_pose.ndim == 3, last_pose.shape
		goal_pose = last_pose.copy()
		goal_pose[0, :3, 3] -= 0.1 * last_pose[0, :3, 2]

		up_traj = resample_pose_traj(traj=np.concatenate([last_pose, goal_pose], axis=0),
		                              target_len=num_up_actions)

		# reset_goal_pose = goal_pose.copy()
		# reset_goal_pose[0, :3, :3] = reset_hand_orientation
		# reset_goal_pose[0, 2, 3] += 0.02
		# reset_traj = resample_pose_traj(
		# 	traj=np.concatenate([goal_pose, reset_goal_pose], axis=0),
		# 	target_len=num_reset_actions,
		# )

		release_traj = last_pose.repeat(repeats=num_release_actions, axis=0)

		traj_segment_release = np.concatenate([release_traj, up_traj], axis=0)
		grip_segment_release = [-1] * (num_release_actions + num_up_actions + num_reset_actions)
		traj_segments.append(traj_segment_release)
		grip_segments.append(grip_segment_release)

		pass
	elif post_action_type == "reverse":
		for traj_segm, grip_segm in zip(traj_segments[::-1], grip_segments[::-1]):
			traj_segments.append(traj_segm[::-1])
			grip_segments.append(grip_segm[::-1])
	else:
		pass

	return traj_segments, grip_segments

def execute_task(args, env, skill_desc, post_action_type,
				 n_samp, m_weights, disable_steering,
				 objects_of_interest, objects_to_ignore,
				 diffusion_models, horizons, normalizers, action_dim,
				 num_substeps, view_name, save_dir, save_interm_pred,
				 reset_hand_orientation, obj_model_cache,
				 tool_name="tool", target_name="target"):

	os.makedirs(save_dir, exist_ok=True)

	scene_graph, obj_models, init_q = get_perception(env=env, h=args.cam_h, w=args.cam_w,
	                                                 cam_names=["agentview", "frontview",
	                                                            "birdview", "sideview"],
	                                                 objects_of_interest=objects_of_interest,
	                                                 objects_to_ignore=objects_to_ignore,
	                                                 include_part_segmentation=(
	                                                     args.task_domain == "articulation"
	                                                 ),
	                                                 reusable_obj_models=obj_model_cache,
	                                                 )
	for name in objects_of_interest:
		obj_model_cache.setdefault(name, obj_models[name])

	scene = construct_observation(scene_graph, obj_models)

	robot_model = env.robots[0].robot_model
	base_pos = env.sim.data.get_body_xpos(robot_model.root_body)
	base_pose = np.eye(4)
	base_pose[:3, 3] = np.array(base_pos)
	
	motion_planner = MPLibPlanner(base_pose=base_pose, time_cost=0.1,
								  time_step=args.planning_time_step, scene_resolution=0.001)

	diffusion_planner = ParallelJointDiffusionPlanner(diffusion_models=diffusion_models,
													horizons=horizons,
													normalizers=normalizers,
													action_dim=action_dim,
													planner=motion_planner,
													n_planners=args.n_planners,
													save_intermdiate_samples=save_interm_pred,
													disable_steering=disable_steering,
													save_dir=save_dir)

	# n_samp = 1
	# m_weights = 4

	condition_cfg = []
	num_splits = []
	for k in range(len(diffusion_models)):
		if k == 0:
			nobs = np.array(scene[tool_name])[None].repeat(repeats=n_samp, axis=0)
			num_splits.append(1)
		elif k == 1:
			nobs = np.concatenate([scene[tool_name], scene[target_name]],
								  axis=0)[None].repeat(repeats=n_samp, axis=0)
			num_splits.append(2)
		else:
			raise NotImplementedError

		condition = torch.from_numpy(nobs).to("cuda").float()

		print("check condition shape: ", condition.shape)

		condition_cfg.append(condition)

	if torch.cuda.is_available():
		torch.cuda.synchronize()

	t0_wall = time.perf_counter()
	t0_cpu = time.process_time()

	plans, scores = diffusion_planner.sample(q0=init_q, skill_desc=skill_desc,
	                                         scene_graph=scene_graph,
	                                         obj_models=obj_models,
	                                         n_samples=n_samp, m_weights=m_weights,
	                                         condition_cfg=condition_cfg,
	                                         num_splits=num_splits,
	                                         w_cfg=1.0, w_cg=0.0, 
											 start_steer_T=args.start_steer_T,
	                                         )
	
	joint_names = [f"joint_{_}" for _ in range(7)]
	save_predictions(plans=plans, scores=scores, 
				  full_joint_names=joint_names, save_dir=save_dir)

	images = []
	# best_plan = plans[0]

	best_plan_idx = np.argmax(scores)
	best_plan = plans[best_plan_idx]

	grasp_grip_cmd = [-1] * 4 + [1] * 12
	task_grip_cmds = []

	for k in range(len(best_plan)):
		traj_segment = best_plan[k]
		if k % 4 == 0:
			grip_segment = [-1] * len(traj_segment)
		elif k % 4 == 1:
			assert len(traj_segment) == len(grasp_grip_cmd)
			grip_segment = grasp_grip_cmd
		else:
			grip_segment = [1] * len(traj_segment)
		task_grip_cmds.append(grip_segment)


	best_plan, task_grip_cmds = extend_motions(post_action_type=post_action_type,
											   traj_segments=best_plan,
											   grip_segments=task_grip_cmds,
											   reset_hand_orientation=reset_hand_orientation)


	for k in range(len(best_plan)):
		traj_segment = best_plan[k]
		grip_segment = task_grip_cmds[k]
		cprint(f"track segment {k}: {traj_segment.shape}", "yellow")
		# todo switch trajectory in the middle

		exec_imgs = exec_with_osc_control(env=env, args=args,
										  traj_segment=traj_segment,
										  grip_segment=grip_segment,
										  num_substeps=num_substeps,
										  view_name=view_name)

		images += exec_imgs

	if torch.cuda.is_available():
		torch.cuda.synchronize()
	
	wall_time = time.perf_counter() - t0_wall
	cpu_time = time.process_time() - t0_cpu

	del diffusion_planner
	gc.collect()

	exec_info = {"images": images,
			   "cpu_time": cpu_time,
			   "wall_time": wall_time}

	return exec_info

def build_parser():
	parser = argparse.ArgumentParser(
		description="Run one sim rollout episode of a task domain."
	)

	parser.add_argument("--task_domain", type=str, default="", required=True)
	parser.add_argument("--task_name", type=str, default="", required=True)
	parser.add_argument("--cam_h", type=int, default=512)
	parser.add_argument("--cam_w", type=int, default=512)
	parser.add_argument("--n_samp", type=int, default=4)
	parser.add_argument("--m_weights", type=int, default=4)
	parser.add_argument("--start_steer_T", type=int, default=20)
	parser.add_argument("--disable_steer", action="store_true")
	parser.add_argument("--n_planners", type=int, default=16)
	# origin 4*4, planner v2

	parser.add_argument("--control", type=str, default="osc")
	parser.add_argument("--planning_time_step", type=float, default=0.05)
	# prev 0.1

	parser.add_argument("--control_limit_ratio", type=float, default=0.85)
	# prev 0.85

	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--save_dir", type=str, default="local_test")
	parser.add_argument("--init_pause", type=int, default=10)

	parser.add_argument("--save_interm_pred", action="store_true")

	parser.add_argument("--task_suite_dir", type=str, default=DEFAULT_TASK_SUITE_DIR,
						help="BDDL task files, as <task_domain>/<task_name>.bddl")
	parser.add_argument("--task_config", type=str, default=DEFAULT_TASK_CONFIG,
						help="task domains, their subtasks and sampler checkpoints")
	parser.add_argument("--ckpt_root", type=str, default="./diffusion_models/latest_pts_based_sampler",
						help="directory holding the checkpoints named in --task_config")
	parser.add_argument("--ckpt_step", type=int, default=40000, help="load models/model_<step>.pt")
	parser.add_argument("--motion_ckpt", type=str, default=None,
						help="checkpoint dir replacing the motion sampler of a single-subtask domain "
							 "(scaling experiment)")

	return parser

def run(args):
	task_name = args.task_name
	task_domain = args.task_domain
	n_samp = args.n_samp
	m_weights = args.m_weights
	cur_seed = args.seed

	disable_steer = args.disable_steer
	
	save_interm_pred = args.save_interm_pred

	timestamp = datetime.now().strftime("%m%d_%H%M%S")
	save_dir = (f"{args.save_dir}/{task_domain}_{task_name}/trial_{cur_seed}_{timestamp}")
	os.makedirs(save_dir, exist_ok=True)
	with open(f"{save_dir}/args.txt", "w+") as f:
		f.writelines(str(args))

	src_script = os.path.abspath(__file__)
	# Copy to log folder
	dst_script = os.path.join(save_dir, os.path.basename(src_script))
	shutil.copy2(src_script, dst_script)

	set_seed(cur_seed)

	env = create_task_env(args)
	env.reset()
	_, reset_hand_orientation = get_controller_robot_pose(env, arm_name="right")
	print("Hand rotation matrix after env.reset():\n", reset_hand_orientation)

	obs = env._get_observations(force_update=True)
	Image.fromarray(obs["agentview_image"][::-1]).save(f"{save_dir}/init_0.png")
	
	step_zero_actions(env=env, n_step=args.init_pause)

	obs = env._get_observations(force_update=True)
	Image.fromarray(obs["agentview_image"][::-1]).save(f"{save_dir}/init_1.png")
	
	task_cfg = load_task_config(args.task_config)
	shutil.copy2(args.task_config, save_dir)
	test_info = get_test_info(task_domain=args.task_domain, task_cfg=task_cfg, ckpt_root=args.ckpt_root,
	                          ckpt_step=args.ckpt_step, motion_ckpt=args.motion_ckpt)
	cprint("Setup task successfully!", "light_yellow")

	images = []
	durations = {"wall_time": [], "cpu_time": []}
	obj_model_cache = {}
	for skill_desc, obj_info, diffusion_info, post_action_type in test_info:
		obj_of_int = obj_info["obj_of_int"]
		obj_to_ign = obj_info["obj_to_ign"]
		tool_name = obj_info["tool_name"]
		target_name = obj_info["target_name"]

		exec_info = execute_task(args=args, env=env, skill_desc=skill_desc, post_action_type=post_action_type,
		                             n_samp=n_samp, m_weights=m_weights, disable_steering=disable_steer,
		                             objects_of_interest=obj_of_int, objects_to_ignore=obj_to_ign,
		                             view_name="agentview", num_substeps=5, save_dir=save_dir,
		                             save_interm_pred=save_interm_pred,
		                             reset_hand_orientation=reset_hand_orientation,
		                             obj_model_cache=obj_model_cache,
		                             tool_name=tool_name, target_name=target_name,
	                             **diffusion_info,
	                             )
		images += exec_info["images"]
		for k in durations:
			durations[k].append(exec_info[k])		
	
	success_check = env._check_success()
	for _ in range(200):
		env.sim.step()
		if _ % 25 == 0:
			obs = env.viewer._get_observations(force_update=True) \
				if env.viewer_get_obs else env._get_observations(force_update=True)
			images.append(obs[f"agentview_image"][::-1])
		success_check |= env._check_success()

	cprint(f"success? {success_check}", "light_cyan")

	imageio.mimwrite(
		f"{save_dir}/out.mp4",
		images,  # e.g., a Python list of numpy arrays
		fps=30,
		codec="libx264",
		quality=8,  # 0–10 (higher = better); or use bitrate="8M"
		ffmpeg_params=["-pix_fmt", "yuv420p"],
		macro_block_size=None,
	)

	cprint(f"Save to: {save_dir}", "light_cyan")
	with open(f"{save_dir}/result_{success_check}.txt", "w+") as f:
		f.writelines(str(success_check))
	with open(f"{save_dir}/durations.json", "w+") as f:
		json.dump(durations, f, indent=4)

	return success_check

def load_task_config(path):
	with open(path) as f:
		return yaml.safe_load(f)

def get_test_info(task_domain, task_cfg, ckpt_root, ckpt_step, motion_ckpt=None):
	subtasks = task_cfg["domains"][task_domain]
	if motion_ckpt is not None and len(subtasks) != 1:
		raise ValueError(f"--motion_ckpt needs a single-subtask domain, {task_domain} has {subtasks}")

	ret = []
	# skill_desc, obj_info, diffusion_info, post_action_type
	for task in subtasks:
		info = task_cfg["tasks"][task]
		tool_name, target_name = info["tool"], info["target"]
		objects_of_interest = [tool_name, target_name] # for maintain pose graph
		objects_to_ignore = list(task_cfg["objects_to_ignore"]) # will not be included in env
		skills = [Skill(type="attach", moving_obj="robot", static_obj=tool_name,
										ignore_p0=[], ignore_p1=[tool_name, ]),
										Skill(type="detach", moving_obj=tool_name, static_obj=target_name,
										ignore_p0=[tool_name, ], ignore_p1=[tool_name, target_name])]
		obj_info = {"obj_of_int": objects_of_interest, "obj_to_ign": objects_to_ignore,
			  "tool_name": tool_name, "target_name": target_name}

		ckpt_dirs = [f"{ckpt_root}/{name}" for name in info["checkpoints"]]
		if motion_ckpt is not None:
			ckpt_dirs[1] = motion_ckpt
		ckpt_paths = [f"{ckpt_dir}/models/model_{ckpt_step}.pt" for ckpt_dir in ckpt_dirs]
		diffusion_info = {"action_dim": task_cfg["action_dim"], "horizons": list(task_cfg["horizons"])}
		diffusion_models, normalizers = load_diffusion_models(model_paths=ckpt_paths)

		diffusion_info["diffusion_models"] = diffusion_models
		diffusion_info["normalizers"] = normalizers

		ret.append((skills, obj_info, diffusion_info, info["post_action"]))

	return ret


if __name__ == '__main__':
	parser = build_parser()
	args = parser.parse_args()
	run(args)
