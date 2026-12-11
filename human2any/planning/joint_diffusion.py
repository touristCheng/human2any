# load_diffusion_models is adapted from pipelines/dp_robomimic.py, and JointDiffusionPlanner.sample and
# predict_function from cleandiffuser/diffusion/ddpm.py, in CleanDiffuser
# (https://github.com/CleanDiffuserTeam/CleanDiffuser), Apache License 2.0; modified.
# See THIRD_PARTY_NOTICES.md.

import gc
import time
import json

from cleandiffuser.utils import report_parameters

from robosuite.utils.transform_utils import quat2mat, axisangle2quat

from human2any.utils.perception_utils import write_ply
from human2any.models.point_transformer import PointTransformerEncoderSmall
from human2any.models.pointnet import PointNetDenseEncoderXYZ


from human2any.utils.data_structure import Particle



import itertools
from termcolor import cprint
import numpy as np
import os
import torch
from omegaconf import OmegaConf

def load_diffusion_models(model_paths):
	diffusion_models = []
	normalizers = []
	for k in range(len(model_paths)):
		cfg_path = f"{os.path.dirname(model_paths[k])}/../config.yaml"
		args = OmegaConf.load(cfg_path)

		assert args.sampler in ["grasp", "motion"]
		n_split = 1 if args.sampler == "grasp" else 2
		args.num_split = n_split

		# --------------- Create Diffusion Model -----------------
		if args.nn == "chi_unet":
			from cleandiffuser.nn_condition import IdentityCondition
			from cleandiffuser.nn_diffusion import ChiUNet1d

			nn_diffusion = ChiUNet1d(
				args.action_dim, args.feat_dim, args.obs_steps, model_dim=256, emb_dim=256, dim_mult=[1, 2, 2],
				obs_as_global_cond=True, timestep_emb_type="positional").to(args.device)
			if args.nn_condition == "identity":
				# dropout=0.0 to use no CFG but serve as FiLM encoder
				nn_condition = IdentityCondition(dropout=0.0).to(args.device)
			elif args.nn_condition == "point_transformer":
				nn_condition = PointTransformerEncoderSmall(input_dim=args.obs_dim, output_dim=args.feat_dim,
															n_split=args.num_split)
			elif args.nn_condition == "pointnet_simple":
				nn_condition = PointNetDenseEncoderXYZ(in_channels=args.obs_dim, out_channels=args.feat_dim,
													   num_split=args.num_split)

			else:
				raise NotImplementedError

		elif args.nn == "chi_transformer":
			from cleandiffuser.nn_condition import IdentityCondition

		else:
			raise ValueError(f"Invalid nn type {args.nn}")

		print(f"======================= Parameter Report of Diffusion Model =======================")
		report_parameters(nn_diffusion)
		print(f"===================================================================================")

		if args.diffusion == "ddpm":
			from cleandiffuser.diffusion.ddpm import DDPM
			x_max = torch.ones((1, args.horizon, args.action_dim), device=args.device) * +1.0
			x_min = torch.ones((1, args.horizon, args.action_dim), device=args.device) * -1.0
			agent = DDPM(
				nn_diffusion=nn_diffusion, nn_condition=nn_condition, device=args.device,
				diffusion_steps=args.sample_steps, x_max=x_max, x_min=x_min,
				optim_params={"lr": args.lr})
		elif args.diffusion == "edm":
			from cleandiffuser.diffusion.edm import EDM
			agent = EDM(nn_diffusion=nn_diffusion, nn_condition=nn_condition, device=args.device,
						optim_params={"lr": args.lr})
		elif args.diffusion == "ddim" or args.diffusion == "dpmsolver":
			from cleandiffuser.diffusion.dpmsolver import DPMSolver
			agent = DPMSolver(nn_diffusion=nn_diffusion, nn_condition=nn_condition, device=args.device,
							  optim_params={"lr": args.lr})
		else:
			raise NotImplementedError

		# as agent.load(), reading the file once for the action normalization too
		checkpoint = torch.load(model_paths[k], map_location=args.device)
		agent.model.load_state_dict(checkpoint["model"])
		agent.model_ema.load_state_dict(checkpoint["model_ema"])
		agent.model.eval()
		agent.model_ema.eval()

		if "Y_min" in checkpoint:
			Y_min, Y_max = checkpoint["Y_min"], checkpoint["Y_max"]
		else:  # older checkpoints keep it in Y_min.npy and Y_max.npy next to config.yaml
			save_dir = os.path.dirname(model_paths[k]) + "/../"
			Y_min = torch.from_numpy(np.load(f"{save_dir}/Y_min.npy"))
			Y_max = torch.from_numpy(np.load(f"{save_dir}/Y_max.npy"))
		Y_min = Y_min.float().to(args.device)
		Y_max = Y_max.float().to(args.device)

		normalizers.append((Y_min, Y_max))
		diffusion_models.append(agent)

	return diffusion_models, normalizers

def save_predictions(plans, scores, full_joint_names, save_dir):
	os.makedirs(save_dir, exist_ok=True)
	np.save(f"{save_dir}/scores.npy", scores)
	with open(f"{save_dir}/full_joint_names.json", "w") as f:
		json.dump(list(full_joint_names), f)

	N = len(plans)
	K = len(plans[0])
	for i in range(N):
		plan_i = plans[i]
		plan_dir = f"{save_dir}/plan_{i}"
		os.makedirs(plan_dir, exist_ok=True)
		for k in range(K):
			np.save(f"{plan_dir}/segment_{k}.npy", plan_i[k])


# predict pose in object frame

# todo the stage1 predict pose in world frame,
# the stage2 predict relative transform wrt object first frame


class JointDiffusionPlanner(object):
	def __init__(self, diffusion_models: list,
				 normalizers,
				 horizons: list, action_dim: int,
				 planner,
				 save_intermdiate_samples=False,
				 disable_steering=False,
				 device="cuda",
				 save_dir="./"):

		self.planner = planner

		self.diffusion_models = diffusion_models
		self.diffusion_steps = diffusion_models[0].diffusion_steps
		self.bar_alpha = diffusion_models[0].bar_alpha
		self.alpha = diffusion_models[0].alpha
		self.beta = diffusion_models[0].beta
		self.predict_noise = diffusion_models[0].predict_noise

		self.save_dir = f"{save_dir}/debug_planning3"
		os.makedirs(self.save_dir, exist_ok=True)

		if disable_steering:
			cprint("**NO STEERING!!!**" * 10, "red")

		self.disable_steering = disable_steering
		self.save_intermdiate_samples = save_intermdiate_samples

		# sanity check
		for i in range(len(diffusion_models)):
			assert self.diffusion_steps == diffusion_models[0].diffusion_steps
			assert torch.allclose(self.bar_alpha, diffusion_models[0].bar_alpha)
			assert torch.allclose(self.alpha, diffusion_models[0].alpha)
			assert torch.allclose(self.beta, diffusion_models[0].beta)
			assert self.predict_noise == diffusion_models[0].predict_noise

		self.normalizers = normalizers

		self.horizons = horizons
		self.action_dim = action_dim

		self.num_models = len(diffusion_models)
		self.device = device

	def predict_function(self, k, x, t, bar_alpha,
						 use_ema=False, requires_grad=False,
						 # ----------------- CFG ----------------- #
						 condition_vec_cfg=None,
						 w_cfg: float = 0.0,
						 kth_center=None,
						 # ----------------- CG ----------------- #
						 condition_vec_cg=None,
						 w_cg: float = 1.0, ):

		pred_theta, log = self.diffusion_models[k].predict_function(
			x, t, bar_alpha,
			use_ema=use_ema,
			requires_grad=requires_grad,
			condition_vec_cfg=condition_vec_cfg,
			w_cfg=w_cfg,
			condition_vec_cg=condition_vec_cg,
			w_cg=w_cg
		)
		mean_sample = (x - pred_theta * (1 - bar_alpha).sqrt()) / (bar_alpha.sqrt() + 1e-10)
		# mean_sample = mean_sample.detach().cpu().numpy()
		mean_sample = self.unnormalize_prediction(k, mean_sample, k_cent=kth_center)

		return pred_theta, log, mean_sample

	def unnormalize_prediction(self, k, raw_sample, k_cent):
		Y_min, Y_max = self.normalizers[k]
		N = k_cent.shape[0]
		Tm, Da = Y_min.shape[1:]
		unnorm_sample = (raw_sample / 2. + 0.5) * (Y_max - Y_min) + Y_min
		unnorm_sample = unnorm_sample.view((-1, N, Tm, Da))
		k_cent_unfold = k_cent.view((-1, N, 1, 3))
		# cprint(f"[unnormalize_prediction] a: {Y_min.shape} {Y_max.shape}", "cyan")
		# cprint(f"[unnormalize_prediction] b: {unnorm_sample.shape} {k_cent_unfold.shape}", "cyan")

		unnorm_sample[..., :3] += k_cent_unfold

		unnorm_sample = unnorm_sample.view((-1, Tm, Da))

		return unnorm_sample

	def to_numpy(self, arr):
		return arr.detach().cpu().numpy()

	def additional_constraints(self, poses):
		v = poses[-1, :2, 3] - poses[0, :2, 3]
		ref = np.array([-1.0, 0.0])
		# Normalize
		v_n = v / np.linalg.norm(v)

		# Angle (radians)
		cos_theta = np.clip(np.dot(v_n, ref), -1.0, 1.0)
		score = 1 - np.abs(cos_theta)

		return score

	def verify_particles(self, query, flag):
		'''

		:param query:
		:param eef_pose0:
		:param scene_graph: scene graph is a dict of poses, object names are identical to ones in skill desc
		:param skill_desc:
		:return:
		'''

		skill_desc = self.skill_desc
		q0 = self.q0
		scene_graph = self.scene_graph  # (pose graph)
		obj_models = self.obj_models

		assert len(skill_desc) == self.num_models

		def vec6_to_pose(vec6):
			pose44 = np.eye(4)
			pose44[:3, 3] = vec6[:3]
			pose44[:3, :3] = np.array(quat2mat(axisangle2quat(vec6[3:])))
			return pose44

		def transform_pts(pose, pts):
			ones = np.ones((len(pts), 1))
			pts_t = np.concatenate([pts, ones], axis=1)[..., None] # (N, 4, 1)
			pts_t = pose[None] @ pts_t # (N, 4, 1)
			return pts_t[:, :3, 0]

		def construct_scene_point_cloud(scene_graph: dict, ignored_objects: list):
			scene = []
			for k in scene_graph.keys():
				if k in ignored_objects:
					continue
				pose = scene_graph[k] # (4, 4)
				pts = obj_models[k].pts # (N, 3)
				pts_new = transform_pts(pose, pts)
				scene.append(pts_new)

			scene.append(obj_models["static_scene"].pts)

			return np.concatenate(scene, axis=0)

		# query_0 = query[0]
		# cprint(f"check query shape: {query_0.shape}", "green")

		N = query[0].shape[0]
		K = self.num_models

		scores = np.zeros((N, K, 2))

		all_plans = {}

		for i in range(N):
			cur_scene_graph = scene_graph.copy()
			grip_pose = None
			plans = []
			cur_q = q0

			for k in range(self.num_models):
				kth_skill = skill_desc[k]
				T = self.horizons[k]

				pred_raw_poses = np.array([vec6_to_pose(query[k][i, t]) for t in range(T)])  # (T, 4, 4)


				if kth_skill.type == "attach":
					grasp_index = self.horizons[k] // 2

					grip_pose = pred_raw_poses[grasp_index]
					# todo stable attachment may not be the middle of the trajectory
					target_robot_poses = pred_raw_poses  # (T, 4, 4)
					mp_target = target_robot_poses[0]
				elif kth_skill.type == "detach":
					rel_transforms = (pred_raw_poses @ np.linalg.inv(pred_raw_poses[0:1]))[1:]
					target_robot_poses = rel_transforms @ grip_pose[None]
					mp_target = target_robot_poses[0]
				else:
					raise NotImplementedError

				# sync generate point cloud from scene graph, remove ignored ones, update to planner
				# for ignore list, if attach skill, this should be []; if detach skill, this should be [tool]
				#  if detach skill, attach a sphere to robot with radius and grasp pose

				# plan free space motion

				if kth_skill.type == "detach":
					additional_score = self.additional_constraints(target_robot_poses)
				else:
					additional_score = 1.

				tic = time.time()

				self.planner.clear_scene()
				ignored_objects = kth_skill.ignore_p0  # a list of str
				scene_pts = construct_scene_point_cloud(cur_scene_graph, ignored_objects)
				self.planner.update_scene(scene_pts, "scene")

				if self.save_intermdiate_samples:
					write_ply(scene_pts, np.zeros(scene_pts.shape), f"{self.save_dir}/{flag}_b{i}_k{k}_p0.ply")
					# save ply

					np.save(f"{self.save_dir}/raw_pred_b{i}_k{k}_{kth_skill.type}.npy", pred_raw_poses)
					# save raw pred

				plan_res1 = self.planner.plan_to_pose(cur_q, mp_target,
													  save_folder=f"{self.save_dir}/{flag}_b{i}_k{k}_p0")
				# save scene point cloud and poses

				score1 = plan_res1["score"]
				joint_traj1 = np.array(plan_res1["position"])
				cart_traj1 = np.array(plan_res1["cartesian"])
				# print("plan1: ", plan_res1.keys())
				cprint(f"Planning [b:{i} | k:{k} | p1]: {time.time() - tic:.3f} (s) Score: {score1:.3f}", "light_magenta")

				scores[i, k, 0] = plan_res1["score"] * 0.5
				# todo may consider vel/acc/duration/path_len as soft constraints

				plans.append(cart_traj1)

				# sync generate point cloud from scene graph, remove ignored ones, update to planner
				# for ignore list, if attach skill, this should be [tool]; if detach skill, this should be [tool, target]
				# verify qposes obtained via ik

				tic = time.time()

				self.planner.clear_scene()
				ignored_objects = kth_skill.ignore_p1  # a list of str
				scene_pts = construct_scene_point_cloud(cur_scene_graph, ignored_objects)
				self.planner.update_scene(scene_pts, "scene") # just delete object,

				if self.save_intermdiate_samples:
					write_ply(scene_pts, np.zeros(scene_pts.shape), f"{self.save_dir}/{flag}_b{i}_k{k}_p1.ply")
					# save ply

				plan_res2 = self.planner.plan_traj(
					joint_traj1[-1], target_robot_poses,
					save_folder=f"{self.save_dir}/{flag}_b{i}_k{k}_p1"
				)
				# save scene point cloud and poses

				score2 = plan_res2["score"]
				joint_traj2 = np.array(plan_res2["position"])
				cart_traj2 = np.array(plan_res2["cartesian"])

				cprint(f"Planning [b:{i} | k:{k} | p2]: {time.time() - tic:.3f} (s) Score: {score2:.3f}", "light_magenta")

				# scores[i, k, 1] = plan_res2["score"] * 0.8

				scores[i, k, 1] = plan_res2["score"] * 0.5 * additional_score
				# todo may consider vel/acc/duration/path_len as soft constraints
				# print("plan2: ", plan_res2.keys())
				# save motion planning score

				plans.append(cart_traj2)
				cur_q = joint_traj2[-1]

				if kth_skill.type == "attach":
					T_last2init = np.linalg.inv(cart_traj2[grasp_index]) @ cart_traj2[-1]
					init_obj_pose = cur_scene_graph[kth_skill.static_obj]
					grasp_pose = np.linalg.inv(init_obj_pose) @ grip_pose
					cur_scene_graph[kth_skill.static_obj] = init_obj_pose @ T_last2init
					att_obj = obj_models[kth_skill.static_obj]
					# self.planner.attach_obj(grasp_pose=grasp_pose, sphere_radius=att_obj.radius)
					self.planner.attach_obj(grasp_pose=grasp_pose, aabb=att_obj.aabb,
											offset=att_obj.offset)
				elif kth_skill.type == "detach":
					T_last2init = np.linalg.inv(cart_traj2[0]) @ cart_traj2[-1]
					init_obj_pose = cur_scene_graph[kth_skill.moving_obj]
					cur_scene_graph[kth_skill.moving_obj] = init_obj_pose @ T_last2init
					self.planner.detach_obj(also_remove=True)
					grasp_pose = None
				else:
					raise NotImplementedError

				# if attach - set target object pose in scene graph; if detach - set moving object pose in scene graph

				if self.save_intermdiate_samples:
					post_scene_pts = construct_scene_point_cloud(cur_scene_graph, [])
					write_ply(post_scene_pts, np.zeros(scene_pts.shape), f"{self.save_dir}/{flag}_b{i}_k{k}_post.ply")

			all_plans[i] = plans

		score = np.sum(scores, axis=(1, 2), keepdims=False)
		gc.collect()

		return score, all_plans

	def prune_particles(self, gradient_buff: list[Particle], t, start_steer_T):
		K = len(gradient_buff)
		example_shape = gradient_buff[0].grad.shape
		M, N, _, _ = example_shape
		# (M, N, H, A)

		# cprint(f"[prune_particles] check example: {example_shape}", "green")

		weighted_gradient = {k: [] for k in range(K)}
		select_index = {k: [] for k in range(K)}

		lists = []
		for _ in range(K):
			lists.append(list(range(M)))
		combs = list(itertools.product(*lists))

		score_buff = []

		for c, comb in enumerate(combs):
			query = []

			for k, ind in enumerate(comb):
				query.append(self.to_numpy(gradient_buff[k].mean_samp[ind]))

			if self.disable_steering or (t > start_steer_T):
				if self.save_intermdiate_samples:
					score, steer_plan = self.verify_particles(query, flag=f"{t}_{c}")  # (B, )
					steer_dir = f"{self.save_dir}/steer/{t:04d}"
					os.makedirs(steer_dir, exist_ok=True)
					np.save(f"{steer_dir}/particle_{c}.npy", steer_plan)
					np.save(f"{steer_dir}/score_{c}.npy", score)
				
				score = np.zeros((N, ))
				print("use randomly generated score!")

			else:
				score, steer_plan = self.verify_particles(query, flag=f"{t}_{c}")  # (B, )

				if self.save_intermdiate_samples:
					steer_dir = f"{self.save_dir}/steer/{t:04d}"
					os.makedirs(steer_dir, exist_ok=True)
					np.save(f"{steer_dir}/particle_{c}.npy", steer_plan)
					np.save(f"{steer_dir}/score_{c}.npy", score)

			score_buff.append(torch.from_numpy(score).to(self.device))

		score_buff = torch.stack(score_buff, 0) # (M^2, B)

		# cprint(f"check score buff shape: {score_buff.shape}", "red")
		best_scores = []

		for i in range(N):
			best_comb_id = torch.argmax(score_buff[:, i])
			best_scores.append(score_buff[best_comb_id, i].reshape((-1, )))
			best_comb = combs[int(best_comb_id)]
			for k in range(K):
				w_id = best_comb[k]
				w_grad = gradient_buff[k].grad[w_id, i]
				weighted_gradient[k].append(w_grad)
				select_index[k].append(torch.tensor(w_id, device=self.device))

		for k in range(K):
			select_index[k] = torch.stack(select_index[k], 0)
			weighted_gradient[k] = torch.stack(weighted_gradient[k], 0)

		best_scores = torch.cat(best_scores, ).detach().cpu().numpy()

		gc.collect()

		return weighted_gradient, select_index, best_scores

	def normalize_observation_v2(self, data, num_splits: int):
		'''
		condition_cfg: (B, (S), N, 3)
		'''
		assert data.shape[1] % num_splits == 0, f"{data.shape} / {num_splits}"
		n_pts_per_obj = data.shape[1] // num_splits
		with torch.no_grad():
			k = num_splits - 1
			ith_cent = torch.mean(data[:, k * n_pts_per_obj:(k + 1) * n_pts_per_obj],
								  dim=1, keepdim=True)
			
			# cprint(f"[normalize_observation_v2]: {ith_cent.shape} {data.shape}", "cyan")

			data -= ith_cent

		return data, ith_cent

	def sample(
			self,
			# ----------------- planning ----------------- #
			q0,
			scene_graph,
			obj_models,
			skill_desc,
			# ----------------- sampling ----------------- #
			start_steer_T,
			n_samples: int = 8,
			m_weights: int = 32,
			use_ema: bool = True,
			temperature: float = 1.0,
			# ------------------ guidance ------------------ #
			condition_cfg=None,
			num_splits=[],
			mask_cfg=None,
			w_cfg: float = 0.0,
			condition_vec_cg_buff=None,
			w_cg: float = 1.0,
			# ------------------ others ------------------ #
			requires_grad: bool = False,
			**kwargs,
	):

		xt_buff = []
		condition_vec_cfg_buff = []

		self.q0 = q0.copy()
		self.scene_graph = scene_graph # (pose graph)
		self.obj_models = obj_models
		self.skill_desc = skill_desc

		pts_centers = {}

		for k in range(self.num_models):
			# initialize the samples
			xt = torch.randn((n_samples, self.horizons[k],
							  self.action_dim), device=self.device) * temperature

			xt = xt[None].repeat(m_weights, 1, 1, 1)
			xt_buff.append(xt)

			model = self.diffusion_models[k].model_ema if use_ema else self.diffusion_models[k]

			with torch.set_grad_enabled(requires_grad):

				if condition_cfg is not None:
					'''
					condition_cfg: (B, (S), N, 3)
					'''
					obs_cond, kth_center = self.normalize_observation_v2(
						data=condition_cfg[k], num_splits=num_splits[k]
					)

					# print("check condition shape: ", condition_cfg[k].shape)
					# kth_center = torch.mean(condition_cfg[k], dim=1, keepdim=True).detach()
					# obs_cond = condition_cfg[k] - kth_center

					condition_vec_cfg = model["condition"](obs_cond, mask_cfg)
					condition_vec_cfg = condition_vec_cfg[None].repeat(m_weights, 1, 1)
					condition_vec_cfg = condition_vec_cfg.view(m_weights * n_samples, -1)
					pts_centers[k] = kth_center

				else:
					condition_vec_cfg = None
				condition_vec_cfg_buff.append(condition_vec_cfg)

		if condition_vec_cg_buff is None:
			condition_vec_cg_buff = [None] * self.num_models
		else:
			for k in range(self.num_models):
				condition_vec_cg_buff[k] = condition_vec_cg_buff[k][None].repeat(m_weights, 1, 1)
				condition_vec_cg_buff[k] = condition_vec_cg_buff[k].view(m_weights * n_samples, -1)

		results = []

		# enter the sampling loop
		for t in range(self.diffusion_steps - 1, -1, -1):

			t_batch = torch.tensor(t, device=self.device, dtype=torch.long).repeat(n_samples * m_weights)
			bar_alpha = self.bar_alpha[t]
			bar_alpha_prev = self.bar_alpha[t - 1] if t > 0 else torch.tensor(1.0, device=self.device)
			alpha = self.alpha[t]
			beta = self.beta[t]

			gradient_buff = []

			t_th_buff = []

			for k in range(self.num_models):
				
				# xt_non_flat = xt_buff[k]
				# cprint(f"[sample] xt non flat: {xt_non_flat.shape}", "cyan")

				xt_flat = xt_buff[k].view(-1, self.horizons[k], self.action_dim)

				condition_vec_cfg = condition_vec_cfg_buff[k]
				condition_vec_cg = condition_vec_cg_buff[k]

				# predict eps_theta or x_theta with CG/CFG
				pred_theta_k, log, mean_sample_k = self.predict_function(
					k=k, x=xt_flat, t=t_batch, bar_alpha=bar_alpha,
					use_ema=use_ema, kth_center=pts_centers[k],
					requires_grad=requires_grad,
					condition_vec_cfg=condition_vec_cfg,
					condition_vec_cg=condition_vec_cg,
					w_cfg=w_cfg, w_cg=w_cg)
				
				# cprint(f"[sample] pred theta k: {pred_theta_k.shape}", "cyan")

				pred_theta_k = pred_theta_k.view(m_weights, n_samples,
												 self.horizons[k], self.action_dim)

				# cprint(f"check shape: {pred_theta_k.shape} {mean_sample_k.shape}", "cyan")

				mean_sample_k = mean_sample_k.view(m_weights, n_samples,
												   self.horizons[k], self.action_dim)

				gradient_buff.append(Particle(mean_samp=mean_sample_k, grad=pred_theta_k))

			weighted_gradients, select_index, best_scores = self.prune_particles(gradient_buff, t=t, 
																		start_steer_T=start_steer_T)

			np.save(f"{self.save_dir}/scores_{t:03d}.npy", best_scores)

			for k in range(self.num_models):
				pred_theta_k = weighted_gradients[k]
				xt = xt_buff[k]  # # (M, N, H, A)
				B = torch.arange(xt.size(1), device=self.device)
				xt = xt[select_index[k], B]
				# one step denoise
				if self.predict_noise:
					xt = 1 / alpha.sqrt() * (xt - beta / (1 - bar_alpha).sqrt() * pred_theta_k)
				else:
					xt = 1 / (1 - bar_alpha) * (
							alpha.sqrt() * (1 - bar_alpha_prev) * xt +
							beta * bar_alpha_prev.sqrt() * pred_theta_k)

				# xt is the k-th sample without expansion
				if self.save_intermdiate_samples:
					_xt_intm = self.unnormalize_prediction(k, xt, k_cent=pts_centers[k])
					t_th_buff.append(self.to_numpy(_xt_intm))

				if t != 0:
					xt = xt[None].repeat(m_weights, 1, 1, 1)
					xt = xt + (beta * (1 - bar_alpha_prev) / (1 - bar_alpha)).sqrt() * torch.randn_like(xt)
					xt_buff[k] = xt
					# todo extend to dfs search and recurrence
				else:
					xt = self.unnormalize_prediction(k, xt, k_cent=pts_centers[k])
					results.append(self.to_numpy(xt))

			if self.save_intermdiate_samples:
				t_th_scores, t_th_plans = self.verify_particles(t_th_buff, f"{t}_best")
				save_predictions(plans=t_th_plans, scores=t_th_scores, full_joint_names=[],
								 save_dir=f"{self.save_dir}/step_{t}")


			gc.collect()

		scores, plans = self.verify_particles(results, f"final_best")
		# the scores with shape (batch, )

		return plans, scores


# todo the stage1 predict pose in world frame, use tool pts
# the stage2 predict relative transform wrt object first frame, use tool and receptacle pts
