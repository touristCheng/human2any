# Adapted from pipelines/dp_robomimic.py in CleanDiffuser (https://github.com/CleanDiffuserTeam/CleanDiffuser),
# Apache License 2.0; modified. See THIRD_PARTY_NOTICES.md.

import os
import pathlib
import time
import numpy as np
import torch
from termcolor import cprint
from datetime import datetime

from torch.optim.lr_scheduler import CosineAnnealingLR
import h5py
import hydra

from cleandiffuser.dataset.dataset_utils import loop_dataloader
from cleandiffuser.utils import report_parameters

from omegaconf import OmegaConf
from human2any.utils.logger import Logger, set_seed
from torch.utils.data import DataLoader, TensorDataset

from human2any.models.point_transformer import PointTransformerEncoderSmall
from human2any.models.pointnet import PointNetDenseEncoderXYZ


import wandb


def get_dataset_v4(file_name, centralize, n_split, action_dim, batch_size):
	with h5py.File(file_name, "r") as f:
		X_np = f["data"][...]  # (T, N, 3)
		Y_np = f["label"][...]  # (T,) or (T, A)

	cprint(f"data shape: {X_np.shape} {Y_np.shape}", "cyan")

	if centralize:
		assert X_np.shape[1] % n_split == 0, f"{X_np.shape} / {n_split}"
		n_pts_per_obj = X_np.shape[1] // n_split
		k = n_split - 1
		ith_cent = np.mean(X_np[:, k * n_pts_per_obj:(k + 1) * n_pts_per_obj], axis=1, keepdims=True)
		X_np -= ith_cent
		Y_np[:, :, :3] = Y_np[:, :, :3] - ith_cent

		cprint(f"center shape: {ith_cent.shape}", "cyan")
		cprint(f"before normalize: {X_np.mean(axis=(0, 1))} "
			   f"{Y_np.mean(axis=(0, 1))} {ith_cent.mean(axis=0)}", "cyan")

	T = Y_np.shape[1]
	Y_min = Y_np.min(axis=0).reshape((1, T, action_dim))
	Y_max = Y_np.max(axis=0).reshape((1, T, action_dim))

	# Y_np_flat = Y_np.reshape((-1, 6))
	# Y_min = Y_np_flat.min(axis=0).reshape((1, 1, 6))
	# Y_max = Y_np_flat.max(axis=0).reshape((1, 1, 6))

	Y_np = ((Y_np - Y_min) / (Y_max - Y_min + 1e-10) - 0.5) * 2.

	cprint(f"after normalize: {Y_np.min(axis=(0, 1))} {Y_np.max(axis=(0, 1))}", "cyan")

	X = torch.from_numpy(X_np).float()  # float32
	y = torch.from_numpy(Y_np).float()

	motion_dataset = TensorDataset(X, y)
	motion_loader = DataLoader(
		motion_dataset,
		batch_size=batch_size,
		shuffle=True,
		num_workers=4,  # set to 0 on Windows or if you see issues
		pin_memory=True,  # speed up host->GPU copies
		drop_last=False,
		persistent_workers=True
	)

	return motion_loader, Y_min, Y_max


def inference(args, agent, dataloader, Y_min, Y_max):
	"""Evaluate a trained agent and optionally save a video."""
	# ---------------- Start Rollout ----------------
	episode_rewards = []
	episode_steps = []
	episode_success = []

	if args.diffusion == "ddpm":
		solver = None
	elif args.diffusion == "ddim":
		solver = "ddim"
	elif args.diffusion == "dpm":
		solver = "ode_dpmpp_2"
	elif args.diffusion == "edm":
		solver = "euler"

	# Y_min = np.load(f"{args.work_dir}/Y_min.npy")
	# Y_max = np.load(f"{args.work_dir}/Y_max.npy")

	num_samples = args.eval_episodes

	# normalize obs
	raw_preds = []
	preds = []
	obs_buff = []
	label_buff = []

	for batch in dataloader:
		# preprocess
		nobs = batch[0].to(args.device)
		label = batch[1].to(args.device).cpu().numpy()  # (B, act_horizon, act_dim)

		cprint(f"data shape: {nobs.shape} {label.shape} {Y_min.shape} {Y_max.shape}", "yellow")
		cprint(f"normalized: {label.min(axis=(0, 1))} {label.max(axis=(0, 1))}", "yellow")

		label = (label / 2. + 0.5) * (Y_max - Y_min) + Y_min

		cprint(f"unnormalized: {label.min(axis=(0, 1))} {label.max(axis=(0, 1))}", "yellow")

		# get condition
		with torch.no_grad():
			condition = nobs
			obs_buff.append(condition.cpu().numpy())
			label_buff.append(label)

			batch_size = condition.shape[0]

			# run sampling (num_envs, horizon, action_dim)
			prior = torch.zeros((batch_size, args.horizon, args.action_dim), device=args.device)

			naction, _ = agent.sample(prior=prior, n_samples=batch_size, sample_steps=args.sample_steps,
									  solver=solver, condition_cfg=condition, w_cfg=1.0,
									  temperature=args.temperature, use_ema=True)

			naction_np = naction.detach().cpu().numpy()
			raw_preds.append(naction_np)

			unnorm_pred = (naction_np / 2. + 0.5) * (Y_max - Y_min) + Y_min
			preds.append(unnorm_pred)

	cur_dir = os.getcwd()
	save_dir = f"{cur_dir}"
	os.makedirs(save_dir, exist_ok=True)
	print(f"save to: {save_dir}")

	obs_buff = np.concatenate(obs_buff, axis=0)
	raw_preds = np.concatenate(raw_preds, axis=0)
	preds = np.concatenate(preds, axis=0)
	label_buff = np.concatenate(label_buff, axis=0)

	with h5py.File(f"{save_dir}/predictions.h5", "w") as f:
		f.create_dataset("obs", data=obs_buff,
						 compression="gzip", compression_opts=4,
						 chunks=(1, obs_buff.shape[1], obs_buff.shape[2]))
		f.create_dataset("raw_pred", data=raw_preds,
						 compression="gzip", compression_opts=4,
						 chunks=(1, raw_preds.shape[1], raw_preds.shape[2]))
		f.create_dataset("pred", data=preds,
						 compression="gzip", compression_opts=4,
						 chunks=(1, preds.shape[1], preds.shape[2]))
		f.create_dataset("label", data=label_buff,
						 compression="gzip", compression_opts=4,
						 chunks=(1, label_buff.shape[1], label_buff.shape[2]))

@hydra.main(config_path="../configs", config_name="pts_based_sampler", version_base="1.1")
def pipeline(args):
	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

	wandb.init(
		project=args.project,
		mode=args.wandb_mode,
		name=f"{args.sampler}_{args.task_name}_{timestamp}",
		group=f"{args.sampler}_{args.task_name}",
		config=OmegaConf.to_container(args, resolve=True),
		dir=f"{args.work_dir}"
	)

	logger = Logger(pathlib.Path(args.work_dir), args)
	set_seed(args.seed)

	# ---------------- Create Environment ----------------
	assert args.sampler in ["grasp", "motion"]
	n_split = 1 if args.sampler == "grasp" else 2
	args.num_split = n_split

	dataloader, Y_min, Y_max = get_dataset_v4(file_name=args.dataset,
											  centralize=args.centralize,
											  n_split=args.num_split,
											  action_dim=args.action_dim,
											  batch_size=args.batch_size)

	# the action normalization, saved in every checkpoint
	normalization = {"Y_min": torch.from_numpy(Y_min), "Y_max": torch.from_numpy(Y_max)}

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
			n_split = args.n_split
			nn_condition = PointTransformerEncoderSmall(
				n_split=n_split, input_dim=args.obs_dim, output_dim=args.feat_dim)
		elif args.nn_condition == "pointnet_simple":
			nn_condition = PointNetDenseEncoderXYZ(in_channels=args.obs_dim,
												   out_channels=args.feat_dim,
												   num_split=args.num_split)
		else:
			raise NotImplementedError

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
		x_max = torch.ones((1, args.horizon, args.action_dim), device=args.device) * +1.0
		x_min = torch.ones((1, args.horizon, args.action_dim), device=args.device) * -1.0
		agent = DPMSolver(nn_diffusion=nn_diffusion, nn_condition=nn_condition, device=args.device,
						  x_max=x_max, x_min=x_min,
						  optim_params={"lr": args.lr})
	else:
		raise NotImplementedError
	lr_scheduler = CosineAnnealingLR(agent.optimizer, T_max=args.gradient_steps)

	if args.mode == "train":
		# ----------------- Training ----------------------
		n_gradient_step = 0
		diffusion_loss_list = []
		start_time = time.time()
		for batch in loop_dataloader(dataloader):

			# preprocess
			nobs = batch[0].to(args.device)
			naction = batch[1].to(args.device) # (B, act_horizon, act_dim)

			# get condition
			condition = nobs

			# update diffusion
			diffusion_loss = agent.update(naction, condition)['loss']
			lr_scheduler.step()
			diffusion_loss_list.append(diffusion_loss)

			if n_gradient_step % args.log_freq == 0:
				metrics = {
					'step': n_gradient_step+1,
					'total_time': time.time() - start_time,
					'avg_diffusion_loss': np.mean(diffusion_loss_list)
				}
				wandb.log(metrics)
				logger.log(metrics, category='train')
				diffusion_loss_list = []

			if n_gradient_step % args.save_freq == 0:
				logger.save_agent(agent=agent, identifier=n_gradient_step, extra=normalization)

			n_gradient_step += 1
			if n_gradient_step > args.gradient_steps:
				# finish
				break
	elif args.mode == "inference":
		# ----------------- Inference ----------------------
		if args.model_path:
			agent.load(args.model_path)
		else:
			raise ValueError("Empty model for inference")
		agent.model.eval()
		agent.model_ema.eval()

		# the action normalization of the checkpoint; older ones keep it in Y_min.npy / Y_max.npy
		checkpoint = torch.load(args.model_path, map_location="cpu")
		if "Y_min" in checkpoint:
			Y_min, Y_max = checkpoint["Y_min"].numpy(), checkpoint["Y_max"].numpy()
		else:
			ckpt_dir = str(args.model_path).rsplit("models", 1)[0]
			Y_min = np.load(f"{ckpt_dir}/Y_min.npy")
			Y_max = np.load(f"{ckpt_dir}/Y_max.npy")

		inference(args, agent=agent, dataloader=dataloader,
				  Y_min=Y_min, Y_max=Y_max)

	else:
		raise ValueError("Illegal mode")

if __name__ == '__main__':

	print("current directory: ", os.getcwd())
	os.chdir(os.getcwd())  # no-op, but makes it explicit

	pipeline()
	wandb.finish()
