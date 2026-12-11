#!/bin/bash
# Train one point-cloud sampler with the settings used for the released checkpoints.
#
#   bash scripts/train.sh SAMPLER TASK_NAME DATASET [EXP_NAME] [hydra overrides...]
#
# Run from the repo root. SAMPLER is grasp or motion, DATASET an .h5 file. Checkpoints are
# written to diffusion_models/EXP_NAME/ (default: latest_pts_based_sampler).
set -euo pipefail

sampler=$1
task_name=$2
dataset=$3
exp_name=${4:-latest_pts_based_sampler}

python scripts/train.py \
	--config-path="../configs" \
	--config-name=pts_based_sampler \
	dataset=${dataset} \
	sampler=${sampler} \
	sample_steps=20 \
	gradient_steps=50000 \
	task_name=${task_name} \
	exp_name=${exp_name} \
	nn_condition=pointnet_simple \
	"${@:5}"
