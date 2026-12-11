#!/bin/bash
# Data scaling: pour_in_bowl motion samplers trained on 600 to 3000 sim demos, in parallel.
# Run from the repo root; checkpoints go to diffusion_models/latest_pts_based_sampler_q<n>/.
set -euo pipefail

data=data/motion_data/sim/motion_mug_bowl
bash scripts/train.sh motion mug_bowl $data/pour_mug_bowl_sim_2026-05-28-03-22-39_r10_s2_q60.h5 latest_pts_based_sampler_q600 &
bash scripts/train.sh motion mug_bowl $data/pour_mug_bowl_sim_2026-05-28-03-23-21_r20_s4_q240.h5 latest_pts_based_sampler_q1200 &
bash scripts/train.sh motion mug_bowl $data/pour_mug_bowl_sim_2026-05-28-03-23-50_r40_s8_q960.h5 latest_pts_based_sampler_q1800 &
bash scripts/train.sh motion mug_bowl $data/pour_mug_bowl_sim_2026-05-28-03-26-20_r40_s16_q1920.h5 latest_pts_based_sampler_q2400 &
bash scripts/train.sh motion mug_bowl $data/pour_mug_bowl_sim_2026-05-27-11-32-18_q3000.h5 latest_pts_based_sampler_q3000 &
wait
