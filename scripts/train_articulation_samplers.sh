#!/bin/bash
# Train the samplers of the drawer tasks (articulation domain). Run from the repo root.
set -euo pipefail

# grasp sampler for the drawer handle
bash scripts/train.sh grasp drawer_handle data/grasp_data/franka/grasp_drawer_handle/2026-08-08-20-36-51.h5
# motion samplers
bash scripts/train.sh motion open_drawer data/motion_data/sim/motion_open_drawer/2026-08-08-16-37-59.h5
bash scripts/train.sh motion close_drawer data/motion_data/sim/motion_close_drawer/2026-08-08-16-38-00.h5
bash scripts/train.sh motion food_drawer data/motion_data/sim/motion_food_drawer/2026-08-09-15-35-10.h5
