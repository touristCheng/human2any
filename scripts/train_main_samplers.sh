#!/bin/bash
# Train the samplers of the three task domains (pour_in_bowl, hang_mug_tree, prepare_table);
# long_horizon uses the same ones. Run from the repo root.
set -euo pipefail

grasp=data/grasp_data/franka
motion=data/motion_data/sim

# grasp samplers
bash scripts/train.sh grasp mug_handle_side $grasp/grasp_mug_handle_side/2026-03-21-16-20-46.h5
bash scripts/train.sh grasp mug_rim $grasp/grasp_mug_rim/2026-03-25-11-31-40.h5
bash scripts/train.sh grasp bowl_rim $grasp/grasp_bowl_rim/2026-03-31-11-55-08.h5
bash scripts/train.sh grasp brush $grasp/grasp_brush/2026-03-31-14-48-28.h5
# motion samplers
bash scripts/train.sh motion mug_bowl $motion/motion_mug_bowl/pour_mug_bowl_sim_2026-03-29-23-37-58.h5
bash scripts/train.sh motion mug_tree $motion/motion_mug_tree/2026-05-21-02-40-18.h5
bash scripts/train.sh motion bowl_plate $motion/motion_bowl_plate/2026-05-26-20-47-55.h5
bash scripts/train.sh motion food_bowl $motion/motion_food_bowl/2026-05-26-20-48-23.h5
