#!/bin/bash
# Write the SLURM jobs for the sim experiments in the paper (50 seeds per task).
#
#   bash slurm/paper_experiments.sh [make_eval_jobs.py options, e.g. --partition NAME]
#   bash slurm/jobs/<exp-name>/submit_all.sh
#   python slurm/count_results.py eval_results/<exp-name>
set -euo pipefail
cd "$(dirname "$0")/.."

opts=("$@")
make_jobs() { python slurm/make_eval_jobs.py "${opts[@]}" "$@"; }

# ours and rejection sampling (the baseline, or no steering) run with the same samples (n_samp),
# particles (m_weights) and planning_time_step in every experiment; rejection sampling only turns
# steering off. These are also the eval defaults, as are start_steer_T (20) and
# control_limit_ratio (0.85).
common=(--n_samp 4 --m_weights 4 --n_planners 16 --planning_time_step 0.05)

# main results
for domain_tasks in "hang_mug_tree task1 task2 task3" \
                    "pour_in_bowl task1 task2 task3" \
                    "prepare_table task1 task2 task3"; do
    read -r domain tasks <<< "$domain_tasks"
    make_jobs --task-domain "$domain" --task-names $tasks --exp-name ours -- "${common[@]}"
    make_jobs --task-domain "$domain" --task-names $tasks --exp-name baseline -- "${common[@]}" --disable_steer
done

# multi-stage tasks
for domain in long_horizon articulation; do
    make_jobs --task-domain $domain --task-names task1 --exp-name $domain -- "${common[@]}"
    make_jobs --task-domain $domain --task-names task1 --exp-name ${domain}_reject_sampling \
        -- "${common[@]}" --disable_steer
done

# data scaling: pour_in_bowl motion samplers trained on <n> demos, with and without steering
scaling_ckpts=(
    600:./diffusion_models/latest_pts_based_sampler/scaling_2/q600/motion_mug_bowl_20260528_063357
    1200:./diffusion_models/latest_pts_based_sampler/scaling_2/q1200/motion_mug_bowl_20260528_063357
    1800:./diffusion_models/latest_pts_based_sampler/scaling_2/q1800/motion_mug_bowl_20260528_063357
    2400:./diffusion_models/latest_pts_based_sampler/scaling_2/q2400/motion_mug_bowl_20260528_063357
    3000:./diffusion_models/latest_pts_based_sampler/scaling/q3000/motion_mug_bowl_20260527_200459
)
for entry in "${scaling_ckpts[@]}"; do
    n=${entry%%:*}
    ckpt=${entry#*:}
    make_jobs --task-domain pour_in_bowl --task-names task1 task2 task3 --exp-name scaling_$n \
        -- --motion_ckpt "$ckpt" "${common[@]}"
    make_jobs --task-domain pour_in_bowl --task-names task1 task2 task3 --exp-name scaling_${n}_no_steering \
        -- --motion_ckpt "$ckpt" "${common[@]}" --disable_steer
done

# intermediate diffusion samples for the figures
make_jobs --task-domain pour_in_bowl --task-names task1_narrow --seeds 0:16 --exp-name viz \
    -- --n_samp 1 --disable_steer --save_interm_pred --planning_time_step 0.05
