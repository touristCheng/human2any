# Human2Any

Code of the simulation experiments of **Human2Any: Human-to-Robot Transfer via Constraint-Aware
Compositional Planning** ([arXiv:2606.28813](https://arxiv.org/abs/2606.28813),
[project page](https://human2any.github.io/)): training the grasp and motion samplers, and evaluating
the planner on the simulated tasks. The trained samplers and their training data are on Hugging Face
([checkpoints](https://huggingface.co/scheng94/human2any),
[data](https://huggingface.co/datasets/scheng94/human2any-data)). The real-robot code and the data
generation are not part of this repository.

## Installation

Linux with an NVIDIA GPU (the evaluation runs the samplers on CUDA) and Python 3.10 or newer.

```bash
git clone https://github.com/touristCheng/human2any.git && cd human2any
conda create -n human2any python=3.10 -y && conda activate human2any
pip install -e ".[test]"
# CleanDiffuser pins old versions of its requirements; pyproject.toml lists what its modules need
pip install --no-deps "git+https://github.com/CleanDiffuserTeam/CleanDiffuser.git@05f17fc9dbeae7c19a5e264632c9ae9aaac5994e"
```

The tasks run in [mimiclabs](https://github.com/GaTech-RL2/mimiclabs), which builds on LIBERO,
mimicgen and robomimic. Install them from these commits:

```bash
mkdir -p thirdparty && cd thirdparty
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git && git -C LIBERO checkout 8f1084e
git clone https://github.com/NVlabs/mimicgen.git && git -C mimicgen checkout 72bd767
git clone https://github.com/ARISE-Initiative/robomimic.git && git -C robomimic checkout e10526b
git clone https://github.com/GaTech-RL2/mimiclabs.git && git -C mimiclabs checkout 0b81d7e
pip install --no-deps -e mimicgen -e robomimic -e mimiclabs
# LIBERO's top-level package has no __init__.py, so an editable install would not expose it
echo "$PWD/LIBERO" > "$(python -c 'import site; print(site.getsitepackages()[0])')/libero.pth"
pip install bddl easydict transforms3d "gdown<6"  # mimiclabs' download script needs gdown < 6
(cd mimiclabs/mimiclabs/mimiclabs && python scripts/download_mimiclabs_assets.py)  # scenes, objects: 1.1 GB
cd ..
echo n | python -c "import libero.libero"  # LIBERO asks once where to keep its data; writes ~/.libero
python scripts/setup_object_assets.py thirdparty/mimicgen  # the mug models, from mimicgen's
```

The mug models of the tasks are mimicgen's ShapeNet mugs, which the last command copies from the
mimicgen clone (a regular pip install of mimicgen leaves its models out); the bowl model is in this
repository. pip may warn that mimicgen and robomimic miss some of their requirements; the tasks do
not use those parts. On a machine without a display, set `MUJOCO_GL=egl`.

The experiments ran with Python 3.10, torch 2.1.2, numpy 1.24.0, robosuite 1.4.1 and mujoco 3.1.1.
These steps are also tested with the versions pip installs today (Python 3.11, torch 2.15, numpy
1.26, mujoco 3.1.6).

## Checkpoints and data

From the root of the repository:

```bash
hf download scheng94/human2any --local-dir diffusion_models  # 17 samplers, 9.4 GB
hf download scheng94/human2any-data --repo-type dataset --local-dir data  # for training, 1.7 GB
```

The evaluation reads the samplers from `diffusion_models/latest_pts_based_sampler/`, and the training
scripts read the data from `data/`.

## Evaluation

One episode, here of the first pour mug into bowl task with seed 0:

```bash
python scripts/eval_sim.py --task_domain pour_in_bowl --task_name task1 --seed 0 --save_dir eval_results/test
```

The episode is written to `eval_results/test/pour_in_bowl_task1/trial_0_<time>/`: `result_True.txt`
or `result_False.txt`, a video (`out.mp4`), the arguments (`args.txt`) and timings
(`durations.json`). The defaults are the settings of the experiments: steering on 4 samples with 4
particles each, 16 motion planners in parallel. `--disable_steer` turns steering off, which gives the
rejection-sampling baseline.

| task domain | task names |
|---|---|
| `pour_in_bowl` | `task1`, `task2`, `task3` |
| `hang_mug_tree` | `task1`, `task2`, `task3` |
| `prepare_table` | `task1`, `task2`, `task3` |
| `long_horizon` | `task1` |
| `articulation` | `task1` |

`configs/sim_tasks.yaml` gives the subtasks of each domain and their samplers; the task files are in
`human2any/envs/human2any_suite/`.

### All experiments

The experiments run 50 seeds per task, one SLURM job each:

```bash
bash slurm/paper_experiments.sh --partition <partition>  # writes the jobs to slurm/jobs/<experiment>/
bash slurm/jobs/ours/submit_all.sh  # submits one experiment
python slurm/summarize_results.py  # success rate of each experiment and task
python slurm/resubmit_missing.py ours --submit  # jobs without a result, e.g. preempted ones
```

| experiment | |
|---|---|
| `ours`, `baseline` | the three task domains, with and without steering |
| `long_horizon`, `articulation` and their `_reject_sampling` | the multi-stage tasks, with and without steering |
| `scaling_<n>`, `scaling_<n>_no_steering` | pour mug into bowl with motion samplers trained on less data, `n` = 600 to 3000 |
| `viz` | intermediate samples for the figures |

A job takes one GPU, 6 CPUs and 5 GB of memory; `python slurm/make_eval_jobs.py --help` lists the
options that `paper_experiments.sh` passes on (`--memory`, `--sbatch=--exclude=<nodes>`, ...). Results
are written to `eval_results/<experiment>/`, and slurm logs to `slurm_logs/`. Without SLURM, run the
seeds in a loop and count the results:

```bash
for seed in $(seq 0 49); do
    python scripts/eval_sim.py --task_domain pour_in_bowl --task_name task1 --seed $seed --save_dir eval_results/ours
done
python slurm/count_results.py eval_results/ours
```

## Training

```bash
bash scripts/train.sh SAMPLER TASK_NAME DATASET [EXP_NAME] [overrides]
# e.g. the motion sampler of pour mug into bowl
bash scripts/train.sh motion mug_bowl data/motion_data/sim/motion_mug_bowl/pour_mug_bowl_sim_2026-03-29-23-37-58.h5
```

`SAMPLER` is `grasp` or `motion`. A run trains for 50,000 steps and saves a checkpoint every 10,000
to `diffusion_models/EXP_NAME/<sampler>_<task name>_<time>/` (`EXP_NAME` defaults to
`latest_pts_based_sampler`); the released samplers are those of step 40,000. The training data of
each released sampler is listed on its Hugging Face page and in its `config.yaml`.
`scripts/train_main_samplers.sh`, `scripts/train_articulation_samplers.sh` and
`scripts/train_scaling_samplers.sh` train the samplers of the three task domains (and long_horizon), of
the articulation task and of the scaling experiment: the 17 released samplers. Overrides of `configs/pts_based_sampler.yaml`
follow `EXP_NAME`, e.g. `wandb_mode=disabled` (runs log to Weights & Biases offline by default).

## Tests

```bash
pytest tests  # training, loading and an episode on robosuite (the last needs a GPU)
HUMAN2ANY_ALL_TASKS=1 pytest tests/test_sim_tasks.py  # builds every task (default: one)
```

## Repository layout

| | |
|---|---|
| `human2any/models/` | point-cloud encoders of the samplers |
| `human2any/planning/` | sampling with steering, verified by motion planning with MPlib |
| `human2any/envs/` | the tasks on mimiclabs, and their task files (`human2any_suite/`) |
| `human2any/assets/` | the Panda model of the motion planner, and object models |
| `scripts/` | training, evaluation, `setup_object_assets.py` |
| `configs/` | training settings, and the task domains with their samplers |
| `slurm/` | writing the evaluation jobs and summarizing their results |

## License

The code is released under the MIT License (`LICENSE`), except for the parts from other projects
listed in `THIRD_PARTY_NOTICES.md`. The bowl model (`human2any/assets/objects/customize_objects/bowl_5/`)
is from [RoboCasa](https://github.com/robocasa/robocasa), CC BY 4.0. The mug models, copied from
mimicgen by `setup_object_assets.py`, are under mimicgen's NVIDIA License (non-commercial). The
checkpoints and data on Hugging Face are released under CC BY-NC 4.0.

## Citation

```bibtex
@article{cheng2026human2any,
  title   = {Human2Any: Human-to-Robot Transfer via Constraint-Aware Compositional Planning},
  author  = {Cheng, Shuo and Zhang, Chuye and Cueva, Alfred and Garrett, Caelan and Mandlekar, Ajay and Xu, Danfei},
  journal = {arXiv preprint arXiv:2606.28813},
  year    = {2026}
}
```

## Acknowledgements

The simulation builds on [mimiclabs](https://github.com/GaTech-RL2/mimiclabs),
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
[robosuite](https://github.com/ARISE-Initiative/robosuite) and [MuJoCo](https://mujoco.org/); the
samplers on [CleanDiffuser](https://github.com/CleanDiffuserTeam/CleanDiffuser); the motion planning
on [MPlib](https://github.com/haosulab/MPlib). Object models come from
[mimicgen](https://github.com/NVlabs/mimicgen) and [RoboCasa](https://github.com/robocasa/robocasa).
