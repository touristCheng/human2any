import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def make_dataset(path, n_split, n=64, n_pts=512, horizon=16, action_dim=6):
    """Random data in the training format: point clouds (n, n_pts * n_split, 3), labels (n, horizon, action_dim)."""
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f["data"] = (rng.normal(size=(n, n_pts * n_split, 3)) * 0.05).astype(np.float32)
        f["label"] = (rng.normal(size=(n, horizon, action_dim)) * 0.1).astype(np.float32)


def train_sampler(out_dir, sampler, steps=2, device="cpu"):
    """Train a sampler for `steps` gradient steps on random data; returns the checkpoint dir."""
    dataset = out_dir / f"{sampler}.h5"
    make_dataset(dataset, n_split=1 if sampler == "grasp" else 2)
    work_dir = out_dir / f"{sampler}_ckpt"
    subprocess.run(
        [sys.executable, "scripts/train.py", f"dataset={dataset}", f"sampler={sampler}",
         "task_name=smoke", "nn_condition=pointnet_simple", f"gradient_steps={steps}",
         "save_freq=1", "log_freq=1", f"device={device}", "wandb_mode=disabled", f"work_dir={work_dir}"],
        cwd=REPO, check=True)
    return work_dir


@pytest.fixture(scope="session")
def cuda_checkpoints(tmp_path_factory):
    """Tiny grasp and motion checkpoints on the GPU, as the rollout puts its inputs on cuda."""
    out = tmp_path_factory.mktemp("ckpts")
    return {s: train_sampler(out, s, device="cuda") for s in ("grasp", "motion")}
