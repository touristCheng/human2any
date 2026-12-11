"""Train each sampler for a few steps on random data and load it the way the rollout does."""
import numpy as np
import pytest
import torch

from conftest import train_sampler


@pytest.mark.parametrize("sampler", ["grasp", "motion"])
def test_train_and_load(tmp_path, sampler):
    work_dir = train_sampler(tmp_path, sampler)
    for name in ("config.yaml", "models/model_2.pt"):
        assert (work_dir / name).exists(), name
    checkpoint = torch.load(work_dir / "models" / "model_2.pt", map_location="cpu")
    assert set(checkpoint) == {"model", "model_ema", "Y_min", "Y_max"}

    from human2any.planning.joint_diffusion import load_diffusion_models
    models, normalizers = load_diffusion_models(model_paths=[str(work_dir / "models" / "model_2.pt")])
    assert len(models) == len(normalizers) == 1
    assert torch.equal(normalizers[0][0].cpu(), checkpoint["Y_min"].float())


def test_load_older_checkpoint(tmp_path):
    """Checkpoints without the normalization inside take it from Y_min.npy and Y_max.npy."""
    work_dir = train_sampler(tmp_path, "grasp")
    path = work_dir / "models" / "model_2.pt"
    checkpoint = torch.load(path, map_location="cpu")
    for key in ("Y_min", "Y_max"):
        np.save(work_dir / f"{key}.npy", checkpoint.pop(key).numpy())
    torch.save(checkpoint, path)

    from human2any.planning.joint_diffusion import load_diffusion_models
    _, normalizers = load_diffusion_models(model_paths=[str(path)])
    assert torch.equal(normalizers[0][0].cpu(), torch.from_numpy(np.load(work_dir / "Y_min.npy")).float())
