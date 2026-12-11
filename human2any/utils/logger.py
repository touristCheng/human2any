# Adapted from pipelines/utils.py in CleanDiffuser (https://github.com/CleanDiffuserTeam/CleanDiffuser),
# Apache License 2.0; modified. See THIRD_PARTY_NOTICES.md.

import random
import os
import json
import wandb
import numpy as np
import torch
from omegaconf import OmegaConf


def make_dir(dir_path):
    """Create directory if it does not already exist."""
    try:
        os.makedirs(dir_path)
    except OSError:
        pass
    return dir_path


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


class Logger:
    """Writes the config, metrics.json and checkpoints to log_dir, and logs metrics to the active wandb run."""
    def __init__(self, log_dir, cfg):
        self._log_dir = make_dir(log_dir)
        self._model_dir = make_dir(self._log_dir / 'models')
        self._cfg = cfg

        OmegaConf.save(config=cfg, f=f"{self._log_dir}/config.yaml")

        self._wandb = wandb

    def log(self, d, category):
        assert category in ['train', 'inference']
        assert 'step' in d
        print(f"[{d['step']}]", " / ".join(f"{k} {v:.2f}" for k, v in d.items()))
        with (self._log_dir / "metrics.json").open("a") as f:
            f.write(json.dumps({"step": d['step'], **d}) + "\n")
        _d = dict()
        for k, v in d.items():
            _d[category + "/" + k] = v
        self._wandb.log(_d, step=d['step'])
        
    def save_agent(self, agent=None, identifier='final', extra=None):
        """Save the weights as agent.save() does, plus the entries of `extra` (e.g. the action
        normalization) in the same file."""
        if agent:
            fp = self._model_dir / f'model_{str(identifier)}.pt'
        torch.save({"model": agent.model.state_dict(), "model_ema": agent.model_ema.state_dict(),
                    **(extra or {})}, fp)
        print(f"model_{str(identifier)} saved")
