"""Build the mugs from mimicgen's and check them against the experiments'; needs a mimicgen clone."""
import importlib.util
import os
import subprocess
import sys

import pytest

from conftest import REPO


def test_setup_object_assets(tmp_path):
    spec = importlib.util.find_spec("mimicgen")
    if spec is None:
        pytest.skip("mimicgen not installed")
    mimicgen_dir = os.path.dirname(spec.submodule_search_locations[0])
    if not os.path.isdir(os.path.join(mimicgen_dir, "mimicgen", "models", "robosuite", "assets", "shapenet_core")):
        pytest.skip("mimicgen without its assets (a regular pip install); needs a clone")
    subprocess.run([sys.executable, "scripts/setup_object_assets.py", mimicgen_dir, "--out", str(tmp_path)],
                   cwd=REPO, check=True)
    assert sorted(os.listdir(tmp_path)) == ["mug_1", "mug_57", "mug_7", "mug_8"]
