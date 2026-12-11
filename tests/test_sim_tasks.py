"""Build the sim task envs with public mimiclabs + human2any.envs.mimiclabs_ext and reset them.

Needs mimiclabs (with its assets), LIBERO and mimicgen importable, and LIBERO configured
(LIBERO_CONFIG_PATH); skipped otherwise. Tasks with mugs also need the mug models, built by
scripts/setup_object_assets.py into human2any/assets/objects (or $HUMAN2ANY_OBJECT_ASSETS). By
default one task is built; set HUMAN2ANY_ALL_TASKS=1 for all of them.
"""
import os
import re

import pytest

from conftest import REPO

SUITE = REPO / "human2any" / "envs" / "human2any_suite"
ALL_TASKS = sorted(f"{p.parent.name}/{p.stem}" for p in SUITE.glob("*/*.bddl"))
TASKS = ALL_TASKS if os.environ.get("HUMAN2ANY_ALL_TASKS") else ["prepare_table/task1"]
# custom object category -> its model in customize_objects/
MODELS = {"customize_bowl_5": "bowl_5", "customize_mug_1": "mug_1", "customize_mug_5_7": "mug_57",
          "customize_mug_7": "mug_7", "customize_mug_8": "mug_8"}


def _import_ext():
    try:
        import human2any.envs.mimiclabs_ext as ext
    except (ImportError, EOFError) as e:  # EOFError: LIBERO asks for its config on first import
        pytest.skip(f"mimiclabs/LIBERO not available: {type(e).__name__}: {e}")
    return ext


@pytest.mark.parametrize("task", TASKS)
def test_task_env(task):
    ext = _import_ext()
    import robosuite
    from robosuite.controllers import load_controller_config
    import mimiclabs.mimiclabs.envs.bddl_utils as BDDLUtils
    from mimiclabs.mimiclabs.envs.bddl_base_domain import TASK_MAPPING

    bddl = str(SUITE / f"{task}.bddl")
    for category in re.findall(r"\s-\s+customize_\w+", open(bddl).read()):
        model = MODELS.get(category.split()[-1])
        if model and not os.path.isdir(os.path.join(ext.ASSET_DIR, "customize_objects", model)):
            pytest.skip(f"{model} not found in {ext.ASSET_DIR} (scripts/setup_object_assets.py builds the mugs)")

    problem = BDDLUtils.robosuite_parse_problem(bddl)
    env_class = TASK_MAPPING[problem["problem_name"]]
    assert env_class.__name__.startswith("Human2Any_")
    env = robosuite.make(
        env_class.__name__, bddl_file_name=bddl, robots=["Panda"], has_renderer=False,
        has_offscreen_renderer=False, use_camera_obs=False, control_freq=20, horizon=1000,
        ignore_done=True, controller_configs=load_controller_config(default_controller="OSC_POSE"))
    env.reset()
    assert not env._check_success()
    env.close()
