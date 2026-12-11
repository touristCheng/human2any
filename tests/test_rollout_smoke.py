"""Run the sim eval's execute_task on robosuite Stack, without mimiclabs.

cubeA plays the tool and cubeB the target; the samplers are tiny models trained on random data,
so the plans are meaningless. This checks that perception, sampling, motion-planner
verification and execution run end to end.
"""
import importlib.util
import os

import pytest
import torch

from conftest import REPO

os.environ.setdefault("MUJOCO_GL", "egl")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the eval code runs the samplers on cuda")


def load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_sim", REPO / "scripts" / "eval_sim.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("disable_steer", [True, False])
def test_execute_task_on_stack(tmp_path, cuda_checkpoints, disable_steer):
    import robosuite
    from robosuite.controllers import load_controller_config

    ev = load_eval_module()
    args = ev.build_parser().parse_args(
        ["--task_domain", "smoke", "--task_name", "stack", "--cam_h", "256", "--cam_w", "256",
         "--n_planners", "4"] + (["--disable_steer"] if disable_steer else []))
    ev.set_seed(args.seed)

    env = robosuite.make(
        "Stack", robots=["Panda"], has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
        camera_names=["agentview", "birdview", "sideview"], camera_heights=args.cam_h,
        camera_widths=args.cam_w, control_freq=20, horizon=1000, ignore_done=True,
        controller_configs=load_controller_config(default_controller="OSC_POSE"))
    # perception reads the joint positions from the observations, which robosuite leaves out by default
    for attr in ("enabled", "active"):
        env.modify_observable(observable_name="robot0_joint_pos", attribute=attr, modifier=True)
    env.reset()
    _, reset_rot = ev.get_controller_robot_pose(env, arm_name="right")
    ev.step_zero_actions(env=env, n_step=args.init_pause)

    tool, target = "cubeA", "cubeB"
    skills = [ev.Skill(type="attach", moving_obj="robot", static_obj=tool, ignore_p0=[], ignore_p1=[tool]),
              ev.Skill(type="detach", moving_obj=tool, static_obj=target,
                       ignore_p0=[tool], ignore_p1=[tool, target])]
    models, normalizers = ev.load_diffusion_models(
        model_paths=[str(cuda_checkpoints[s] / "models" / "model_2.pt") for s in ("grasp", "motion")])

    info = ev.execute_task(
        args=args, env=env, skill_desc=skills, post_action_type="up", n_samp=args.n_samp,
        m_weights=args.m_weights, disable_steering=args.disable_steer,
        objects_of_interest=[tool, target], objects_to_ignore=["Panda", "RethinkMount", "PandaGripper"],
        diffusion_models=models, horizons=[16, 16], normalizers=normalizers, action_dim=6,
        num_substeps=5, view_name="agentview", save_dir=str(tmp_path / "run"), save_interm_pred=False,
        reset_hand_orientation=reset_rot, obj_model_cache={}, tool_name=tool, target_name=target)

    assert len(info["images"]) > 0
    assert (tmp_path / "run" / "scores.npy").exists()
