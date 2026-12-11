"""A failed time parameterization (TOPP) in mplib is a planning failure, not an error that ends the episode."""
import numpy as np
import pytest

pytest.importorskip("mplib")
from human2any.planning.mplib_planner import MPLibPlanner  # noqa: E402

Q0 = np.array([0.0, -0.4, 0.0, -2.4, 0.0, 2.0, 0.8])


def topp_fails(*args, **kwargs):
    raise RuntimeError("Fail to parameterize path")  # what mplib's Planner.TOPP raises


@pytest.fixture
def planner():
    p = MPLibPlanner(base_pose=np.eye(4))
    target = p.convert_joint_to_ctrl_poses(Q0[None])[0]
    target[:3, 3] += [0.05, 0.0, -0.05]
    return p, target


def test_plan_to_pose_topp_failure(planner, monkeypatch):
    p, target = planner
    monkeypatch.setattr(p.planner, "plan_pose", topp_fails)
    res = p.plan_to_pose(Q0, target)
    assert res["score"] == 0.0
    assert res["status"].startswith("TOPP failed")
    assert res["position"].shape[1] == 7 and len(res["cartesian"]) >= 2


def test_plan_traj_topp_failure(planner, monkeypatch):
    p, target = planner
    monkeypatch.setattr(p.planner, "plan_qpos", topp_fails)
    res = p.plan_traj(Q0, target[None].repeat(3, axis=0))
    assert res["score"] == 0.0
    assert res["position"].shape == (3, 7)


def test_other_errors_still_raise(planner, monkeypatch):
    p, target = planner

    def other_error(*args, **kwargs):
        raise RuntimeError("something else")

    monkeypatch.setattr(p.planner, "plan_pose", other_error)
    with pytest.raises(RuntimeError, match="something else"):
        p.plan_to_pose(Q0, target)
