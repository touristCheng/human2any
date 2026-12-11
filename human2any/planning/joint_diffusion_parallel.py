"""
Parallel variant of JointDiffusionPlanner.

The parallel class creates a persistent ProcessPoolExecutor (fork) so that
every worker process owns an independent mplib planner instance.  This bypasses
the Python GIL and enables true parallel motion planning across all M^K × N
tasks per steering step.
"""

import gc
import time
import multiprocessing
import concurrent.futures
import itertools
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import torch
from termcolor import cprint

from robosuite.utils.transform_utils import quat2mat, axisangle2quat

from human2any.utils.data_structure import Particle, ObjModel

from human2any.planning.joint_diffusion import JointDiffusionPlanner


# ─────────────────────────────────────────────────────────────────────────────
# Process-pool helpers
#
# Must be module-level so they are picklable by ProcessPoolExecutor.
# Workers are created with `fork`, so all parent-process imports are inherited;
# the planner is recreated fresh inside each worker via _mp_init_worker so that
# every process owns an independent mplib instance (no shared mutable state).
# ─────────────────────────────────────────────────────────────────────────────

_mp_planner = None   # set once per worker process by _mp_init_worker


def _mp_init_worker(planner_config: dict):
    """Called once when a worker process starts; creates a private planner."""
    global _mp_planner
    from human2any.planning.mplib_planner import MPLibPlanner
    _mp_planner = MPLibPlanner(**planner_config)


def _mp_vec6_to_pose(vec6):
    pose44 = np.eye(4)
    pose44[:3, 3]  = vec6[:3]
    pose44[:3, :3] = np.array(quat2mat(axisangle2quat(vec6[3:])))
    return pose44


def _mp_transform_pts(pose, pts):
    ones  = np.ones((len(pts), 1))
    pts_t = np.concatenate([pts, ones], axis=1)[..., None]
    pts_t = pose[None] @ pts_t
    return pts_t[:, :3, 0]


def _mp_construct_scene(sg: dict, obj_models: dict, ignored: list):
    scene = []
    for k in sg:
        if k in ignored:
            continue
        scene.append(_mp_transform_pts(sg[k], obj_models[k].pts))
    scene.append(obj_models["static_scene"].pts)
    return np.concatenate(scene, axis=0)


def _mp_additional_constraints(poses):
    v     = poses[-1, :2, 3] - poses[0, :2, 3]
    v_n   = v / np.linalg.norm(v)
    cos_t = np.clip(np.dot(v_n, np.array([-1., 0.])), -1., 1.)
    return 1. - np.abs(cos_t)


def _mp_attach_obj_models(shm_meta: dict) -> dict:
    """Reconstruct obj_models in a worker by attaching to named shared-memory blocks.

    Each pts array is copied out so the SharedMemory handle can be closed immediately,
    keeping the worker's memory management simple and the handle count bounded.
    """
    obj_models = {}
    for key, (shm_name, shape, dtype_str, aabb, offset) in shm_meta.items():
        shm = SharedMemory(name=shm_name, create=False)
        pts = np.ndarray(shape, dtype=np.dtype(dtype_str), buffer=shm.buf).copy()
        shm.close()
        obj_models[key] = ObjModel(pts=pts, aabb=aabb, offset=offset)
    return obj_models


def _mp_verify_task(args):
    """
    Standalone per-particle task executed in a worker process.

    args = (i, query, flag, skill_desc, q0, scene_graph, shm_meta,
            horizons, num_models, save_dir, save_intermediate,
            use_fast_traj, n_ik_samp)

    Returns (scores_i, plans_i) where scores_i is a (num_models, 2) ndarray.
    """
    (i, query, flag, skill_desc, q0, scene_graph, shm_meta,
     horizons, num_models, save_dir, save_intermediate,
     use_fast_traj, n_ik_samp) = args

    obj_models = _mp_attach_obj_models(shm_meta)
    planner = _mp_planner
    cur_scene_graph = scene_graph.copy()
    grip_pose       = None
    plans           = []
    cur_q           = q0
    scores_i        = np.zeros((num_models, 2))

    for k in range(num_models):
        sk = skill_desc[k]
        T  = horizons[k]

        pred_raw_poses = np.array([_mp_vec6_to_pose(query[k][t]) for t in range(T)])

        if sk.type == "attach":
            grasp_index        = horizons[k] // 2
            grip_pose          = pred_raw_poses[grasp_index]
            target_robot_poses = pred_raw_poses
            mp_target          = target_robot_poses[0]
        elif sk.type == "detach":
            rel_transforms     = (pred_raw_poses @ np.linalg.inv(pred_raw_poses[0:1]))[1:]
            target_robot_poses = rel_transforms @ grip_pose[None]
            mp_target          = target_robot_poses[0]
        else:
            raise NotImplementedError

        additional_score = (_mp_additional_constraints(target_robot_poses)
                            if sk.type == "detach" else 1.)

        # ---- phase 0: free-space approach ----
        tic = time.time()
        planner.clear_scene()
        pts0 = _mp_construct_scene(cur_scene_graph, obj_models, sk.ignore_p0)
        planner.update_scene(pts0, "scene")

        if save_intermediate:
            from human2any.utils.perception_utils import write_ply
            write_ply(pts0, np.zeros(pts0.shape), f"{save_dir}/{flag}_b{i}_k{k}_p0.ply")
            np.save(f"{save_dir}/raw_pred_b{i}_k{k}_{sk.type}.npy", pred_raw_poses)

        res1        = planner.plan_to_pose(cur_q, mp_target,
                                           save_folder=f"{save_dir}/{flag}_b{i}_k{k}_p0")
        joint_traj1 = np.array(res1["position"])
        cart_traj1  = np.array(res1["cartesian"])
        cprint(f"Planning [b:{i} | k:{k} | p1]: {time.time()-tic:.3f}s  Score: {res1['score']:.3f}",
               "light_magenta")
        scores_i[k, 0] = res1["score"] * 0.5
        plans.append(cart_traj1)

        # ---- phase 1: trajectory ----
        tic = time.time()
        planner.clear_scene()
        pts1 = _mp_construct_scene(cur_scene_graph, obj_models, sk.ignore_p1)
        planner.update_scene(pts1, "scene")

        if save_intermediate:
            write_ply(pts1, np.zeros(pts1.shape), f"{save_dir}/{flag}_b{i}_k{k}_p1.ply")

        if use_fast_traj:
            res2 = planner.plan_traj_fast(joint_traj1[-1], target_robot_poses,
                                          n_samp_per_seed=n_ik_samp,
                                          save_folder=f"{save_dir}/{flag}_b{i}_k{k}_p1")
        else:
            res2 = planner.plan_traj(joint_traj1[-1], target_robot_poses,
                                     save_folder=f"{save_dir}/{flag}_b{i}_k{k}_p1")

        joint_traj2 = np.array(res2["position"])
        cart_traj2  = np.array(res2["cartesian"])
        cprint(f"Planning [b:{i} | k:{k} | p2]: {time.time()-tic:.3f}s  Score: {res2['score']:.3f}",
               "light_magenta")
        scores_i[k, 1] = res2["score"] * 0.5 * additional_score
        plans.append(cart_traj2)
        cur_q = joint_traj2[-1]

        # ---- update scene graph ----
        if sk.type == "attach":
            T_l2i  = np.linalg.inv(cart_traj2[grasp_index]) @ cart_traj2[-1]
            i_pose = cur_scene_graph[sk.static_obj]
            cur_scene_graph[sk.static_obj] = i_pose @ T_l2i
            att    = obj_models[sk.static_obj]
            planner.attach_obj(grasp_pose=np.linalg.inv(i_pose) @ grip_pose,
                               aabb=att.aabb, offset=att.offset)
        elif sk.type == "detach":
            T_l2i  = np.linalg.inv(cart_traj2[0]) @ cart_traj2[-1]
            i_pose = cur_scene_graph[sk.moving_obj]
            cur_scene_graph[sk.moving_obj] = i_pose @ T_l2i
            planner.detach_obj(also_remove=True)
            grip_pose = None
        else:
            raise NotImplementedError

        if save_intermediate:
            post = _mp_construct_scene(cur_scene_graph, obj_models, [])
            write_ply(post, np.zeros(pts0.shape), f"{save_dir}/{flag}_b{i}_k{k}_post.ply")

    return scores_i, plans


# ─────────────────────────────────────────────────────────────────────────────
# Shared-memory mixin
# ─────────────────────────────────────────────────────────────────────────────

class _ShmObjModelsMixin:
    """Intercepts obj_models assignment to mirror pts arrays into shared memory.

    Workers attach to the blocks by name — no pickle serialization of point clouds.
    Must call self._init_shm() at the top of the subclass __init__ before super().
    """

    def _init_shm(self):
        self._shm_blocks: dict = {}   # key -> SharedMemory (keeps block alive in parent)
        self._shm_meta: dict = {}     # key -> (name, shape, dtype_str, aabb, offset)
        self._obj_models_store = None

    @property
    def obj_models(self):
        return self._obj_models_store

    @obj_models.setter
    def obj_models(self, value):
        self._obj_models_store = value
        if value is not None:
            self._rebuild_shm(value)

    def _rebuild_shm(self, obj_models: dict):
        for shm in self._shm_blocks.values():
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass
        self._shm_blocks.clear()
        self._shm_meta.clear()

        for key, om in obj_models.items():
            pts = np.ascontiguousarray(om.pts)
            shm = SharedMemory(create=True, size=pts.nbytes)
            np.ndarray(pts.shape, dtype=pts.dtype, buffer=shm.buf)[:] = pts
            self._shm_blocks[key] = shm
            self._shm_meta[key] = (shm.name, pts.shape, pts.dtype.str, om.aabb, om.offset)

    def __del__(self):
        if not hasattr(self, "_shm_blocks"):
            return
        for shm in list(self._shm_blocks.values()):
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# Parallel planner classes
# ─────────────────────────────────────────────────────────────────────────────

class ParallelJointDiffusionPlanner(_ShmObjModelsMixin, JointDiffusionPlanner):
    """
    Drop-in replacement for JointDiffusionPlanner.

    Uses a persistent ProcessPoolExecutor (fork) so each worker process owns an
    independent mplib planner — completely bypassing the Python GIL and enabling
    true parallel motion planning across all M^K × N tasks.
    """

    def __init__(self, diffusion_models: list,
                 normalizers,
                 horizons: list, action_dim: int,
                 planner,
                 n_planners: int,
                 save_intermdiate_samples=False,
                 disable_steering=False,
                 device="cuda",
                 save_dir="./"):
        self._init_shm()
        super().__init__(
            diffusion_models=diffusion_models,
            normalizers=normalizers,
            horizons=horizons,
            action_dim=action_dim,
            planner=planner,
            save_intermdiate_samples=save_intermdiate_samples,
            disable_steering=disable_steering,
            device=device,
            save_dir=save_dir,
        )
        self.n_workers = n_planners
        mp_ctx = multiprocessing.get_context("fork")
        self._executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=n_planners,
            mp_context=mp_ctx,
            initializer=_mp_init_worker,
            initargs=(planner._config,),
        )

    def _task_args(self, i, query, flag, n_ik_samp=0):
        query_i = [query[k][i] for k in range(len(query))]
        return (i, query_i, flag,
                self.skill_desc, self.q0, self.scene_graph, self._shm_meta,
                self.horizons, self.num_models, self.save_dir,
                self.save_intermdiate_samples,
                False,   # use_fast_traj = False for v2
                n_ik_samp)

    def verify_particles(self, query, flag):
        N      = query[0].shape[0]
        scores = np.zeros((N, self.num_models, 2))
        all_plans: dict = {}

        task_args = [self._task_args(i, query, flag) for i in range(N)]
        for i, (scores_i, plans_i) in enumerate(self._executor.map(_mp_verify_task, task_args)):
            scores[i]    = scores_i
            all_plans[i] = plans_i

        score = np.sum(scores, axis=(1, 2), keepdims=False)
        gc.collect()
        return score, all_plans

    def prune_particles(self, gradient_buff: list[Particle], t, start_steer_T):
        K = len(gradient_buff)
        M, N, _, _ = gradient_buff[0].grad.shape

        lists = [list(range(M)) for _ in range(K)]
        combs = list(itertools.product(*lists))  # M^K combinations
        n_combs = len(combs)

        scores_flat = np.zeros((n_combs, N))

        if self.disable_steering or (t > start_steer_T):
            print("use randomly generated score!")
        else:
            queries = [
                [self.to_numpy(gradient_buff[k].mean_samp[ind]) for k in range(K)]
                for ind in range(M)
            ]

            task_args = [
                self._task_args(i, [queries[comb[k]][k] for k, _ in enumerate(comb)],
                                f"{t}_{c}")
                for c, comb in enumerate(combs)
                for i in range(N)
            ]

            results = list(self._executor.map(_mp_verify_task, task_args))
            idx = 0
            for c in range(n_combs):
                for i in range(N):
                    scores_flat[c, i] = float(np.sum(results[idx][0]))
                    idx += 1

        score_buff = torch.from_numpy(scores_flat).to(self.device)  # (M^K, N)

        weighted_gradient = {k: [] for k in range(K)}
        select_index      = {k: [] for k in range(K)}
        best_scores       = []

        for i in range(N):
            best_comb_id = torch.argmax(score_buff[:, i])
            best_scores.append(score_buff[best_comb_id, i].reshape((-1,)))
            best_comb = combs[int(best_comb_id)]
            for k in range(K):
                w_id = best_comb[k]
                weighted_gradient[k].append(gradient_buff[k].grad[w_id, i])
                select_index[k].append(torch.tensor(w_id, device=self.device))

        for k in range(K):
            select_index[k]      = torch.stack(select_index[k], 0)
            weighted_gradient[k] = torch.stack(weighted_gradient[k], 0)

        best_scores = torch.cat(best_scores).detach().cpu().numpy()
        gc.collect()
        return weighted_gradient, select_index, best_scores
