import json
import os.path
from human2any.utils.perception_utils import write_ply

import numpy as np
from termcolor import cprint

try:
	import mplib
	from mplib import Pose
except:
	pass

from human2any.utils.transform_utils import interpolate_object_trajectory


class MPLibPlanner(object):
	def __init__(
		self,
		base_pose,
		move_group="panda_hand",
		arm_dim=7,
		time_cost=0.2,
		time_step=0.05,
		scene_resolution=0.01,
	):
		asset_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "panda")
		urdf = f"{asset_dir}/panda.urdf"
		srdf = f"{asset_dir}/panda.srdf"
		# todo make this flexible (e.g., RBY1)

		self.mv_link_to_ctrl = np.array(
			[
				[-4.92624354e-04, -9.99999879e-01, -9.36859320e-12, -3.44339487e-12],
				[9.99999879e-01, -4.92624354e-04, -1.02778751e-13, -4.44262682e-14],
				[9.81549444e-14, -9.36864536e-12, 1.00000000e00, -9.65000000e-02],
				[0.00000000e00, 0.00000000e00, 0.00000000e00, 1.00000000e00],
			]
		)
		self.ctrl_to_mv_link = np.linalg.inv(self.mv_link_to_ctrl)

		# todo make this flexible (e.g., RBY1)

		self.time_cost = time_cost
		self.arm_dim = arm_dim
		self.time_step = time_step
		self.scene_reso = scene_resolution
		self.cur_scene_repr = None

		self.pts_names = []
		planner = mplib.Planner(
			urdf=urdf,
			srdf=srdf,
			move_group=move_group,
		)
		self.move_group = move_group
		self.planner = planner

		self.base_pose = base_pose
		self._config = dict(base_pose=base_pose, move_group=move_group, arm_dim=arm_dim,
						time_cost=time_cost, time_step=time_step, scene_resolution=scene_resolution)
		# self.planner.set_base_pose(Pose(base_pose))

	def clear_scene(self):
		for name in self.pts_names:
			self.remove_pts(name)

	def remove_pts(self, name):
		if name in self.pts_names:
			self.pts_names.remove(name)
		return self.planner.remove_point_cloud(name)

	def update_scene(self, scene_pts, name):
		"""

		:param scene_pts: (N, 3)
		:param name:
		:return:
		"""
		self.pts_names.append(name)
		world2base = np.linalg.inv(self.base_pose)
		scene_pts_h = np.concatenate(
			[scene_pts, np.ones((len(scene_pts), 1))],
			axis=1,
		)[
			..., None
		]  # (N, 4, 1)
		scene_pts_h = (world2base[None] @ scene_pts_h)[:, :3, 0]  # (N, 4, 1)
		self.cur_scene_repr = scene_pts_h
		self.planner.update_point_cloud(scene_pts_h, name=name, resolution=self.scene_reso)

	def attach_obj(self, grasp_pose, aabb, offset):
		aabb2obj = np.eye(4)
		aabb2obj[:3, 3] = offset
		robot2aabb = np.linalg.inv(aabb2obj) @ grasp_pose

		idx = self.planner.user_link_names.index(self.move_group)
		robot = self.planner.robot
		# self.planner.update_attached_sphere(radius=sphere_radius, pose=Pose(grasp_pose),
		#                                     art_name=robot.name, link_id=idx)
		adj_grasp_pose = robot2aabb @ self.mv_link_to_ctrl
		self.planner.update_attached_box(
			aabb, pose=Pose(adj_grasp_pose), art_name=robot.name, link_id=idx
		)

	def detach_obj(self, also_remove=True):
		self.planner.detach_object("panda_9_box", also_remove=also_remove)
		# self.planner.planning_world.detach_all_objects(also_remove=also_remove)
		# todo remove hard-coded names

	@staticmethod
	def _plan(plan_fn, *args, **kwargs):
		"""Call mplib's plan_pose / plan_qpos. When the time parameterization (TOPP) of the path it found
		fails, mplib raises RuntimeError("Fail to parameterize path"); that is a planning failure like the
		ones mplib reports in "status", and is returned as one instead of ending the episode."""
		try:
			return plan_fn(*args, **kwargs)
		except RuntimeError as e:
			if "parameterize" not in str(e):
				raise
			return {"status": f"TOPP failed: {e}"}

	def plan_to_pose(self, q0, tar_ctrl_pose, save_folder=""):
		if len(q0) == self.arm_dim:
			q0 = np.concatenate([q0, np.zeros(2)], axis=0)

		world2base = np.linalg.inv(self.base_pose)  # (-0.56, 0, 0.912)
		mv_link_pose = world2base @ tar_ctrl_pose @ self.mv_link_to_ctrl
		mv_link_pose = Pose(mv_link_pose)

		res = self._plan(
			self.planner.plan_pose,
			mv_link_pose, q0, time_step=self.time_step, planning_time=self.time_cost, wrt_world=True
		)

		if res["status"] == "Success":
			res["score"] = 1.0
			res["cartesian"] = self.convert_joint_to_ctrl_poses(res["position"])
			# self.dump_debug_info(res, save_folder) # uncomment to debug

		else:
			res["score"] = 0.0
			cur_ctrl_pose = self.convert_joint_to_ctrl_poses(q0[None])
			interp_ctrl_poses = np.concatenate([cur_ctrl_pose, tar_ctrl_pose[None]], axis=0)
			dist = np.linalg.norm(interp_ctrl_poses[0, :3, 3] - interp_ctrl_poses[1, :3, 3])
			interp_steps = int(dist / 0.05)
			if interp_steps < 2:
				res["cartesian"] = interp_ctrl_poses
			else:
				res["cartesian"] = interpolate_object_trajectory(interp_ctrl_poses, interp_steps)

			ik_status, q1 = self.planner.IK(
				self.planner._transform_goal_to_wrt_base(mv_link_pose),
				start_qpos=q0,
				n_init_qpos=10,
				return_closest=True,
			)
			if ik_status == "Success":
				res["position"] = np.array([q0, q1])
			else:
				res["position"] = np.array([q0, q0])

			mp_fail_reason = res["status"]
			cprint(f"motion planning failure reason: {mp_fail_reason}", "red")

		res["position"] = np.array(res["position"])[:, : self.arm_dim]
		# print("plan traj: ", res["position"].shape)

		return res

	def plan_traj(self, q0, tar_ctrl_poses, save_folder=""):
		if len(q0) == self.arm_dim:
			q0 = np.concatenate([q0, np.zeros(2)], axis=0)

		world2base = np.linalg.inv(self.base_pose)  # (-0.56, 0, 0.912)
		tar_mv_link_poses = world2base[None] @ tar_ctrl_poses @ self.mv_link_to_ctrl[None]

		cur_q = q0
		n = len(tar_mv_link_poses)
		qposes = []
		scores = []

		for i in range(n):
			tar_mv_pose = self.planner._transform_goal_to_wrt_base(Pose(tar_mv_link_poses[i]))
			ik_status, goal_qpos = self.planner.IK(
				tar_mv_pose, cur_q, n_init_qpos=10, return_closest=True
			)
			if ik_status != "Success":
				scores.append(0)
				qposes.append(cur_q)
			else:
				scores.append(1)
				qposes.append(goal_qpos)
				cur_q = goal_qpos

		qposes = np.array(qposes)

		res = self._plan(
			self.planner.plan_qpos, qposes, q0, time_step=self.time_step, planning_time=self.time_cost
		)

		if res["status"] == "Success":
			score_plan = 1.0
			if len(res["position"]) == 0:
				res["position"] = qposes

			# self.dump_debug_info(res, save_folder) # uncomment to debug

		else:
			score_plan = 0.0
			res["position"] = qposes

			tck_fail_reason = res["status"]
			cprint(f"motion planning failure reason: {tck_fail_reason}", "red")

		res["score"] = np.mean(scores) * (score_plan)

		# print("plan traj: ", res["position"].shape)

		res["position"] = np.array(res["position"])[:, : self.arm_dim]
		res["cartesian"] = tar_ctrl_poses

		return res

	def convert_joint_to_ctrl_poses(self, joint_traj):
		ctrl_poses = []
		for q in joint_traj:
			if len(q) == 7:
				q = np.concatenate([np.array(q), np.zeros(2)], axis=0)

			self.set_qpos(q)
			mv2world = self.get_link_pose(wrt_world=True)
			ctrl2world = mv2world @ self.ctrl_to_mv_link
			ctrl_poses.append(ctrl2world)
		return np.array(ctrl_poses)

	def set_qpos(self, q0):
		self.planner.robot.set_qpos(q0, True)

	def get_link_pose(self, wrt_world=True):
		idx = self.planner.user_link_names.index(self.move_group)
		link_pose = np.array(
			self.planner.pinocchio_model.get_link_pose(idx).to_transformation_matrix()
		)

		if wrt_world:
			link_pose = self.base_pose @ link_pose
		return link_pose

	def dump_debug_info(self, res, save_folder):

		qposes = np.array(res["position"])
		if qposes.shape[1] != 9:
			zero_pad = np.zeros((len(qposes), 2))
			qposes = np.concatenate([qposes, zero_pad], axis=1)

		os.makedirs(save_folder, exist_ok=True)
		write_ply(
			self.cur_scene_repr, np.zeros(self.cur_scene_repr.shape), f"{save_folder}/scene.ply"
		)
		att_obj = self.planner.planning_world.get_attached_object("panda_9_box")

		traj = {"robot_hand": [], "object": [], "grasp_pose": []}
		for q in qposes:
			self.set_qpos(q)
			# self.planner.planning_world.print_attached_body_pose()
			if att_obj is not None:
				global_pose = att_obj.get_global_pose().to_transformation_matrix()
				traj["object"].append(np.array(global_pose).tolist())
				grasp_pose = att_obj.get_pose().to_transformation_matrix()
				traj["grasp_pose"].append(np.array(grasp_pose).tolist())

			ee_pose = self.get_link_pose(wrt_world=False)
			traj["robot_hand"].append(np.array(ee_pose).tolist())

			# grasp_pose = att_obj.get_pose()
			# robot = self.planner.robot
			# robot_global_pose = robot.get_global_pose()
			# robot_base_pose = robot.get_base_pose()
			# print("obj global pose: ", global_pose)
			# print("link pose: ", att_obj.get_attached_link_global_pose())
			# print("obj grasp pose: ", grasp_pose)
			# print("robot base pose: ", robot_base_pose)

		with open(f"{save_folder}/poses.json", "w") as f:
			json.dump(traj, f, indent=4)
