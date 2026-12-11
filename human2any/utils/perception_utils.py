# bilinear_interpolate and transform_from_pixels_to_world are from robosuite/utils/camera_utils.py in
# robosuite (https://github.com/ARISE-Initiative/robosuite), Copyright (c) 2022 Stanford Vision and
# Learning Lab and UT Robot Perception and Learning Lab, MIT License. See THIRD_PARTY_NOTICES.md.

import numpy as np
import cv2
from robosuite.utils.camera_utils import get_camera_transform_matrix, get_real_depth_map
from robosuite.utils.transform_utils import quat2mat
from human2any.utils.data_structure import ObjModel
import os
import os.path as osp
import open3d as o3d
import fpsample
from termcolor import cprint

def get_pixels_map(height, width, stride=1):
	pixels_map = np.moveaxis(np.indices(dimensions=(height, width)), 0, -1)
	return pixels_map[::stride, ::stride, ...]

def bilinear_interpolate(im, x, y):
	"""
	Bilinear sampling for pixel coordinates x and y from source image im.
	Taken from https://stackoverflow.com/questions/12729228/simple-efficient-bilinear-interpolation-of-images-in-numpy-and-python
	"""
	x = np.asarray(x)
	y = np.asarray(y)

	x0 = np.floor(x).astype(int)
	x1 = x0 + 1
	y0 = np.floor(y).astype(int)
	y1 = y0 + 1

	x0 = np.clip(x0, 0, im.shape[1] - 1)
	x1 = np.clip(x1, 0, im.shape[1] - 1)
	y0 = np.clip(y0, 0, im.shape[0] - 1)
	y1 = np.clip(y1, 0, im.shape[0] - 1)

	Ia = im[y0, x0].squeeze()
	Ib = im[y1, x0].squeeze()
	Ic = im[y0, x1].squeeze()
	Id = im[y1, x1].squeeze()

	wa = (x1 - x) * (y1 - y)
	wb = (x1 - x) * (y - y0)
	wc = (x - x0) * (y1 - y)
	wd = (x - x0) * (y - y0)

	z = wa * Ia + wb * Ib + wc * Ic + wd * Id
	return z

def transform_from_pixels_to_world(pixels, depth_map, camera_to_world_transform):
	"""
	Helper function to take a batch of pixel locations and the corresponding depth image
	and transform these points from the camera frame to the world frame.

	Args:
		pixels (np.array): pixel coordinates of shape [..., 2]
		depth_map (np.array): depth images of shape [..., H, W, 1]
		camera_to_world_transform (np.array): 4x4 Tensor to go from pixel coordinates to world
			coordinates.

	Return:
		points (np.array): 3D points in robot frame of shape [..., 3]
	"""

	# make sure leading dimensions are consistent

	# sample from the depth map using the pixel locations with bilinear sampling
	pixels = pixels.astype(float)
	im_h, im_w = depth_map.shape[:2]

	depth_map_reshaped = depth_map.reshape(im_h, im_w, 1)
	z = bilinear_interpolate(im=depth_map_reshaped, x=pixels[..., 1], y=pixels[..., 0])

	# z = z.reshape(*depth_map_leading_shape, 1)  # shape [..., 1]
	z = np.expand_dims(z, -1)

	# form 4D homogenous camera vector to transform - [x * z, y * z, z, 1]
	# (note that we need to swap the first 2 dimensions of pixels to go from pixel indices
	# to camera coordinates)
	cam_pts = [pixels[..., 1:2] * z, pixels[..., 0:1] * z, z, np.ones_like(z)]
	cam_pts = np.concatenate(cam_pts, axis=-1)  # shape [..., 4]

	# batch matrix multiplication of 4 x 4 matrix and 4 x 1 vectors to do camera to robot frame transform
	mat_reshape = [1] * len(cam_pts.shape[:-1]) + [4, 4]
	cam_trans = camera_to_world_transform.reshape(mat_reshape)  # shape [..., 4, 4]
	points = np.matmul(cam_trans, cam_pts[..., None])[..., 0]  # shape [..., 4]
	return points[..., :3]

def generate_point_cloud(obj_id, dep, seg, cam2world):
	assert len(dep.shape) == 2, dep.shape
	assert len(seg.shape) == 2, seg.shape
	h, w = dep.shape[:2]
	coords = get_pixels_map(height=h, width=w, )
	seg = seg.reshape((h, w))

	obj_mask = np.array(seg == obj_id, dtype="uint8")

	kernel = np.ones((3, 3), np.uint8)
	# Using cv2.erode() method
	obj_mask = cv2.erode(obj_mask, kernel)

	# _, axs = plt.subplots(1, 2)
	# axs[0].imshow(seg)
	# axs[1].imshow(obj_mask)
	# plt.show()
	# assert 0

	coords = coords[obj_mask>0]
	# colors = rgb[seg == obj_id]
	points = transform_from_pixels_to_world(coords, dep, cam2world)
	return points

def sample_points(tar_n, points):
	cur_n = points.shape[0]
	num_r = tar_n // cur_n + int(tar_n % cur_n != 0)
	tiled_points = np.repeat(points, repeats=num_r, axis=0)
	inds = np.arange(0, cur_n * num_r)
	np.random.shuffle(inds)
	return tiled_points[inds[:tar_n], :]


def extract_scene_graph(objects_of_interest, obs, env=None):
	scene_graph = {}
	for k in objects_of_interest:
		pose44 = np.eye(4)
		if f"{k}_pos" in obs and f"{k}_quat" in obs:
			pose44[:3, 3] = obs[f"{k}_pos"]
			pose44[:3, :3] = quat2mat(obs[f"{k}_quat"])
		else:
			if env is None:
				raise KeyError(f"No observation pose is available for '{k}'")
			try:
				geom_id = env.sim.model.geom_name2id(k)
			except (KeyError, ValueError):
				raise KeyError(f"'{k}' is neither an observed instance nor a MuJoCo geom")
			pose44[:3, 3] = env.sim.data.geom_xpos[geom_id]
			pose44[:3, :3] = env.sim.data.geom_xmat[geom_id].reshape(3, 3)
		scene_graph[k] = pose44

	return scene_graph

def transform_pts(pose, pts):
	pose_inv = np.linalg.inv(pose)[None,] # (1, 4, 4)
	ones = np.ones((len(pts), 1)) # (n, 1)
	pts_t = np.concatenate([pts, ones], axis=1)[..., None] # (n, 4, 1)
	pts_cano = (pose_inv @ pts_t)[:, :3, 0]
	return pts_cano

def get_instance_pts(env, objects_to_ignore, cam_name, h, w, ):

	convention = -1

	inst_name2id = {inst: i for i, inst in enumerate(list(env.model.instances_to_ids.keys()))}
	inst_mapping = {idn: inst_name2id[inst] for idn, inst in env.model.geom_ids_to_instances.items()}

	# cls_name2id = {cls: i for i, cls in enumerate(list(env.model.classes_to_ids.keys()))}
	# cls_mapping = {idn: cls_name2id[cls] for idn, cls in env.model.geom_ids_to_classes.items()}

	world2cam = get_camera_transform_matrix(sim=env.sim, camera_name=cam_name,
											camera_height=h, camera_width=w)

	segm, dep = env.sim.render(camera_name=cam_name, width=w, height=h,
							   depth=True, segmentation=True)

	segm = segm[::convention, :, 1]
	dep = dep[::convention]

	# Map raw IDs to grouped IDs if we're using instance or class-level segmentation

	# import matplotlib.pyplot as plt
	# _, axs = plt.subplots(1, 2)
	# axs[0].imshow(dep)
	# axs[1].imshow(segm)
	# plt.show()

	dep = get_real_depth_map(sim=env.sim, depth_map=dep)

	inst_segm = (
			np.fromiter(map(lambda x: inst_mapping.get(x, -1), segm.flatten()),
						dtype=np.int32).reshape(h, w) + 1)

	scene_pts = {}

	for name, obj_id in inst_name2id.items():
		ignore = False
		for pref in objects_to_ignore:
			if pref in name:
				ignore = True
		if not ignore:
			obj_pts = generate_point_cloud(obj_id+1, dep=dep, seg=inst_segm,
										   cam2world=np.linalg.inv(world2cam),
										   )
			scene_pts[name] = obj_pts

	# _, axs = plt.subplots(1, 3)
	# axs[0].imshow(dep)
	# axs[1].imshow(inst_segm)
	# axs[2].imshow(cls_segm)
	# plt.show()
	# for k, v in scene_pts.items():
	# 	print(k, v.shape)

	return scene_pts


def get_part_pts(env, objects_to_ignore, cam_name, h, w, ):
	convention = -1

	world2cam = get_camera_transform_matrix(sim=env.sim, camera_name=cam_name,
											camera_height=h, camera_width=w)

	segm, dep = env.sim.render(camera_name=cam_name, width=w, height=h,
							   depth=True, segmentation=True)

	segm = segm[::convention, :, 1]
	dep = dep[::convention]
	dep = get_real_depth_map(sim=env.sim, depth_map=dep)
	cam2world = np.linalg.inv(world2cam)
	scene_pts = {}

	for geom_id, instance_name in env.model.geom_ids_to_instances.items():
		part_name = env.sim.model.geom_id2name(geom_id)
		if part_name is None or any(pref in instance_name or pref in part_name
								 for pref in objects_to_ignore):
			continue
		scene_pts[part_name] = generate_point_cloud(
			obj_id=geom_id, dep=dep, seg=segm, cam2world=cam2world)

	return scene_pts


def get_perception(env, objects_of_interest, objects_to_ignore, cam_names, h, w, n_pts=512,
				   include_part_segmentation=False, reusable_obj_models=None):

	def _scale_object(pts, scale=1.1):
		_center = np.mean(pts, axis=0, keepdims=True)
		_pts = pts - _center
		_pts *= scale
		_pts += _center
		return _pts

	obs = env._get_observations(force_update=True)
	part_name_to_instance = {
		env.sim.model.geom_id2name(geom_id): instance_name
		for geom_id, instance_name in env.model.geom_ids_to_instances.items()
		if env.sim.model.geom_id2name(geom_id) is not None
	}
	articulated_instances = (
		{part_name_to_instance[name] for name in objects_of_interest
		 if name in part_name_to_instance}
		if include_part_segmentation else set()
	)

	fused_pts = {}
	for cam_name in cam_names:
		instance_point_clouds = get_instance_pts(env=env, cam_name=cam_name, h=h, w=w,
											 objects_to_ignore=objects_to_ignore)
		if articulated_instances:
			part_point_clouds = get_part_pts(env=env, cam_name=cam_name, h=h, w=w,
										 objects_to_ignore=objects_to_ignore)
			scene_point_clouds = {
				name: points for name, points in instance_point_clouds.items()
				if name not in articulated_instances
			}
			scene_point_clouds.update({
				name: points for name, points in part_point_clouds.items()
				if part_name_to_instance.get(name) in articulated_instances
			})
		else:
			scene_point_clouds = instance_point_clouds

		for k, v in scene_point_clouds.items():
			if len(v):
				fused_pts.setdefault(k, []).append(v)

	for k in fused_pts:
		if (reusable_obj_models is not None
				and k in objects_of_interest and k in reusable_obj_models):
			continue
		fused_k = np.concatenate(fused_pts[k], axis=0)
		# fused_k = sample_points(n_pts, fused_k) #
		print(f"fused pts: {k}", fused_k.shape)

		M = len(fused_k)
		if n_pts > M:
			# randomly repeat some existing points
			idx = np.random.choice(M, size=(n_pts - M), replace=True)
			padding = fused_k[idx]  # (n_pts - M, 3)
			fused_k = np.concatenate([fused_k, padding], axis=0)
			cprint(f"Object {k} has insufficient points: {fused_k.shape}", "red")
		else:
			_sp_idx = fpsample.bucket_fps_kdtree_sampling(fused_k, n_pts)
			fused_k = fused_k[_sp_idx]
		fused_pts[k] = fused_k

	pose_graph = extract_scene_graph(objects_of_interest, obs, env=env)

	desk_surface = np.random.uniform(-1., 1., (1024, 3))
	# desk_surface[:, 2] = -0.005
	desk_surface[:, 2] = -0.04
	desk_surface += np.array(env.table_offset).reshape((1, 3))

	static_scene = [desk_surface]

	obj_models = {}

	for name, obj_pts in fused_pts.items():
		if name in objects_of_interest:
			if reusable_obj_models is not None and name in reusable_obj_models:
				obj_models[name] = reusable_obj_models[name]
				continue

			obj_pose = pose_graph[name]
			canonical_pts = transform_pts(obj_pose, obj_pts)

			mins = canonical_pts.min(axis=0)
			maxs = canonical_pts.max(axis=0)
			side_lengths = (maxs - mins) * 1.1
			offset = np.array(mins + maxs) / 2.

			print(name, side_lengths, offset)

			obj_models[name] = ObjModel(pts=canonical_pts, aabb=side_lengths, offset=offset)
		else:
			obj_pts = _scale_object(obj_pts, 1.2)
			static_scene.append(obj_pts)

	if reusable_obj_models is not None:
		for name in objects_of_interest:
			if name not in obj_models and name in reusable_obj_models:
				obj_models[name] = reusable_obj_models[name]

	missing_objects = set(objects_of_interest) - set(obj_models)
	if missing_objects:
		raise ValueError(
			"No segmented points found for objects of interest: "
			+ ", ".join(sorted(missing_objects))
		)

	static_scene = np.concatenate(static_scene, axis=0)

	obj_models["static_scene"] = ObjModel(pts=static_scene, aabb=[0, 0, 0], offset=[0, 0, 0])

	init_q = obs["robot0_joint_pos"]

	return pose_graph, obj_models, init_q

def write_ply(points, colors, save_path):
	if colors.max() > 1:
		div_ = 255.
	else:
		div_ = 1.
	os.makedirs(osp.dirname(save_path), exist_ok=True)
	pcd = o3d.geometry.PointCloud()
	pcd.points = o3d.utility.Vector3dVector(points)
	pcd.colors = o3d.utility.Vector3dVector(colors / div_)
	o3d.io.write_point_cloud(save_path, pcd, write_ascii=False)
