import numpy as np
import robosuite
from packaging import version

def get_controller_robot_pose(env, arm_name):
	"""
	Helper function to get controller robot pose from current state of environment.
	"""

	cur_ver = version.parse(robosuite.__version__)
	if cur_ver >= version.parse("1.5.0"):
		eef_site_id = env.robots[0].eef_site_id[arm_name]
	else:
		eef_site_name = env.robots[0].controller.eef_name
		eef_site_id = env.robots[0].eef_site_id

	curr_pos = np.array(env.sim.data.site_xpos[eef_site_id])
	curr_rot = np.array(env.sim.data.site_xmat[eef_site_id].reshape([3, 3]))

	return curr_pos, curr_rot
