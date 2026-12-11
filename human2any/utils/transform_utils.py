
import numpy as np

def interpolate_transition(a1, a2, n_steps):
    """Linear interpolate between two transitions."""

    alphas = np.linspace(0, 1, n_steps,)
    actions = [a1 + alpha * (a2 - a1) for alpha in alphas]

    return np.array(actions)

# --- SO(3) helpers ---
def _hat(w):
    wx, wy, wz = w
    return np.array([[0, -wz, wy],
                     [wz, 0, -wx],
                     [-wy, wx, 0]], dtype=float)

def _proj_so3(R):
    U, _, Vt = np.linalg.svd(R)
    S = np.eye(3); S[-1, -1] = np.linalg.det(U @ Vt)
    return U @ S @ Vt

def exp_so3(w):
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3) + _hat(w)
    a = w / theta
    K = _hat(a)
    A = np.sin(theta)/theta
    B = (1 - np.cos(theta))/(theta**2)
    return np.eye(3) + A*(theta*K) + B*((theta*K)@(theta*K))

def log_so3(R):
    R = 0.5*(R + R.T)
    cos_th = np.clip((np.trace(R) - 1.0)/2.0, -1.0, 1.0)
    th = np.arccos(cos_th)
    if th < 1e-12:
        return np.array([(R[2,1]-R[1,2])/2,
                         (R[0,2]-R[2,0])/2,
                         (R[1,0]-R[0,1])/2])
    w_hat = (R - R.T)/2.0
    axis = np.array([w_hat[2,1], w_hat[0,2], w_hat[1,0]])/ (np.sin(th) + 1e-12)
    return axis * th

def slerp_R(R0, R1, alpha):
    R0 = _proj_so3(R0); R1 = _proj_so3(R1)
    w = log_so3(R0.T @ R1)
    return _proj_so3(R0 @ exp_so3(alpha * w))

def interpolate_rotation(R1, R2, n_steps):
    alphas = np.linspace(0, 1, n_steps, )
    out = []
    for j, a in enumerate(alphas):
        out.append(slerp_R(R1, R2, a))
    return np.array(out)

def interpolate_object_trajectory(pose_traj, n_steps):
    dense_traj = []
    for i in range(1, len(pose_traj)):
        interp_pos = interpolate_transition(pose_traj[i-1, :3, 3], pose_traj[i, :3, 3], n_steps)
        interp_rot = interpolate_rotation(pose_traj[i-1, :3, :3], pose_traj[i, :3, :3], n_steps)
        # interp_poses = np.array([np.eye(4) for _ in range(n_steps)])

        interp_poses = np.eye(4)[None].repeat(n_steps, axis=0)


        interp_poses[:, :3, 3] = interp_pos
        interp_poses[:, :3, :3] = interp_rot
        if i >= 2:
            interp_poses = interp_poses[1:]

        dense_traj += interp_poses.tolist()

    return np.array(dense_traj)