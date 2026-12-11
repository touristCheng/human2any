import numpy as np

def _normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.clip(n, 1e-12, None)

def _slerp(q0, q1, u):
    """
    q0,q1: (...,4) unit quats in xyzw convention
    u: (...,) in [0,1]
    """
    q0 = _normalize_quat(q0)
    q1 = _normalize_quat(q1)

    dot = np.sum(q0 * q1, axis=-1, keepdims=True)

    # take shortest path
    flip = dot < 0.0
    q1 = np.where(flip, -q1, q1)
    dot = np.abs(dot)

    dot = np.clip(dot, -1.0, 1.0)
    omega = np.arccos(dot)              # (...,1)
    sin_omega = np.sin(omega)

    u = np.asarray(u, dtype=np.float64)[..., None]  # (...,1)

    # if very close, fall back to lerp
    small = sin_omega < 1e-8
    a = np.sin((1.0 - u) * omega) / np.clip(sin_omega, 1e-12, None)
    b = np.sin(u * omega) / np.clip(sin_omega, 1e-12, None)
    out = a * q0 + b * q1
    out = np.where(small, (1.0 - u) * q0 + u * q1, out)
    return _normalize_quat(out)

def resample_pose_traj(traj, target_len=16, quat_order="xyzw"):
    """
    traj: (T,7) [x,y,z,q...] or (T,4,4)
    returns: same format with length = target_len
    """
    traj = np.asarray(traj)
    T = traj.shape[0]
    if T == 0:
        raise ValueError("Empty trajectory")
    if T == 1:
        # repeat the same pose
        return np.repeat(traj, target_len, axis=0)

    t_old = np.linspace(0.0, T - 1.0, T)
    t_new = np.linspace(0.0, T - 1.0, target_len)

    # --- Case A: (T,7) pose = xyz + quat ---
    if traj.ndim == 2 and traj.shape[1] == 7:
        xyz = traj[:, :3].astype(np.float64)

        q = traj[:, 3:].astype(np.float64)
        if quat_order == "wxyz":
            q = q[:, [1, 2, 3, 0]]  # -> xyzw
        q = _normalize_quat(q)

        # translation: per-dim linear interp
        xyz_new = np.stack([np.interp(t_new, t_old, xyz[:, d]) for d in range(3)], axis=1)

        # orientation: piecewise slerp between surrounding keyframes
        idx0 = np.floor(t_new).astype(int)
        idx1 = np.clip(idx0 + 1, 0, T - 1)
        idx0 = np.clip(idx0, 0, T - 1)
        u = t_new - idx0

        q_new = _slerp(q[idx0], q[idx1], u)

        if quat_order == "wxyz":
            q_new = q_new[:, [3, 0, 1, 2]]  # back to wxyz

        out = np.concatenate([xyz_new, q_new], axis=1)
        return out.astype(traj.dtype, copy=False)

    # --- Case B: (T,4,4) homogeneous ---
    if traj.ndim == 3 and traj.shape[1:] == (4, 4):
        # extract xyz + quaternion (xyzw) from rotation matrix
        R = traj[:, :3, :3].astype(np.float64)
        t = traj[:, :3, 3].astype(np.float64)

        # rotmat -> quat (xyzw), pure numpy
        def rotmat_to_quat_xyzw(Rm):
            # vectorized, stable enough for typical robotics rotations
            m00, m01, m02 = Rm[:,0,0], Rm[:,0,1], Rm[:,0,2]
            m10, m11, m12 = Rm[:,1,0], Rm[:,1,1], Rm[:,1,2]
            m20, m21, m22 = Rm[:,2,0], Rm[:,2,1], Rm[:,2,2]
            tr = m00 + m11 + m22

            q = np.empty((Rm.shape[0], 4), dtype=np.float64)  # xyzw
            # branches
            cond = tr > 0
            S = np.sqrt(np.maximum(tr[cond] + 1.0, 0.0)) * 2
            q[cond, 3] = 0.25 * S
            q[cond, 0] = (m21[cond] - m12[cond]) / np.clip(S, 1e-12, None)
            q[cond, 1] = (m02[cond] - m20[cond]) / np.clip(S, 1e-12, None)
            q[cond, 2] = (m10[cond] - m01[cond]) / np.clip(S, 1e-12, None)

            cond2 = ~cond
            # find max diagonal
            idx = np.argmax(np.stack([m00, m11, m22], axis=1), axis=1)
            # i=0
            c0 = cond2 & (idx == 0)
            S = np.sqrt(np.maximum(1.0 + m00[c0] - m11[c0] - m22[c0], 0.0)) * 2
            q[c0, 3] = (m21[c0] - m12[c0]) / np.clip(S, 1e-12, None)
            q[c0, 0] = 0.25 * S
            q[c0, 1] = (m01[c0] + m10[c0]) / np.clip(S, 1e-12, None)
            q[c0, 2] = (m02[c0] + m20[c0]) / np.clip(S, 1e-12, None)
            # i=1
            c1 = cond2 & (idx == 1)
            S = np.sqrt(np.maximum(1.0 + m11[c1] - m00[c1] - m22[c1], 0.0)) * 2
            q[c1, 3] = (m02[c1] - m20[c1]) / np.clip(S, 1e-12, None)
            q[c1, 0] = (m01[c1] + m10[c1]) / np.clip(S, 1e-12, None)
            q[c1, 1] = 0.25 * S
            q[c1, 2] = (m12[c1] + m21[c1]) / np.clip(S, 1e-12, None)
            # i=2
            c2 = cond2 & (idx == 2)
            S = np.sqrt(np.maximum(1.0 + m22[c2] - m00[c2] - m11[c2], 0.0)) * 2
            q[c2, 3] = (m10[c2] - m01[c2]) / np.clip(S, 1e-12, None)
            q[c2, 0] = (m02[c2] + m20[c2]) / np.clip(S, 1e-12, None)
            q[c2, 1] = (m12[c2] + m21[c2]) / np.clip(S, 1e-12, None)
            q[c2, 2] = 0.25 * S

            return _normalize_quat(q)

        def quat_xyzw_to_rotmat(q):
            q = _normalize_quat(q)
            x, y, z, w = q[:,0], q[:,1], q[:,2], q[:,3]
            xx, yy, zz = x*x, y*y, z*z
            xy, xz, yz = x*y, x*z, y*z
            wx, wy, wz = w*x, w*y, w*z
            Rm = np.empty((q.shape[0], 3, 3), dtype=np.float64)
            Rm[:,0,0] = 1 - 2*(yy + zz)
            Rm[:,0,1] = 2*(xy - wz)
            Rm[:,0,2] = 2*(xz + wy)
            Rm[:,1,0] = 2*(xy + wz)
            Rm[:,1,1] = 1 - 2*(xx + zz)
            Rm[:,1,2] = 2*(yz - wx)
            Rm[:,2,0] = 2*(xz - wy)
            Rm[:,2,1] = 2*(yz + wx)
            Rm[:,2,2] = 1 - 2*(xx + yy)
            return Rm

        q = rotmat_to_quat_xyzw(R)

        # translation interp
        t_new_xyz = np.stack([np.interp(t_new, t_old, t[:, d]) for d in range(3)], axis=1)

        idx0 = np.floor(t_new).astype(int)
        idx1 = np.clip(idx0 + 1, 0, T - 1)
        idx0 = np.clip(idx0, 0, T - 1)
        u = t_new - idx0
        q_new = _slerp(q[idx0], q[idx1], u)

        R_new = quat_xyzw_to_rotmat(q_new)

        out = np.tile(np.eye(4, dtype=np.float64), (target_len, 1, 1))
        out[:, :3, :3] = R_new
        out[:, :3, 3] = t_new_xyz
        return out.astype(traj.dtype, copy=False)

    raise ValueError(f"Unsupported traj shape: {traj.shape}")


# examples:
# traj16 = resample_pose_traj_to_16(traj_xyz_xyzw)   # (T,7) -> (16,7)
# traj16 = resample_pose_traj_to_16(traj_T_4x4)      # (T,4,4) -> (16,4,4)
