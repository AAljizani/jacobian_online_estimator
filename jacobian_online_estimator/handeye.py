# Copyright 2026 Abdullah Aljizani
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.


"""
Hand-eye and kinematic calibration for the fixed camera (eye-to-hand). No ROS in here.

Model: the measured pose of the gripper marker in the camera frame is
    C_T_M = X  B_T_G(q + offsets)  Y
X is the camera from base_link transform, B_T_G the URDF forward kinematics to gripper_link
(kinematics.py), and Y the pose of the marker in gripper_link. offsets are joint zero
offsets. The camera can't tell a shoulder_pan offset from a turn of X about the pan axis, or
a wrist_roll offset from a turn of Y about the roll axis, so only shoulder_lift, elbow_flex
and wrist_flex offsets are fitted (OFFSET_JOINTS). The other two end up inside X and Y.

First guess: cv2.calibrateRobotWorldHandEye with zero offsets. Then a least squares fit of
X, Y (and the offsets) over every pose. Residual per pose: the position difference (m) and
L times the rotation vector of R_measured R_predicted^T (rad), the same L as the estimators.
"""

from jacobian_online_estimator.pose_math import matrix_from_rotvec, rotvec_from_matrix
import numpy as np

OFFSET_JOINTS = [1, 2, 3]  # shoulder_lift, elbow_flex, wrist_flex


def transform(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(p)
    return T


def mean_pose(ps, Rs):
    """Mean position and mean rotation (the rotation closest to the average matrix)."""
    U, _, Vt = np.linalg.svd(np.mean(np.asarray(Rs, float), axis=0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    return np.mean(np.asarray(ps, float), axis=0), R


def opencv_initial(arm, qs, Ts):
    """X and Y from cv2.calibrateRobotWorldHandEye (Shah), with zero joint offsets."""
    import cv2
    B = [arm.fk(q) for q in qs]
    out = cv2.calibrateRobotWorldHandEye(
        [T[:3, :3] for T in Ts], [T[:3, 3] for T in Ts],
        [b[:3, :3] for b in B], [b[:3, 3] for b in B],
        method=cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH)
    Y_inv = transform(out[0], out[1])  # OpenCV's base2world is the marker to gripper_link
    X = transform(out[2], out[3])      # OpenCV's gripper2cam is camera from base_link
    return X, np.linalg.inv(Y_inv)


def unpack(params, X0, Y0, fit_offsets):
    """Turn the parameter vector into X, Y and the 5 joint offsets (rad)."""
    X = transform(matrix_from_rotvec(params[0:3]) @ X0[:3, :3], X0[:3, 3] + params[3:6])
    Y = transform(matrix_from_rotvec(params[6:9]) @ Y0[:3, :3], Y0[:3, 3] + params[9:12])
    off = np.zeros(5)
    if fit_offsets:
        off[OFFSET_JOINTS] = params[12:15]
    return X, Y, off


def pose_residuals(arm, X, Y, off, qs, Ts, L):
    """Rows of [position difference (m), L times rotation difference (rad)] per pose."""
    out = []
    for q, T in zip(qs, Ts):
        P = X @ arm.fk(q, off) @ Y
        out.append(np.concatenate([T[:3, 3] - P[:3, 3],
                                   L * rotvec_from_matrix(T[:3, :3] @ P[:3, :3].T)]))
    return np.array(out)


def numeric_jacobian(f, x, h=1e-6):
    f0 = f(x)
    J = np.zeros((len(f0), len(x)))
    for i in range(len(x)):
        d = np.zeros(len(x))
        d[i] = h
        J[:, i] = (f(x + d) - f(x - d)) / (2 * h)
    return J


def fit(arm, qs, Ts, L, X0, Y0, fit_offsets=True):
    """
    Least squares fit of X, Y and (if fit_offsets) the 3 joint offsets.

    Returns X, Y, the 5 offsets (rad), the residual rows per pose, the parameter std from
    the residual spread, and the parameter correlation matrix.
    """
    from scipy.optimize import least_squares
    n = 15 if fit_offsets else 12

    def f(x):
        X, Y, off = unpack(x, X0, Y0, fit_offsets)
        return pose_residuals(arm, X, Y, off, qs, Ts, L).ravel()

    sol = least_squares(f, np.zeros(n), method='lm', xtol=1e-12, ftol=1e-12)
    X, Y, off = unpack(sol.x, X0, Y0, fit_offsets)
    r = f(sol.x)
    J = numeric_jacobian(f, sol.x)
    dof = max(len(r) - n, 1)
    cov = np.linalg.pinv(J.T @ J) * (r @ r) / dof
    std = np.sqrt(np.clip(np.diag(cov), 0, None))
    corr = cov / np.outer(std, std) if np.all(std > 0) else np.full_like(cov, np.nan)
    return {'X': X, 'Y': Y, 'offsets': off, 'residuals': r.reshape(-1, 6), 'std': std,
            'corr': corr, 'cond': np.linalg.cond(J), 'n_params': n}


def errors(res, L):
    """Position error (mm) and rotation error (deg) per pose from residual rows."""
    res = np.asarray(res)
    return (1000 * np.linalg.norm(res[:, :3], axis=1),
            np.degrees(np.linalg.norm(res[:, 3:], axis=1) / L))


def select_poses(arm, candidates, X, Y, L, n, seed_set=()):
    """
    Pick n candidate joint vectors that make the fit best conditioned (greedy D-optimal).

    For each pose the rows of the identification Jacobian (residuals against the 15
    parameters) are worked out at the current guess of X and Y with zero offsets. Poses are
    added one at a time, each time the one that raises log det(J^T J) the most. Returns the
    chosen indices into candidates.
    """
    def rows(q):
        def f(x):
            Xp, Yp, off = unpack(x, X, Y, True)
            P = Xp @ arm.fk(q, off) @ Yp
            turn = P[:3, :3] @ Y[:3, :3].T @ X[:3, :3].T
            return np.concatenate([P[:3, 3], L * rotvec_from_matrix(turn)])
        return numeric_jacobian(f, np.zeros(15))
    blocks = [rows(q) for q in candidates]
    M = 1e-12 * np.eye(15)
    chosen = list(seed_set)
    for i in chosen:
        M = M + blocks[i].T @ blocks[i]
    while len(chosen) < n:
        best, best_val = None, -np.inf
        for i, b in enumerate(blocks):
            if i in chosen:
                continue
            val = np.linalg.slogdet(M + b.T @ b)[1]
            if val > best_val:
                best, best_val = i, val
        chosen.append(best)
        M = M + blocks[best].T @ blocks[best]
    return chosen


# Several markers on the gripper (ID 1 and the side markers). Each marker k has its own Y_k,
# and X and the joint offsets are shared:  C_T_Mk = X  B_T_G(q + offsets)  Y_k.
# An observation is (q, marker id, measured C_T_Mk).

def unpack_multi(params, X0, Y0s, ids, fit_offsets):
    """X, {id: Y} and the 5 joint offsets (rad) from the parameter vector."""
    X = transform(matrix_from_rotvec(params[0:3]) @ X0[:3, :3], X0[:3, 3] + params[3:6])
    off = np.zeros(5)
    k = 6
    if fit_offsets:
        off[OFFSET_JOINTS] = params[6:9]
        k = 9
    Ys = {}
    for i in ids:
        Y0 = Y0s[i]
        Ys[i] = transform(matrix_from_rotvec(params[k:k + 3]) @ Y0[:3, :3],
                          Y0[:3, 3] + params[k + 3:k + 6])
        k += 6
    return X, Ys, off


def multi_residuals(arm, X, Ys, off, obs, L):
    """Rows of [position difference (m), L times rotation difference (rad)] per observation."""
    out = []
    for q, i, T in obs:
        P = X @ arm.fk(q, off) @ Ys[i]
        out.append(np.concatenate([T[:3, 3] - P[:3, 3],
                                   L * rotvec_from_matrix(T[:3, :3] @ P[:3, :3].T)]))
    return np.array(out)


def marker_initial(arm, X, off, obs):
    """First guess of Y for one marker: the mean of (X B_T_G)^-1 C_T_M over its observations."""
    Ts = [np.linalg.inv(X @ arm.fk(q, off)) @ T for q, _, T in obs]
    p, R = mean_pose([T[:3, 3] for T in Ts], [T[:3, :3] for T in Ts])
    return transform(R, p)


def fit_multi(arm, obs, L, X0, Y0s, fit_offsets=True):
    """
    Least squares fit of X, one Y per marker and (if fit_offsets) the 3 joint offsets.

    obs is a list of (q, marker id, C_T_M). Y0s has a first guess for every marker id in obs.
    Returns X, Ys, the 5 offsets (rad), the residual rows per observation (same order as
    obs), the parameter std from the residual spread, the correlation matrix, the condition
    number and the parameter order (names).
    """
    from scipy.optimize import least_squares
    ids = sorted({i for _, i, _ in obs})
    n = 6 + (3 if fit_offsets else 0) + 6 * len(ids)

    def f(x):
        X, Ys, off = unpack_multi(x, X0, Y0s, ids, fit_offsets)
        return multi_residuals(arm, X, Ys, off, obs, L).ravel()

    sol = least_squares(f, np.zeros(n), method='lm', xtol=1e-12, ftol=1e-12)
    X, Ys, off = unpack_multi(sol.x, X0, Y0s, ids, fit_offsets)
    r = f(sol.x)
    J = numeric_jacobian(f, sol.x)
    dof = max(len(r) - n, 1)
    cov = np.linalg.pinv(J.T @ J) * (r @ r) / dof
    std = np.sqrt(np.clip(np.diag(cov), 0, None))
    corr = cov / np.outer(std, std) if np.all(std > 0) else np.full_like(cov, np.nan)
    names = [f'X_{a}' for a in ('rx', 'ry', 'rz', 'x', 'y', 'z')]
    if fit_offsets:
        names += ['off_shoulder_lift', 'off_elbow_flex', 'off_wrist_flex']
    for i in ids:
        names += [f'Y{i}_{a}' for a in ('rx', 'ry', 'rz', 'x', 'y', 'z')]
    return {'X': X, 'Ys': Ys, 'offsets': off, 'residuals': r.reshape(-1, 6), 'std': std,
            'corr': corr, 'cond': np.linalg.cond(J), 'n_params': n, 'names': names,
            'ids': ids}


def select_poses_multi(arm, candidates, visible, X, Y0s, L, n, seed_set=()):
    """
    Greedy D-optimal pick of n candidates for the multi-marker fit.

    visible[c] lists the marker keys expected to be seen at candidate c (keys of Y0s). Each
    seen marker adds its rows of the identification Jacobian against all parameters (X, the
    3 offsets and one Y per key). Returns the chosen indices.
    """
    keys = sorted(Y0s)
    n_par = 9 + 6 * len(keys)

    def rows(q, key):
        j = keys.index(key)

        def f(x):
            Xp, Ys, off = unpack_multi(x, X, Y0s, keys, True)
            P = Xp @ arm.fk(q, off) @ Ys[key]
            turn = P[:3, :3] @ Y0s[key][:3, :3].T @ X[:3, :3].T
            return np.concatenate([P[:3, 3], L * rotvec_from_matrix(turn)])
        # only the shared parameters and this marker's own 6 matter
        used = list(range(9)) + list(range(9 + 6 * j, 15 + 6 * j))
        full = np.zeros((6, n_par))
        x0 = np.zeros(n_par)

        def g(sub):
            x = x0.copy()
            x[used] = sub
            return f(x)
        full[:, used] = numeric_jacobian(g, np.zeros(len(used)))
        return full
    blocks = []
    for q, vis in zip(candidates, visible):
        b = [rows(q, key) for key in vis]
        blocks.append(np.vstack(b) if b else np.zeros((0, n_par)))
    M = 1e-12 * np.eye(n_par)
    chosen = list(seed_set)
    for i in chosen:
        M = M + blocks[i].T @ blocks[i]
    while len(chosen) < n:
        best, best_val = None, -np.inf
        for i, b in enumerate(blocks):
            if i in chosen or not len(b):
                continue
            val = np.linalg.slogdet(M + b.T @ b)[1]
            if val > best_val:
                best, best_val = i, val
        if best is None:
            break
        chosen.append(best)
        M = M + blocks[best].T @ blocks[best]
    return chosen
