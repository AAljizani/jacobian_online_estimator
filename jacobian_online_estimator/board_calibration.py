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
Finding where the gripper markers sit relative to each other, from images.

The gripper has ID 1 on the front and ID 11 on the right side. To use both as one rigid set
(MarkerSet in marker_pose.py) we need T_1_11, the pose of ID 11 in the frame of ID 1. It comes
from images where both markers are in view:

1. In each image, solve each marker on its own and take T_1_11 = T_C_1^-1 T_C_11. The
   starting value is the average of those (rotations averaged with an SVD, after dropping
   images more than 10 degrees from the most central one, because single markers can flip).
2. Then everything is fitted at once with least squares: T_1_11 and the pose of the set in
   every image, so that all the corners of both markers in all images line up with where they
   were seen. This is the same idea as a camera calibration, with the marker layout unknown
   instead of the lens.

No ROS in here. analysis/calibrate_gripper_board.py runs it on the captured images.
"""

import cv2
import numpy as np

from .marker_pose import invert, marker_corners_3d, MarkerSet, solve_square, to_matrix
from .pose_math import matrix_from_rotvec, rotvec_from_matrix

OUTLIER_DEG = 10.0


def average_rotation(Rs):
    """Rotation closest to the mean of the matrices (SVD projection)."""
    U, _, Vt = np.linalg.svd(np.mean(Rs, axis=0))
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def angle_deg(Ra, Rb):
    return float(np.degrees(np.linalg.norm(rotvec_from_matrix(Ra @ Rb.T))))


def initial_offset(views, ref_id, other_id, sizes, K, dist):
    """
    Average T_ref_other over the views that have both markers.

    Returns (T 4x4, per view list of T, list of kept view indexes).
    """
    Ts, idx = [], []
    for k, corners in enumerate(views):
        if ref_id in corners and other_id in corners:
            a = solve_square(marker_corners_3d(sizes[ref_id]), corners[ref_id], K, dist)
            b = solve_square(marker_corners_3d(sizes[other_id]), corners[other_id], K, dist)
            if a is not None and b is not None:
                Ts.append(invert(to_matrix(a['R'], a['t'])) @ to_matrix(b['R'], b['t']))
                idx.append(k)
    if not Ts:
        raise ValueError(f'no view has both marker {ref_id} and marker {other_id}')
    Rs = [T[:3, :3] for T in Ts]
    # most central rotation, then keep the ones close to it
    center = int(np.argmin([sum(angle_deg(Ra, Rb) for Rb in Rs) for Ra in Rs]))
    keep = [k for k, R in enumerate(Rs) if angle_deg(R, Rs[center]) <= OUTLIER_DEG]
    T = to_matrix(average_rotation([Rs[k] for k in keep]),
                  np.mean([Ts[k][:3, 3] for k in keep], axis=0))
    return T, Ts, [idx[k] for k in keep]


def calibrate_set(views, ref_id, sizes, K, dist):
    """
    Fit the pose of every other marker in the frame of ref_id.

    views: list of {id: 4x2 image corners}, one dict per image.
    sizes: {id: black square size in m} for every marker of the set.
    Returns a dict:
      offsets      {id: T_ref_id 4x4} for every marker (ref_id gets the identity)
      rms_px       RMS reprojection error over all corners of all views used
      per_view_px  RMS per view (None for views that weren't used)
      initial      {id: (T from step 1, number of views it came from, of how many)}
      single_spread {id: (std of the per view translations in mm, median angle of the per
                    view rotations to the result in deg)}
      views_used   number of views in the fit (views with two or more markers of the set)
    """
    from scipy.optimize import least_squares

    others = sorted(i for i in sizes if i != ref_id)
    init, spread = {}, {}
    offsets = {ref_id: np.eye(4)}
    for o in others:
        T, Ts, kept = initial_offset(views, ref_id, o, sizes, K, dist)
        offsets[o] = T
        init[o] = (T, len(kept), len(Ts))
    # only views with two or more markers of the set say anything about the offsets
    used = [k for k, v in enumerate(views) if sum(i in v for i in sizes) >= 2]

    def corner_list(k):
        return [(i, views[k][i]) for i in sorted(sizes) if i in views[k]]

    # starting pose of the set in each view, from the markers in view and the start offsets
    start = []
    ms = MarkerSet({i: (sizes[i], offsets[i]) for i in sizes})
    for k in used:
        p = ms.solve(dict(corner_list(k)), K, dist)
        start.append(np.r_[rotvec_from_matrix(p['R']), p['t']])

    def unpack(x):
        offs = {ref_id: np.eye(4)}
        for j, o in enumerate(others):
            offs[o] = to_matrix(matrix_from_rotvec(x[6 * j:6 * j + 3]), x[6 * j + 3:6 * j + 6])
        poses = x[6 * len(others):].reshape(-1, 6)
        return offs, poses

    def residuals(x):
        offs, poses = unpack(x)
        res = []
        for k, pose in zip(used, poses):
            for i, img in corner_list(k):
                T = offs[i]
                obj = (T[:3, :3] @ marker_corners_3d(sizes[i]).T).T + T[:3, 3]
                proj, _ = cv2.projectPoints(obj, pose[:3], pose[3:], K, dist)
                res.append((proj.reshape(-1, 2) - img).ravel())
        return np.concatenate(res)

    x0 = np.concatenate([np.r_[rotvec_from_matrix(offsets[o][:3, :3]), offsets[o][:3, 3]]
                         for o in others] + start)
    sol = least_squares(residuals, x0, method='lm', x_scale='jac')
    offs, poses = unpack(sol.x)

    r = residuals(sol.x).reshape(-1, 2)
    per_view, n = [None] * len(views), 0
    for k in used:
        m = 4 * len(corner_list(k))
        per_view[k] = float(np.sqrt((r[n:n + m] ** 2).sum(1).mean()))
        n += m
    for o in others:
        _, Ts, kept = initial_offset(views, ref_id, o, sizes, K, dist)
        spread[o] = (float(1000 * np.std([T[:3, 3] for T in Ts], axis=0).mean()),
                     float(np.median([angle_deg(T[:3, :3], offs[o][:3, :3]) for T in Ts])))
    return {'offsets': offs, 'rms_px': float(np.sqrt((r ** 2).sum(1).mean())),
            'per_view_px': per_view, 'initial': init, 'single_spread': spread,
            'views_used': len(used)}
