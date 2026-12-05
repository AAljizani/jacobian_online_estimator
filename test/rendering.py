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
Draws ArUco markers into an empty image at known poses, for the tests.

The camera is a plain pinhole (fx = fy = 900, center 640, 400, no distortion), close to the
real one, so the poses can be checked against the truth.
"""
import cv2
from jacobian_online_estimator.marker_pose import marker_corners_3d
import numpy as np

K = np.array([[900.0, 0, 640.0], [0, 900.0, 400.0], [0, 0, 1]])
NO_DIST = np.zeros((1, 5))
W, H = 1280, 800


def rot(axis, deg):
    v = np.zeros(3)
    v['xyz'.index(axis)] = np.radians(deg)
    return cv2.Rodrigues(v)[0]


def marker_image(marker_id, px=200):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, 'generateImageMarker'):
        m = cv2.aruco.generateImageMarker(d, marker_id, px)
    else:
        m = cv2.aruco.drawMarker(d, marker_id, px)
    b = px // 4  # white border, a quarter of the marker on each side
    return cv2.copyMakeBorder(m, b, b, b, b, cv2.BORDER_CONSTANT, value=255), b / px


def render(markers, background=90):
    """markers: list of (id, size m, R, t). Returns a gray W x H image."""
    img = np.full((H, W), background, np.uint8)
    for marker_id, size, R, t in markers:
        m, border = marker_image(marker_id)
        n = m.shape[0]
        outer = marker_corners_3d(size * (1 + 2 * border))
        proj, _ = cv2.projectPoints(outer, cv2.Rodrigues(R)[0], t, K, NO_DIST)
        src = np.array([[-0.5, -0.5], [n - 0.5, -0.5], [n - 0.5, n - 0.5], [-0.5, n - 0.5]],
                       np.float32)
        Hm = cv2.getPerspectiveTransform(src, proj.reshape(4, 2).astype(np.float32))
        warped = cv2.warpPerspective(m, Hm, (W, H), flags=cv2.INTER_AREA, borderValue=0)
        mask = cv2.warpPerspective(np.full_like(m, 255), Hm, (W, H), borderValue=0)
        img[mask > 127] = warped[mask > 127]
    return img


# facing the camera: marker z points back at the camera, marker y up is image up
FACING = rot('x', 180)


# a gripper like ours: ID 1 (50 mm) on the front, ID 11 (25 mm) on the right side face,
# 30 mm to the right of ID 1's center and 20 mm behind its face, facing right
def gripper_offset():
    T = np.eye(4)
    T[:3, :3] = rot('y', 90)
    T[:3, 3] = [0.03, 0.0, -0.02]
    return T


GRIPPER_SET = {1: (0.05, np.eye(4)), 11: (0.025, gripper_offset())}


def render_set(R, t, marker_set=GRIPPER_SET, only=None):
    """
    Render a rigid marker set with its frame G at pose (R, t) in the camera frame.

    Markers facing away from the camera are left out, like they would be on the real arm.
    Returns (image, ids drawn).
    """
    T_C_G = np.eye(4)
    T_C_G[:3, :3], T_C_G[:3, 3] = R, t
    markers, drawn = [], []
    for i, (size, T_G_M) in marker_set.items():
        if only is not None and i not in only:
            continue
        T = T_C_G @ T_G_M
        if T[:3, 2] @ T[:3, 3] >= 0:  # marker normal points away from the camera
            continue
        markers.append((i, size, T[:3, :3], T[:3, 3]))
        drawn.append(i)
    return render(markers), drawn
