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
Finding the ArUco markers in a camera image and getting their poses.

No ROS in here, so it can be tested on its own. aruco_pose_node.py wraps it.

The images are rotated 180 degrees before anything else, because the camera is mounted upside
down. The intrinsics were calibrated on rotated images too, so both have to match.

Each marker is solved on its own with SOLVEPNP_IPPE_SQUARE, which is made for a single square
marker. A single marker has two poses that fit its corners almost equally well (the rotation
can flip), so both solutions are kept and the ratio of their reprojection errors is returned.
A ratio close to 1 means the pose could have flipped.
"""

import cv2
import numpy as np
import yaml

ARUCO_DICT = cv2.aruco.DICT_4X4_50


def load_intrinsics(path):
    """
    Read the yaml written by analysis/calibrate_intrinsics.py.

    Returns (K 3x3, distortion 1x5, (width, height)).
    """
    with open(path) as f:
        d = yaml.safe_load(f)
    K = np.array(d['camera_matrix'], float).reshape(3, 3)
    dist = np.array(d['distortion'], float).reshape(1, -1)
    return K, dist, (int(d['image_width']), int(d['image_height']))


def marker_corners_3d(size):
    """
    Corners of a square marker in its own frame, in the order ArUco gives them.

    Top left, top right, bottom right, bottom left. x right, y up, z out of the marker
    toward the camera. This is the order SOLVEPNP_IPPE_SQUARE needs.
    """
    h = size / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)


class MarkerPoseEstimator:
    def __init__(self, K, dist, sizes):
        """
        sizes: dict of marker id to the printed black square size in meters.

        Markers whose id isn't in sizes are ignored.
        """
        self.K, self.dist, self.sizes = K, dist, dict(sizes)
        self.aruco = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
        if hasattr(cv2.aruco, 'ArucoDetector'):  # OpenCV 4.7 and newer
            params = cv2.aruco.DetectorParameters()
        else:  # OpenCV 4.6, the apt version on Ubuntu 24.04
            params = cv2.aruco.DetectorParameters_create()
        # OpenCV 4.6 drops markers whose white border is close to the black square
        params.minMarkerDistanceRate = 0.02
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.params = params
        if hasattr(cv2.aruco, 'ArucoDetector'):
            det = cv2.aruco.ArucoDetector(self.aruco, params)
            self._detect = det.detectMarkers
        else:
            self._detect = lambda g: cv2.aruco.detectMarkers(g, self.aruco, parameters=params)

    def detect(self, gray):
        """
        Return a dict of marker id to pose for every known marker in the image.

        Each pose is a dict:
          R             3x3 rotation, marker frame to camera frame
          t             3 position of the marker center in the camera frame, meters
          reproj_px     RMS reprojection error of the 4 corners for the chosen pose
          ambiguity     reprojection error of the best pose over the second one (0 to 1).
                        Close to 1 means the rotation could have flipped
          corners       4x2 image corners
        """
        corners, ids, _ = self._detect(gray)
        out = {}
        if ids is None:
            return out
        for i, img in pick_one_per_id(corners, ids.flatten()).items():
            if i not in self.sizes:
                continue
            pose = solve_square(marker_corners_3d(self.sizes[i]), img, self.K, self.dist)
            if pose is not None:
                pose['corners'] = img
                out[i] = pose
        return out

    def detect_with_set(self, gray, marker_set):
        """
        detect(), plus the pose of marker_set solved from all of its markers in view.

        Returns (poses per marker, set pose or None).
        """
        poses = self.detect(gray)
        corners = {i: p['corners'] for i, p in poses.items()}
        return poses, marker_set.solve(corners, self.K, self.dist)


def solve_square(obj, img, K, dist):
    """
    Pose of one square marker from its 4 corners. Returns a dict or None.

    Same as solve_rigid with a single marker whose frame is the object frame.
    """
    return solve_rigid([(obj, np.eye(4), img)], K, dist)


def solve_rigid(markers, K, dist):
    """
    Pose of a rigid set of square markers (or a single one) from their image corners.

    markers: list of (corners in the marker frame 4x3, T_G_M 4x4 pose of the marker in the
    object frame G, image corners 4x2), one entry per marker in view.
    Returns a dict like MarkerPoseEstimator.detect gives (R, t of G in the camera frame,
    reproj_px over all corners, ambiguity), or None.

    Candidates: for every marker in view, both IPPE_SQUARE solutions and the iterative solver,
    each turned into a pose of G. In OpenCV 4.6, IPPE_SQUARE gives a mirrored pose with a huge
    error when the marker faces the camera exactly head on (63 px on a test image where the
    iterative solver gets 0 px), and the gripper marker faces the camera in the rest pose.
    Every candidate is scored on all the corners in view, the best one is refined with
    Levenberg-Marquardt on all of them. ambiguity is the best error over the error of the best
    candidate whose rotation is more than 2 degrees different, both before refining (refining
    would pull a flipped candidate onto the winner and hide the flip). Close to 1 means the
    rotation could easily have flipped. With two markers on different faces in view, a flipped
    candidate from one marker doesn't fit the other one, so ambiguity drops close to 0.
    """
    obj_all = np.vstack([(T[:3, :3] @ obj.T).T + T[:3, 3] for obj, T, _ in markers])
    img_all = np.vstack([img for _, _, img in markers]).astype(np.float64)

    def rms(r, t):
        proj, _ = cv2.projectPoints(obj_all, r, t, K, dist)
        return float(np.sqrt(((proj.reshape(-1, 2) - img_all) ** 2).sum(1).mean()))

    cands = []
    for obj, T, img in markers:
        found = []
        n, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, K, dist,
                                                 flags=cv2.SOLVEPNP_IPPE_SQUARE)
        found += list(zip(rvecs, tvecs)) if n else []
        ok, r, t = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            found.append((r, t))
        T_inv = invert(T)
        for r, t in found:
            # camera to marker, then marker to object frame: T_C_G = T_C_M T_M_G
            T_C_G = to_matrix(cv2.Rodrigues(r)[0], t.flatten()) @ T_inv
            cands.append((cv2.Rodrigues(T_C_G[:3, :3])[0], T_C_G[:3, 3].reshape(3, 1).copy()))
    scored = sorted(((rms(r, t), r, t) for r, t in cands if t[2, 0] > 0), key=lambda s: s[0])
    if not scored:
        return None
    err0, r, t = scored[0]
    R0 = cv2.Rodrigues(r)[0]
    ambiguity = 0.0
    for e2, r2, _ in scored[1:]:
        if np.degrees(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(r2)[0] @ R0.T)[0])) > 2.0:
            ambiguity = err0 / e2 if e2 > 0 else 1.0
            break
    r, t = cv2.solvePnPRefineLM(obj_all, img_all, K, dist, r.copy(), t.copy())
    return {'R': cv2.Rodrigues(r)[0], 't': t.flatten(), 'reproj_px': rms(r, t),
            'ambiguity': float(ambiguity)}


def to_matrix(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def invert(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


class MarkerSet:
    """
    Markers fixed to one rigid part, like the two gripper markers.

    markers: dict of id to (size m, T_G_M 4x4), the pose of each marker in the set's frame G.
    The frame G is the frame of the first marker (ID 1 on the gripper), so a set with one
    marker gives the same pose as that marker alone.

    max_marker_px: with two or more markers in view, a marker whose own corners are off by
    more than this (RMS px) under the joint solution is dropped and the set is solved again
    without it. A marker seen almost edge on has badly placed corners, and on the arm one such
    marker pulled the joint solution 14 to 21 mm off (board check 2026-12-06). None never
    drops a marker.
    """

    def __init__(self, markers, max_marker_px=None):
        if not markers:
            raise ValueError('a marker set needs at least one marker')
        self.markers = {int(i): (float(s), np.asarray(T, float)) for i, (s, T) in
                        markers.items()}
        self.max_marker_px = max_marker_px

    @classmethod
    def single(cls, marker_id, size):
        return cls({marker_id: (size, np.eye(4))})

    @classmethod
    def from_yaml(cls, path, max_marker_px=None):
        """
        Read a set written by analysis/calibrate_gripper_board.py.

        markers: {id: {size_m: .., rotvec: [3], t: [3]}}, rotvec and t give T_G_M.
        """
        with open(path) as f:
            d = yaml.safe_load(f)
        markers = {}
        for i, m in d['markers'].items():
            R = cv2.Rodrigues(np.array(m['rotvec'], float))[0]
            markers[int(i)] = (m['size_m'], to_matrix(R, np.array(m['t'], float)))
        return cls(markers, max_marker_px)

    def solve(self, corners, K, dist):
        """
        Pose of the set from {id: 4x2 image corners}. Uses every marker of the set in view.

        Returns a pose dict with 'ids' (the markers used, sorted), 'marker_px' (RMS error of
        each used marker's own corners) and 'dropped' (markers in view left out, see
        max_marker_px), or None if none is in view.
        """
        used = sorted(i for i in self.markers if i in corners)
        dropped = []
        while used:
            pose = solve_rigid([(marker_corners_3d(self.markers[i][0]), self.markers[i][1],
                                 corners[i]) for i in used], K, dist)
            if pose is None:
                return None
            per = self.marker_errors(pose, used, corners, K, dist)
            worst = max(used, key=lambda i: per[i])
            if (self.max_marker_px is None or len(used) < 2
                    or per[worst] <= self.max_marker_px):
                pose.update({'ids': used, 'marker_px': per, 'dropped': sorted(dropped)})
                return pose
            used = [i for i in used if i != worst]
            dropped.append(worst)
        return None

    def marker_errors(self, pose, ids, corners, K, dist):
        """RMS reprojection error (px) of each marker's corners under a pose of the set."""
        T_C_G = to_matrix(pose['R'], pose['t'])
        out = {}
        for i in ids:
            size, T_G_M = self.markers[i]
            T = T_C_G @ T_G_M
            proj, _ = cv2.projectPoints(marker_corners_3d(size), cv2.Rodrigues(T[:3, :3])[0],
                                        T[:3, 3], K, dist)
            out[i] = float(np.sqrt(((proj.reshape(-1, 2) - corners[i]) ** 2).sum(1).mean()))
        return out


def pick_one_per_id(corners, ids):
    """
    Return a dict of marker id to its 4x2 corners, one detection per id.

    With minMarkerDistanceRate at 0.02 OpenCV sometimes finds the same marker twice: the black
    square, and a smaller square inside it that still decodes (seen on a test image, 89 px and
    77 px for a marker that should be 90 px, and on the rig as ID 4 detected more often than
    frames). If all detections of an id are nested inside each other, the biggest one is the
    real black square, so that one is kept. If they are in different places, there are really
    two markers with that id and we can't tell which is ours, so the id is dropped.
    """
    found = {}
    for c, i in zip(corners, ids):
        found.setdefault(int(i), []).append(c.reshape(4, 2).astype(np.float64))
    out = {}
    for i, quads in found.items():
        if len(quads) == 1:
            out[i] = quads[0]
            continue
        sides = [np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1).mean() for q in quads]
        big = quads[int(np.argmax(sides))]
        center, half = big.mean(0), max(sides) / 2
        if all(np.linalg.norm(q.mean(0) - center) < 0.25 * half for q in quads):
            out[i] = big
    return out


def prepare(frame_bgr, rotate_180=True):
    """Camera frame to the gray image the detector and the intrinsics expect."""
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.rotate(g, cv2.ROTATE_180) if rotate_180 else g
