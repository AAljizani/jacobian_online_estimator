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
Reads the fixed camera, finds the ArUco markers, and publishes their poses.

Publishes, all in the camera frame (frame_id camera_optical, x right, y down, z forward in the
rotated image):
  gripper_pose           geometry_msgs/PoseStamped  pose of the gripper, in the frame of the
                         gripper marker (ID 1). With the gripper board on it is solved from
                         every glued gripper marker in view (ID 1 and the side markers ID 7
                         and ID 8) as one rigid piece, otherwise from ID 1 alone. With only
                         ID 1 in view both ways give the same pose
  gripper_pose_quality   std_msgs/Float64MultiArray, sent for every frame: [frame stamp s,
                         reprojection error px, ambiguity 0 to 1, then the ids of the markers
                         used]. When the gripper wasn't found it is [stamp, NaN, NaN]. The
                         stamp is the same as the gripper_pose stamp, so the two can be
                         matched. Ambiguity close to 1 means the rotation could have flipped.
                         The ids show when the pose switched from one marker to another, so
                         the estimator can skip that step
  gripper_marker_corners std_msgs/Float64MultiArray, every frame with a gripper marker:
                         [frame stamp s, then for each gripper marker in view its id and its
                         4 image corners x0 y0 x1 y1 x2 y2 x3 y3 in px (rotated image)]. Raw
                         detections, so the board layout can be fitted again from any trial
  marker_<id>/pose       geometry_msgs/PoseStamped  every marker in marker_ids
  camera_events          std_msgs/String            "started", "relocked" and "stalled"
                         events, so a trial can be flagged when the camera was reset
  camera_preview         sensor_msgs/CompressedImage, only when preview_hz is over 0: the
                         rotated gray image, scaled by preview_scale, as a JPEG, for the demo
                         screen (scripts/demo_screen.py). Off in config/params.yaml, so batches
                         don't send it

The stamp is when the camera driver captured the frame (its V4L2 buffer timestamp), not when
it was read, which is about 13 ms later. A frame with no gripper marker publishes nothing on
gripper_pose, only the quality message with NaN, so the estimator knows that frame had no
marker instead of waiting for it.

The camera is opened with the same exposure lock as every other script (camera_settings.py),
and opened and locked again if a frame read fails. The camera resets its hidden gain when it
reconnects, which is why the lock has to run again.
"""

import os
import threading
import time

from ament_index_python.packages import get_package_share_directory
import cv2
from geometry_msgs.msg import PoseStamped
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float64MultiArray, String

from .camera_settings import frame_age, lock_exposure, open_camera
from .marker_pose import load_intrinsics, MarkerPoseEstimator, MarkerSet, prepare
from .pose_math import quat_from_matrix

NAN = float('nan')


class ArucoPoseNode(Node):
    def __init__(self, **kwargs):
        super().__init__('aruco_pose_node', **kwargs)
        self.declare_parameter('device', 0)
        self.declare_parameter('intrinsics_file', '')
        self.declare_parameter('rotate_180', True)
        # printed black square sizes, measured by Abdullah (2026-12-03)
        self.declare_parameter('marker_ids', [1, 11, 12, 2, 3, 4])
        self.declare_parameter('marker_sizes_m', [0.050, 0.025, 0.025, 0.040, 0.040, 0.040])
        self.declare_parameter('gripper_marker_id', 1)
        # pose of each gripper marker in the frame of ID 1, from
        # analysis/calibrate_gripper_board.py. Off means ID 1 alone. An empty file name means
        # the installed config/gripper_board.yaml
        self.declare_parameter('use_gripper_board', False)
        self.declare_parameter('gripper_board_file', '')
        # with two or more gripper markers in view, drop one whose corners are off by more
        # than this (RMS px) and solve again (MarkerSet). 0 never drops one
        self.declare_parameter('board_max_marker_px', 0.0)
        # camera image for the demo screen. 0 sends nothing
        self.declare_parameter('preview_hz', 0.0)
        self.declare_parameter('preview_scale', 0.5)
        p = self.get_parameter

        path = p('intrinsics_file').value or os.path.join(
            get_package_share_directory('jacobian_online_estimator'), 'config',
            'camera_intrinsics.yaml')
        K, dist, self.size = load_intrinsics(path)
        ids, sizes = list(p('marker_ids').value), list(p('marker_sizes_m').value)
        if len(ids) != len(sizes):
            raise ValueError('marker_ids and marker_sizes_m must be the same length')
        self.gripper_id = int(p('gripper_marker_id').value)
        if self.gripper_id not in ids:
            raise ValueError(f'gripper_marker_id {self.gripper_id} is not in marker_ids')
        self.estimator = MarkerPoseEstimator(K, dist, dict(zip(ids, sizes)))
        board = ''
        if p('use_gripper_board').value:
            board = p('gripper_board_file').value or os.path.join(
                get_package_share_directory('jacobian_online_estimator'), 'config',
                'gripper_board.yaml')
        if board:
            self.gripper_set = MarkerSet.from_yaml(
                board, float(p('board_max_marker_px').value) or None)
            for i, (size, _) in self.gripper_set.markers.items():
                if i not in self.estimator.sizes or abs(self.estimator.sizes[i] - size) > 1e-6:
                    raise ValueError(f'marker {i} in {board} is {size} m, marker_sizes_m says '
                                     f'{self.estimator.sizes.get(i)}')
            if self.gripper_id not in self.gripper_set.markers or \
                    not np.allclose(self.gripper_set.markers[self.gripper_id][1], np.eye(4)):
                raise ValueError(f'{board} must use marker {self.gripper_id} as its frame')
        else:
            self.gripper_set = MarkerSet.single(self.gripper_id,
                                                self.estimator.sizes[self.gripper_id])
        self.device = int(p('device').value)
        self.rotate = bool(p('rotate_180').value)

        self.gripper_pub = self.create_publisher(PoseStamped, 'gripper_pose', 10)
        self.quality_pub = self.create_publisher(Float64MultiArray, 'gripper_pose_quality', 10)
        self.corners_pub = self.create_publisher(Float64MultiArray, 'gripper_marker_corners',
                                                 10)
        self.marker_pubs = {i: self.create_publisher(PoseStamped, f'marker_{i}/pose', 10)
                            for i in ids}
        self.event_pub = self.create_publisher(String, 'camera_events', 10)
        self.preview_period = 1.0 / p('preview_hz').value if p('preview_hz').value > 0 else 0.0
        self.preview_scale = float(p('preview_scale').value)
        if not 0.0 < self.preview_scale <= 1.0:
            raise ValueError('preview_scale has to be over 0 and at most 1')
        self.preview_pub = (self.create_publisher(CompressedImage, 'camera_preview', 1)
                            if self.preview_period else None)
        self.preview_last = 0.0
        self.get_logger().info(f'intrinsics {path}, markers {dict(zip(ids, sizes))}, '
                               f'gripper markers {sorted(self.gripper_set.markers)}'
                               + (f' from {board}' if board else ''))

        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def event(self, text):
        if text == 'started':
            self.get_logger().info('camera started')
        else:
            self.get_logger().warn(f'camera {text}')
        self.event_pub.publish(String(data=text))

    def start_camera(self):
        """Open the camera and lock the exposure, retrying until it works or the node stops."""
        attempt = 0
        while self.running:
            attempt += 1
            cap = open_camera(self.device)
            if cap.isOpened() and lock_exposure(cap, f'/dev/video{self.device}'):
                return cap
            cap.release()
            self.get_logger().warn(f'camera open or exposure lock failed (attempt {attempt})')
            threading.Event().wait(0.5)
        return None

    def loop(self):
        cap = self.start_camera()
        if cap is None:
            return
        self.event('started')
        while self.running and rclpy.ok():
            ok, frame = cap.read()
            now, now_mono = self.get_clock().now(), time.monotonic()
            age = frame_age(cap, now_mono) if ok else None
            if age is None and ok:
                self.get_logger().warn('no usable driver frame timestamp, using the read time',
                                       throttle_duration_sec=10.0)
            stamp = (now - Duration(nanoseconds=int(1e9 * (age or 0.0)))).to_msg()
            if not ok:
                self.event('stalled')
                cap.release()
                cap = self.start_camera()
                if cap is None:
                    return
                self.event('relocked')
                continue
            gray = prepare(frame, self.rotate)
            if gray.shape[::-1] != self.size:
                self.get_logger().error(f'frame is {gray.shape[::-1]}, intrinsics are for '
                                        f'{self.size}. Stopping', once=True)
                break
            poses, gripper = self.estimator.detect_with_set(gray, self.gripper_set)
            try:
                self.publish(poses, gripper, stamp)
                if self.preview_pub and now_mono - self.preview_last >= self.preview_period:
                    self.preview_last = now_mono
                    self.send_preview(gray, stamp)
            except Exception:
                if rclpy.ok():
                    raise
                break  # Ctrl-C shut ROS down while this frame was being handled
        cap.release()

    def publish(self, poses, gripper, stamp):
        for i, pose in poses.items():
            self.marker_pubs[i].publish(self.pose_msg(pose, stamp))
        stamp_s = stamp.sec + 1e-9 * stamp.nanosec
        seen = [i for i in sorted(self.gripper_set.markers) if i in poses]
        if seen:
            data = [stamp_s]
            for i in seen:
                data += [float(i)] + [float(v) for v in np.asarray(poses[i]['corners']).ravel()]
            self.corners_pub.publish(Float64MultiArray(data=data))
        if gripper is not None:
            self.gripper_pub.publish(self.pose_msg(gripper, stamp))
            self.quality_pub.publish(Float64MultiArray(
                data=[stamp_s, gripper['reproj_px'], gripper['ambiguity']]
                + [float(i) for i in gripper['ids']]))
        else:
            self.quality_pub.publish(Float64MultiArray(data=[stamp_s, NAN, NAN]))

    def send_preview(self, gray, stamp):
        small = cv2.resize(gray, None, fx=self.preview_scale, fy=self.preview_scale,
                           interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            msg = CompressedImage(format='jpeg', data=jpg.tobytes())
            msg.header.stamp = stamp
            msg.header.frame_id = 'camera_optical'
            self.preview_pub.publish(msg)

    @staticmethod
    def pose_msg(pose, stamp):
        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = 'camera_optical'
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (
            float(v) for v in pose['t'])
        q = quat_from_matrix(pose['R'])
        (msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z,
         msg.pose.orientation.w) = (float(v) for v in q)
        return msg

    def destroy_node(self):
        self.running = False
        self.thread.join(timeout=12)  # a stalled read can take up to 10 s to give up
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ArucoPoseNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        # ExternalShutdownException: stopped by a signal from outside (launch, kill -INT)
        pass
    except Exception:
        # the same signal can shut ROS down between two spins, and then spin fails on the
        # dead context. Only an error while ROS is still up is a real one
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
