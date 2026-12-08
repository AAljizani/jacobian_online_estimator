# jacobian_online_estimator (Project ObserVo)

This is a ROS 2 package that estimates a robot arm's Jacobian while the arm is running, without relying on an exact model of the arm. A fixed camera watches the end of the arm (eye-to-hand), and the package uses what it sees to keep updating the estimate. We are building it as our senior capstone project.

We call the project ObserVo (observe + servo) for short, like in the demo video and the writeup. The ROS 2 package keeps the longer name, jacobian_online_estimator.

## Core idea

The Jacobian tells you how the end of the arm moves when each joint moves a little. Normally you calculate it from the arm's link lengths and joint offsets, but on a cheap arm those don't always match the real thing because of things like servo deadband, backlash in the gears, and parts heating up. So instead of trusting the model, this package moves the joints, watches how the marker on the end of the arm moves through the camera, and keeps updating its guess of the Jacobian.

We are comparing two ways to do the updating:
- Broyden rank-1 update: a simple update that only changes the estimate in the direction the joints just moved.
- Kalman filter: also updates the estimate, but keeps track of how uncertain it is about each part of the Jacobian.

Both run live on the real arm, and the batches below compare them on the same targets. In simulation, we use KDL to calculate the real Jacobian from the arm's URDF, and compare both estimators against it.

We also saved a calibrated model of the arm from the hand-eye calibration, and the package can servo with the model's Jacobian as a third option (the estimator kind called model). It never learns, so it shows what the online estimators add when the model is right and when it is wrong.

## Setup

We use an SO-101 follower arm, which has 5 joints plus a gripper and uses 12V STS3215 servos. The camera is an Arducam OV9281 global shutter USB camera. It sits level and straight ahead of the arm. The gripper has ArUco markers on it (ID 1 on the front, ID 7 and ID 8 on the right and left edges of ID 1's plate). ID 11 is on the side of the wrist link, before wrist roll, so it isn't used for the gripper pose. ID 1, 7 and 8 are solved together as one rigid board, so the gripper stays measured when shoulder_pan turns about 85 degrees either way, and there are fixed markers around the rig (IDs 2, 3 and 4) that the rig check uses to notice if something moved. We track the gripper's full pose (position and rotation), so the Jacobian we estimate is 6x5: 6 rows for the pose and 5 columns for the arm joints. The gripper joint is not part of it.

Software: Ubuntu 24.04, ROS 2 Jazzy, Python 3.12, OpenCV, numpy, scipy and colcon.

## Status

Everything below runs on the real arm:
- joint_interface_node reads all 6 joints at 50 Hz and takes joint goals, with torque only turned on by a service call. New goals slide in over 0.1 s so the arm doesn't shake
- the camera is calibrated (intrinsics from 65 ChArUco images) and the exposure is locked the same way every time
- aruco_pose_node publishes the gripper pose at about 100 per second, from the board of ID 1, 7 and 8
- the Broyden, Kalman and model estimators, the visual servo controller and the trial logger
- the hand-eye calibration and the calibrated model (config/calibrated_model.yaml and a URDF with the fitted offsets)
- the batch tools: seeded interleaved trial orders, a prep step that measures the starting Jacobian and checks every target, and runners that rest the arm with torque off between trials

Batches run so far, all on Dec 5 and Dec 7, 2026:
- main1: 24 trials, Broyden and Kalman through 6 targets in a row. Kalman predicted the arm's motion better in all 12 pairs (median prediction error 0.92 against 1.27 mm), and both reached every target.
- wj1: 24 trials starting from a wrong Jacobian on purpose. Broyden recovered faster (2.04 against 3.62 mm over the first 10 updates). With Kalman's starting uncertainty sized to the error, the two were about the same.
- mj1: 12 trials with model, Broyden and Kalman on the unchanged arm. The model Jacobian predicted best (0.72 mm against 1.16 and 0.85).
- rb1: 12 trials of knocks and target changes. All three got back to the target in about 1.1 s after a 17 to 18 mm knock.
- In every batch the wrist roll column of the estimate drifts away from the model the most, because the camera barely sees wrist roll. This is the staleness in the null space that the project studies.
- A batch near the elbow singularity couldn't be run: with the arm straight and the marker facing the camera, the marker is only about 200 mm from the camera and stays in view over a few degrees of shoulder lift.

Raw data is in data/raw, every result is made by a script in analysis/, and the figures are in figures/. See CHANGELOG.md for what we've done and DECISIONS.md for why.

## Package layout

```
jacobian_online_estimator/
├── joint_interface_node.py          # talks to the servos, publishes joint angles, takes joint goals
├── aruco_pose_node.py               # finds the markers in the camera image and publishes the gripper pose
├── jacobian_estimator_node.py       # runs Broyden or Kalman and publishes the Jacobian estimate
├── visual_servo_controller_node.py  # turns the pose error into joint goals with the estimated Jacobian
├── trial_logger_node.py             # records one trial to a folder of csv files plus metadata
├── estimators/
│   ├── broyden.py                   # the Broyden rank-1 update
│   ├── kalman.py                    # the Kalman filter on the 30 entries of J
│   ├── gate.py                      # decides when an update is allowed and why not
│   ├── model.py                     # J from the calibrated model, never learns
│   ├── sync.py                      # matches each camera frame with the joint angles at that time
│   └── initial.py                   # starting Jacobian from test moves
├── control.py                       # the control law (damped pseudo-inverse, step limit, dither)
├── exploration.py                   # the test moves for the starting Jacobian
├── marker_pose.py                   # marker detection and pose
├── pose_math.py                     # rotation vectors, quaternions, pose differences
├── camera_settings.py               # opening the camera and locking the exposure
├── feetech_bus.py                   # our small driver for the servo bus
├── joint_calibration.py             # turns servo counts into radians with the locked calibration
├── kinematics.py                    # forward kinematics and J from the URDF
├── handeye.py                       # hand-eye fit (camera to base, gripper to markers, joint offsets)
├── calibrated_model.py              # the saved calibrated model and its J
├── board_calibration.py             # layout of the gripper marker board
├── trial_order.py                   # seeded interleaved trial orders
├── wrong_j0.py                      # the wrong starting Jacobians for the wj1 batch
└── controller_client.py             # what the scripts use to talk to the controller
config/params.yaml                   # every setting for every node
config/calibrated_model.yaml         # the calibrated model the model estimator uses
launch/bringup.launch.py             # starts the four main nodes
scripts/                             # rig check, teleop, calibration capture and other tools
analysis/                            # scripts that turn raw data into results
test/                                # unit tests, node tests and the made up arms
```

## Topics

- joint_states (sensor_msgs/JointState): measured joints in radians, from joint_interface_node
- joint_commands (sensor_msgs/JointState): joint goals, from the controller
- gripper_pose (geometry_msgs/PoseStamped): gripper pose in the camera frame, stamped with the frame capture time
- gripper_pose_quality (std_msgs/Float64MultiArray): for every frame, the stamp, reprojection error, pose ambiguity and the marker ids used
- gripper_marker_corners (std_msgs/Float64MultiArray): the image corners of every gripper marker in view, so the board layout can be fitted again from any trial
- marker_<id>/pose (geometry_msgs/PoseStamped): the pose of each marker on its own
- jacobian (std_msgs/Float64MultiArray): the 6x5 estimate as 30 values row by row, latched
- initial_jacobian (std_msgs/Float64MultiArray): a starting J for the estimator, sent by the controller after the test moves
- estimator_step and controller_step (std_msgs/Float64MultiArray): one row per frame or per control tick for the logger. The column names are STEP_FIELDS in each node
- controller_state and controller_events (std_msgs/String): state changes and events
- servo_temperatures (std_msgs/Float64MultiArray) and camera_events (std_msgs/String)

Services: enable_torque (std_srvs/SetBool) on joint_interface_node, and explore, start, stop and set_target_here (std_srvs/Trigger) on the controller. The controller also listens on target_pose and goto_joints.

## Build and test

We build from the repo folder itself:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
colcon test
colcon test-result --verbose
```

The tests include flake8, pep257 and copyright checks. Some tests start real nodes and take about a minute.

## Running a trial

Every setting is in config/params.yaml. The ones marked provisional still have to be settled before the comparison trials. Moving the arm always takes two separate steps: torque has to be turned on, and then the controller has to be asked to do something. Someone has to be at the arm with a hand near the stop.

1. Start everything (pick the estimator here): `ros2 launch jacobian_online_estimator bringup.launch.py estimator:=kalman`
2. Start the logger for this trial, from the repo folder (it writes to data/raw/trials under the folder it starts in): `ros2 run jacobian_online_estimator trial_logger --ros-args -p trial_id:=<name> -p condition:=<condition> -p seed:=<seed>`
3. Turn torque on: `ros2 service call /enable_torque std_srvs/srv/SetBool "{data: true}"`
4. Go to a start pose saved with the PS5 teleop: `/usr/bin/python3 scripts/goto_pose.py data/poses/<file>.csv --row <n>` (use `--list` first to see them)
5. Test moves for the starting Jacobian: `ros2 service call /explore std_srvs/srv/Trigger`
6. Pick a target: go to another saved pose, `ros2 service call /set_target_here std_srvs/srv/Trigger`, then go back to the start pose
7. Servo to the target: `ros2 service call /start std_srvs/srv/Trigger`
8. Stop the logger with Ctrl+C. The trial folder ends up in data/raw/trials and its files are made read-only

## Running a batch

A batch is a seeded order of trials, made and run with the scripts in scripts/. The bringup has to be running and someone has to be at the arm.

1. Make the order: `/usr/bin/python3 scripts/make_sequence_order.py --batch <name> --repeats <n> --targets "A:8 -6 5 7 8" ...` (targets are joint offsets in degrees from the start pose). It writes the order and a targets file to data/trial_orders and prints the seed.
2. Prep: `/usr/bin/python3 scripts/prepare_batch.py data/trial_orders/<order>_targets.yaml --operator <name>`. It measures the starting Jacobian with test moves and saves the target poses.
3. Run: `/usr/bin/python3 scripts/run_sequence_batch.py data/trial_orders/<order>.csv --prep data/raw/sequences/<date>_<name>_prep.yaml --operator <name>`. It rests the arm with torque off between trials. Knock and target change trials use scripts/make_robustness_order.py and scripts/run_robustness.py the same way.
4. Analyse with the matching script in analysis/ (sequence_batch.py, wrong_j0_batch.py, model_batch.py, robustness_batch.py, staleness.py).

## Demo

`/usr/bin/python3 scripts/demo.py` runs the demo one step at a time with Enter between steps: torque on, start pose, test moves, then for each target it saves the marker pose there, goes back to the start pose and servos to it with the camera. Ctrl-C stops the controller and the arm holds where it is.

## Safety stop

- `ros2 service call /stop std_srvs/srv/Trigger` stops the controller and the arm holds where it is
- `ros2 service call /enable_torque std_srvs/srv/SetBool "{data: false}"` cuts torque. The arm goes limp, so keep a hand under it
- The controller stops by itself if it doesn't see a good gripper pose for 0.3 s, and the joint interface cuts torque if a servo reaches 60 C
- Without ROS running, `python scripts/read_joints.py --hold` holds the arm in place, and Enter or Ctrl+C cuts torque on every joint

## License

MIT, see LICENSE.
