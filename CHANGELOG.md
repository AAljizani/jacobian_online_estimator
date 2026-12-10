# Changelog

This file is a list of what we got done and when. For why we did things a certain way, check DECISIONS.md.

## Dec 8 and 9
- Added the roll probe. The controller has a probe service that moves wrist_roll alone 10 degrees out and back (probe_joint and probe_step_rad in params.yaml), reads the marker at rest at each stop and sends the 2 moves to the estimator on probe_moves. The estimator holds its gate while the probe runs and takes each probe move as one update. The sequence runner has the condition probe_roll, which asks for a probe after legs 1 to 5. Added analysis/probe_batch.py for the pr1 batch.
- Ran pr1 on the real arm. A roll probe between legs brought the roll column of J much closer to the model for both estimators, in 8 of 8 pairs, without changing the servoing. Each probe takes about 9.4 seconds.
- analysis/results_table.py now has the dt1, dt2 and pr1 batches.
- The pose node can send a small camera preview (camera_preview, only when preview_hz is above 0, and params.yaml keeps it off). bringup.launch.py takes extra_params_file for a file whose values win, and config/params_demo.yaml turns the preview on for the demo.
- Rewrote scripts/demo.py for the presentation demo. It uses targets captured with prepare_batch.py, starts the estimator from a wrong J0 on purpose, runs the same targets once per estimator and prints the times side by side. Targets can be run from the one before (--chain) or from the start pose (--home-between), and the same 20 degree excursion guard as the batches stops it. Added scripts/demo_screen.py, a screen that only listens: the camera image with the target ring and the gripper trail, the time to each target, how far each J column is from the starting J, and a comparison of both estimators at the end. Enter on the screen moves the demo on.

## Dec 7
- Added a third estimator kind called model (estimators/model.py). It gives J from the calibrated model at the joints of every frame and never learns, so it can run in a batch next to Broyden and Kalman. setup.py now installs the model file and the URDF so the running node can find them. Added analysis/model_batch.py for the mj1 batch.
- Added the robustness tools: make_robustness_order.py and run_robustness.py run target change and disturbance trials, and analysis/robustness_batch.py measures recovery. Added goto_deg.py to move the arm through joint poses given in degrees, used to get to the near singular start pose for sg1.
- Added analysis/staleness.py, which compares each column of the estimated J with the model J at the first and last update of every trial.
- Planned the mj1, rb1 and sg1 batches (DECISIONS.md).
- The sequence and robustness runners rest the arm with torque off between trials, and if a servo is over 40 C they wait with torque off until 36 C. Holding the start pose with torque on puts the arm's weight on the elbow, and it heated from 41 to 49 C while waiting during wj1.
- Added analysis/singularity_map.py, which finds near singular poses from the calibrated model with the marker facing the camera. It replaced a first search that got the facing direction wrong, so the sg1 start pose changed.
- Fixed analysis/model_batch.py counting only 1 update per trial (it looked for the wrong reason code).
- The controller client waits until the controller is subscribed before it sends a goto. A new script's first goto could be lost and time out.
- The runners take --rest-path, joint poses to go through before resting with torque off and back after, for a start pose the arm can't rest at (sg1).
- Added config/params_explore5.yaml, params.yaml with 5 degree test moves, for the near singular batch where 10 degree moves turn the marker out of view.
- demo.py forgets the last controller step before it servos to each target. Before, the first error line for the second target was the last step of the first one.
- The estimator, pose and controller nodes stop without a traceback when they get a signal from outside (launch stopping, kill -INT). Before, rclpy's shutdown exceptions were printed and the node exited with an error.
- Updated the README: everything runs on the real arm now, one line per batch, how to run a batch and the demo.
- Added analysis/gate_replay.py. It rebuilds every camera frame of a recorded trial and replays Broyden and Kalman with other update gates. With small gates Broyden's J runs away (one update can change J by 3 times its size) while Kalman barely changes.
- Added analysis/trial_checks.py (gate counts by reason, servo temperature against the prediction error, and how far each joint stays off its command when a leg reaches), analysis/null_space_plot.py (the wrist roll column drifting while the task error stays low) and analysis/results_table.py (the headline numbers of every batch in one table).
- The controller's dither can change between trials, and the sequence runner takes dither conditions like dither_roll1p5 (dither_condition.py). Added analysis/dither_batch.py for the dt1 batch.
- Set the package maintainer in package.xml and setup.py. They still had the template name and email.

## Dec 6
- Added jacobian_online_estimator/calibrated_model.py and analysis/export_model.py. The calibrated model (camera to base, gripper to each marker, joint zero offsets) is saved as data/derived/model/20261206_cube1_pooled_model.yaml and as a URDF with the offsets put into the joint origins and fixed links for the camera and markers. The model J is 7 to 10 percent from the J measured at the main1 start and targets.
- Added analysis/sim_validation.py and analysis/mujoco_jacobians.py. The package J matches KDL and finite differences at 200 random poses, and MuJoCo once the URDF's rounded right angles are made exact. Both estimators run on the calibrated model in sim with the KDL J as the truth. The September sim (outside the repo) reproduces its two saved runs exactly.
- Planned the wrong J0 batch (wj1) and added its tools: jacobian_online_estimator/wrong_j0.py makes the J0 for each condition (good, rot_z60, pos_x2, flip_pan), make_sequence_order.py takes --conditions with one fixed --sequence, and run_sequence_batch.py sends each trial its condition's J0 and stops a trial if a joint gets more than 20 degrees from the start pose. analysis/wrong_j0_batch.py compares J with the model J from the hand-eye fit at every update, and analysis/wrong_j0_sim.py is the desk study behind the plan. Checked on a fake arm built from the calibrated model.
- Added analysis/redact_home.py. 15 raw files from Dec 5 that still have the home folder in them (the logger only caught it at the start of a string until b5d6c77) stay out of git and their clean copies are in data/derived/redacted/.
- The gripper pose now comes from ID 1, 7 and 8 solved together as one board (use_gripper_board in params.yaml), so it covers shoulder_pan from -85 to +85 degrees with no gaps. The board layout is fitted to the marker corners in the image (analysis/calibrate_gripper_board.py --corners, from the layout1 capture), which matches the image at 0.17 px where the layout from the hand-eye fit was off by up to 1.24 px. A marker that doesn't fit the others by more than 3 px, like one seen almost edge on, is dropped and the rest solved again. That took the jumps at marker changes from 13 to 20 mm down to under 0.6 mm. The pose node publishes the raw gripper marker corners and trials log them. Added board_check.py and analysis/board_check.py to sweep the pan and compare the pose with the arm model.
- Calibrated the side markers ID 7 and ID 8 relative to ID 1 (plan_cube_poses.py, cube_capture.py, analysis/cube_solve.py, and a multi marker fit in handeye.py). The he1 and cube1 captures are fitted together: ID 7 and ID 8 come out at 1.53 and 1.30 mm on held out poses, and the joint offsets are lift +0.38, elbow -7.01 and wrist_flex -1.16 degrees. ID 11 turned out to be on the wrist link, before wrist roll, so it is left out.
- Found the shoulder reach limit (reach_limit.py): shoulder_lift holds the arm all the way out at the start pose height, so the camera losing the marker past about 366 mm is what limits targets. The joint interface can publish servo loads (off unless asked for at launch).
- The joint interface slides each new goal in over 0.1 s in small steps at 50 Hz instead of jumping, because the servos are set to full speed and full acceleration and the 1 degree jumps shook the arm. Added shake_test.py and analysis/shake_compare.py to measure it.
- Added gripper markers ID 7 and ID 8 (30 mm) at 90 degrees on the right and left of ID 1, so the gripper stays in view when shoulder_pan turns far. Turning the pan by hand about 90 degrees each way, at least one gripper marker was seen in every frame. The gripper pose still uses ID 1 alone until the new markers are calibrated.
- Added analysis/fixed_j0_replay.py. On the main1 trials, J0 held fixed predicts the motion as well as Kalman and better than Broyden, so the region was small enough that J0 was already good everywhere in it.
- Added hand-eye calibration: kinematics.py (URDF forward kinematics and Jacobian), handeye.py (camera to base, gripper to marker and three joint zero offsets fitted together), plan_handeye_poses.py, handeye_capture.py and analysis/handeye_solve.py, plus the SO-101 URDF from the SO-ARM100 repo. First capture he1: 34 of 35 poses usable, error on the held out poses 1.22 mm and 0.42 degrees (2.17 mm and 1.11 degrees without the offsets). The elbow zero came out 7 degrees off.
- Added analysis/urdf_axes_check.py, which compares the joint axes measured by the camera to the URDF axes.

## Dec 5
- Added analysis/thermal_check.py. In main1 the start temperatures were even between the two estimators, and nothing clear changed with elbow temperature over 34 to 40 C.
- Added analysis/roll_column.py. In main1 wrist roll still moves 0.5 to 0.7 degrees in legs where the target's roll offset stays the same, because the controller uses it to correct the error. Its column of J is 4 to 6 times smaller than the others, so those small updates are a big share of it.
- The camera gap flag in analysis/sequence_batch.py uses the camera timestamps from the first leg on. Before, it flagged the first frames that reach the logger late right after it starts.
- Ran the first main batch (main1): 24 trials, 12 Broyden and 12 Kalman in a seeded interleaved order, 6 targets in a row each. Every leg reached its target. Kalman had the lower prediction error in all 12 pairs (median 0.92 against 1.27), and both held the targets equally well. The batch paused once after trial 16 to let the elbow servo cool.
- prepare_batch.py takes --suffix, so a repeat of the prep or the end captures gets its own name instead of colliding with the first one.
- The trial logger now writes the home folder as ~ anywhere in the metadata, also inside the saved command line, and in its saved message. Trial data from before this fix isn't in the repo yet.
- Added the tools for the main batch: make_sequence_order.py (target sequences and the trial order), prepare_batch.py (J0, target poses and a probe Jacobian at every target), run_sequence_batch.py (6 targets in a row per trial) and analysis/sequence_batch.py (the analysis plan as code). Checked the 6 targets on the arm, the marker was seen in every frame at all of them.
- Measured the Kalman noise settings from the pilot trials (analysis/tune_kalman_noise.py) and put them in config/params.yaml. The noise on the measured motion is 6 to 64 times bigger than the old values from the marker at rest. P0 is now 1e-4 (DECISIONS.md).
- Decided the main batch design and analysis plan (DECISIONS.md): 6 targets in a row per trial, prediction error as the main measure, a probe Jacobian at every target, 1.5 degree gate and no dither.
- Recorded 60 s at rest with torque on at the start pose (scripts/record_rest.py, which sends no commands). Marker noise is under 0.04 mm and 0.13 degrees, and no encoder reading changed. analysis/marker_noise.py can read a trial folder now.
- Measured the backlash floor on every joint with the camera (scripts/backlash_test.py, analysis/backlash_floor.py, data/raw/backlash/). The gripper marker moves as soon as the encoder does, so there is no play between the servo shaft and the link that the camera can see. After a reversal the goal has to go 0.4 to 1.4 degrees past the shaft before it moves, and about 3 degrees for the elbow in one direction.
- The batch runner quotes the notes it passes to the trial logger, so notes with brackets or colons don't stop the logger from starting.
- The made up arm in the tests can have play between the servo shaft and the link.
- Added analysis/batch_error_plot.py, which plots the task error of every trial in a batch.
- Added scripts for running a batch of trials: make_trial_order.py (shuffled, interleaved order from a recorded seed), make_j0.py (test moves once, J0 saved to a file), check_targets.py (checks the marker stays in view at each target) and run_batch.py (runs the whole order in one bringup with cooldown, a shared J0 and a 30 s limit). Also scripts/demo.py, which runs the demo one step at a time.
- The estimator kind can be switched while the estimator node runs, so a batch doesn't need a relaunch (that would cut torque and drop the arm).
- Fixed three problems in the trial logger: it said it was recording before it really was, a node that was slow to answer had its parameters left out, and the first changed file in the metadata lost its first letter.
- Decided the pilot batch protocol (DECISIONS.md).
- First closed loop runs on the real arm, one with Broyden and one with Kalman (data/raw/trials/20261205_*).
- Fixed the launch file ignoring estimator:=kalman. The node's own section in params.yaml won over the launch argument, so live_01 and live_02 really ran Broyden even though their folders say kalman.
- A goto now ends when the joints stop moving, not only when they reach the goal. The elbow holds 2 to 3 degrees short against gravity. Off by up to 5 degrees counts as done, more than that stops.
- The controller holds the arm after it gets paused, instead of stopping with "no joint states". This happened once in live_03 (a 0.37 s pause). Each pause is logged as a controller_stall event.
- Servo goals step at most 1 degree per joint per tick for the first live runs (was 2).
- scripts/goto_pose.py takes --offset-deg to go a little away from a saved pose, used to make targets.
- The marker pose node exits cleanly on Ctrl-C.
- Added analysis/replay_trial.py (runs both estimators again on a saved trial with other settings) and analysis/joint_flicker.py (checks the encoders at rest).
- Tests now run in their own ROS domain, so they can't send commands to the real arm when the bringup is running.
- Saved a new brightness reference for the rig check after the fixed markers moved.
- package.xml lists v4l-utils, which the camera code needs.
- The trial logger writes the home folder as ~ in the metadata, so trial folders don't show the user name when they get pushed.

## Dec 4
- Added the marker pose node (aruco_pose_node). It publishes the gripper pose at 100 per second, stamped with the time the frame was taken. It fixes two OpenCV 4.6 problems: finding the same marker twice, and a mirrored pose when the marker faces the camera head on.
- Added code to solve the two gripper markers together as one set, and to calibrate the offset between them. Not calibrated on the rig yet.
- Recorded the gripper pose at rest for 30 s as a first look at the noise: under 0.06 mm and 0.06 degrees on every axis (data/raw/2026-12-04_marker_noise/).
- Added scripts/camera_soak.py to test the camera for a long time. 10 minutes of lock cycles and 10 minutes of streaming had no failures. Moved the camera to a USB port on the back of the PC.
- Saved the brightness reference for the rig check (config/rig_reference.json). The rig check now flags black frames.
- Added the Broyden and Kalman estimators, the update gate and the code that pairs each camera frame with the joint angles at that moment (jacobian_online_estimator/estimators/). The Kalman one logs NIS so we can tell if Q and R fit.
- Added the estimator node. It runs either estimator, chosen by a parameter, and publishes J and one log row per frame.
- Added the visual servo controller node with test moves for the starting Jacobian, damping near singular poses, a marker loss watchdog and three ways to turn dq into a servo goal (integrate is the one we use).
- Added the trial logger. It saves everything from one trial in its own folder with the settings, git commit and checksums, and makes the files read-only.
- The launch file now loads config/params.yaml for every node. Before, none of them did.
- Added a made up arm with our measured deadband, encoder steps, backlash and camera noise for the tests, and analysis/fake_arm_study.py, which prints how the code does on it.
- Worked out the deadband per joint from the Nov 2 data (analysis/deadband_per_joint.py): 3 to 5 counts depending on the joint.
- Added scripts/goto_pose.py to send the arm to a pose saved with the PS5 controller.
- Rewrote the README with the real status and the steps for a trial. All lint tests pass now (222 tests).
- Added scripts/capture_charuco.py. It takes a ChArUco board picture by itself whenever all 48 corners are found and the board is held still, so nobody has to be at the keyboard.
- Calibrated the camera from 65 ChArUco images (analysis/calibrate_intrinsics.py). The reprojection error is 0.44 px. analysis/check_intrinsics.py tests a calibration on images it wasn't made from.
- The exposure lock now writes the camera controls one at a time. Writing them all in one command was making the camera stop sending frames.

## Dec 3
- Replaced all the markers with new prints: ID 1 and ID 11 on the gripper, ID 12 on the shoulder, ID 4 standing on the table, and ID 2 and ID 3 on the wall.
- Added scripts/exposure_sweep.py. It tries a list of exposure and gain settings and saves marker brightness, corner jitter and every detected corner for each one.
- Rechecked the camera exposure after the lamp was moved and aimed at the arm. It stays at manual, 8 ms, gain 0. Aiming the lamp at the arm cut the gripper marker jitter from about 0.11 px to 0.04 px. The sweeps are in data/raw/.
- Found that the camera comes back from a reconnect with a hidden gain set high, so the image was twice as bright at the same exposure. Locking the exposure now runs auto exposure for about a second first, then switches to manual (jacobian_online_estimator/camera_settings.py). All the camera scripts use it.
- The rig check now prints the brightness of the fixed markers and how many times the camera dropped off USB since the PC started.

## Dec 2
- Moved the camera about 50 percent closer to the arm and added two markers on the wall. The gripper marker went from about 55 px to 124 px wide in the image.
- Found that the reference marker was on the part that turns with shoulder_pan, so it couldn't be used as a fixed reference.
- Added the servo driver node (joint_interface_node). It publishes joint angles at 50 Hz and servo temperatures at 1 Hz, takes joint commands, and turns torque on and off through a service. It talks to the servos with our own pyserial driver (see DECISIONS.md).
- Added unit tests for the driver and the angle conversion. The angle test checks against the joint angles LeRobot saved in data/poses/.
- Tested the node on the arm: torque on with no jump, slow 2 degree wrist moves, and Ctrl+C cutting torque.
- Added scripts for a live camera view with leveling lines, nudging one joint slowly, and printing the ChArUco calibration board.
- Locked the camera exposure (manual, 8 ms, gain 0) after a sweep of exposure and gain settings. The camera forgets it when unplugged, so the scripts set it every time they open the camera.
- Added scripts/check_rig.py to run at the start of every session. It checks the camera exposure, frame rate and markers, and the servos, homing offsets and temperatures, without moving anything.

## Nov 2
- Added joint reader and safety stop (scripts/read_joints.py)
- Measured servo deadband on all 5 joints (scripts/measure_deadband.py, data/deadband/)

## Oct 26
- Installed LeRobot 0.6.2 in a conda env with Python 3.12. It needs 3.12 or newer, which is the same Python that ROS 2 Jazzy uses.
- Set the servo IDs 1 to 6 one servo at a time, starting with the gripper and going down to shoulder_pan. Then chained them all together from the base up.
- Calibrated the follower arm and saved it as config/observo_follower.json. Each arm joint got about 190 to 215 degrees of range.
- Calibrating again moved the joint zeros by about 5 to 10 degrees each time, so we're keeping this one calibration for the trials.
- wrist_flex and gripper have homing offsets around 1800, which probably means those horns went on off from the servo center. wrist_roll came out at 2047, which is the most the servo can store, so we still need to check its zero.

## Sep 28
- Got both estimators running in a MuJoCo sim. Even with no noise added, the parts of the Jacobian for joints that weren't moving stayed out of date. Kalman had lower overall error, but Broyden was better at predicting along the direction the arm was actually moving.
- Changed the update check so it adds up joint movement since the last update, because checking one step at a time almost never passed 1.5 degrees.
- Got the SO-101 model running in Gazebo. We had to use full file:// paths for the meshes, set damping to 0.6 and friction to 0.052 to match the STS3215, use P = 17.8 and D = 0, and add a fixed world_to_base joint. The arm just holding still in the working pose is normal, it only moves when commanded.
- Got ArUco detection working. OpenCV 4.6 needed minMarkerDistanceRate set to 0.02 or it dropped the marker. About 1 in 10 frames the marker rotation flips because of pose ambiguity at 0.8 m.
- Ran the full loop in the sim. With the perfect Jacobian the arm got within 8.7 mm and 6.5 degrees at 0.8 m, but both estimators got stuck far from the goal because the rotation part was hard to see. Moving the camera to 0.5 m and using 10 degree exploration moves brought the starting Jacobian error down from 128% to 62%.
- The sim code is in ~/observo_sim, not in this repo yet.

## Sep 24
- Switched to tracking the full marker pose, so the Jacobian is 6x5 now instead of 3x5.
- Wrote up the math notes. One thing we found is that Broyden is the same as the Kalman update if you set P = I and R = 0.

## Sep 22
- Decided the camera goes straight ahead of the arm and level, and the marker goes directly on the arm.
- Finished the SRS and the Sprint 0 presentation.

## Sep 12
- Set up dual boot with Ubuntu 24.04 on the desktop. Press F11 at the MSI screen to pick Ubuntu.
- Installed ROS 2 Jazzy, Gazebo Harmonic, and ros2_control. Built the SO-101 packages from source (brukg/SO-100-arm and brukg/so_arm_100_hardware) and got gz.launch.py running.
- Bought the camera (Arducam B0332, OV9281) and the parts to mount it.

## Sep 8
- Ordered the SO-101 follower arm from PartaBot with 12V servos.
- Wrote the decisions for the arm, 12V servos, update gating, dither, trial order, marker placement, zero position check, and camera setup.

## Sep 1
- Set up the repo with the ROS 2 package structure and placeholder files for the joint interface, ArUco pose, Jacobian estimator (Broyden and Kalman), and the controller.
- Started DECISIONS.md and this changelog.
- Decided both Broyden and Kalman have to run on the real arm for the minimum version.
- Decided to dual boot Ubuntu 24.04 on the desktop for ROS 2 work and use the MacBook only for things that don't need ROS 2.
- Named the project Project ObserVo. The package name stays jacobian_online_estimator.
