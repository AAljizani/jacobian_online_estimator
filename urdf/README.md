# SO-101 URDF

so101_new_calib.urdf is the SO-101 model from TheRobotStudio's SO-ARM100 repository (github.com/TheRobotStudio/SO-ARM100, Simulation/SO101/so101_new_calib.urdf, commit 5f6d2b876a53a4872e405b991dd925556c9e38a4). It is copied without changes. It is under the Apache License 2.0, see LICENSE-SO-ARM100.

The "new calib" version uses the same joint zeros as a LeRobot calibration, so the joint angles we read from the servos go into it as they are (radians).

We only use the joints for forward kinematics (jacobian_online_estimator/kinematics.py). The mesh files it points to under assets/ are not copied.
