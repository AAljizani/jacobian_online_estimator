# ObserVo live demo (Mac branch)

This branch only has the minimum the live demo needs: the ROS 2 package, the demo scripts, the locked arm calibration, the camera files and the demo targets. The full project (analysis, data, figures, tests, notes) is on the main branch.

What the demo shows: the arm is given a wrong starting guess of its Jacobian (the base turn flipped), then it has to reach 15 targets at different distances while it learns the real one from the camera. Six targets sit close to the start pose, the base then turns out to the far right in three steps and to the far left in three steps, two targets lift the gripper out at the far sides, and one is low in the middle. It runs once with the Kalman estimator and once with Broyden, and the screen compares the two at the end. Space on the screen moves the demo to the next step.

The demo was tested on the desktop (Ubuntu 24.04, ROS 2 Jazzy). It has not been run in a Mac VM yet. Section 8 says what to do if the VM can't run it.

## Contents

1. What to bring
2. Make the VM (once)
3. Install ROS 2 Jazzy and the tools (once)
4. Get the code and build it (once)
5. Plug in the arm and the camera (at the demo spot)
6. Prep at the demo spot (about 15 minutes before the talk)
7. The demo
8. Common problems
9. What is in this branch

## 1. What to bring

- The arm on its baseplate with the camera and the reference marker, the 12 V supply, the Waveshare board and its USB cable, and the camera USB cable.
- A USB-C hub or adapters. The MacBook Air M4 only has two USB-C ports, and the camera, the servo board and the projector all need one. A hub with USB-A ports and HDMI covers all three.
- The lamp, if the room is dim. The marker detection was tuned with the lamp on the arm.
- The deck with the run 5 video on slides 7 and 8, in case the live demo can't run.

## 2. Make the VM (once)

The Mac is arm64, so the VM has to be arm64 Ubuntu. The old 22.04 VM can only run ROS 2 Humble, so make a new one.

1. Download Ubuntu 24.04 LTS Server for ARM (the file ends in `-live-server-arm64.iso`) from ubuntu.com/download/server/arm.
2. In UTM: Create a New Virtual Machine, Virtualize (not Emulate), Linux, pick the ISO. 4 CPU cores, 8 GB RAM, 45 GB disk. 45 GB is plenty: the system, a desktop and ROS take about 15 GB.
3. Install Ubuntu with the defaults. After the reboot, log in and add a desktop:

       sudo apt update && sudo apt install -y ubuntu-desktop-minimal
       sudo reboot

4. With the VM shut down, open its settings in UTM, go to Input, and set the USB controller to USB 3.0. Leave "Share USB devices from host" on.

## 3. Install ROS 2 Jazzy and the tools (once)

Open a terminal in the VM desktop and paste this whole block:

    sudo apt install -y software-properties-common curl git
    sudo add-apt-repository -y universe
    export ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F "tag_name" | awk -F\" '{print $4}')
    curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo ${UBUNTU_CODENAME:-${VERSION_CODENAME}})_all.deb"
    sudo dpkg -i /tmp/ros2-apt-source.deb
    sudo apt update
    sudo apt install -y ros-jazzy-ros-base python3-colcon-common-extensions \
        python3-numpy python3-opencv python3-scipy python3-serial python3-yaml v4l-utils gh
    sudo usermod -aG dialout,video $USER

What it does: adds the ROS apt repository, installs ROS 2 Jazzy (the base install is enough, the demo has no Gazebo or RViz), the Python libraries the nodes use, v4l-utils for the camera settings, and the GitHub CLI for cloning. The last line lets your user open the servo board (dialout) and the camera (video) without sudo.

Log out and back in so the groups apply. Then check:

    source /opt/ros/jazzy/setup.bash && ros2 --help | head -3
    groups
    /usr/bin/python3 -c "import cv2; print(cv2.__version__)"

Expect the ros2 help text, dialout and video in the groups list, and OpenCV 4.6.0. If the ROS lines fail, follow docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html instead and then install the rest of the list.

Don't pip install OpenCV. The scripts use the apt OpenCV (4.6), which has the camera window support and the ArUco calls they need.

## 4. Get the code and build it (once)

The repo is private, so log in to GitHub first. `gh auth login` asks a few questions: pick GitHub.com, HTTPS, and log in with a web browser (it shows a code to type in on github.com/login/device, which you can do from the Mac).

    gh auth login
    gh repo clone AAljizani/jacobian_online_estimator ~/jacobian_online_estimator -- --branch mac-demo --single-branch
    cd ~/jacobian_online_estimator
    source /opt/ros/jazzy/setup.bash
    colcon build --symlink-install

Expect `Summary: 1 package finished`.

From now on, every terminal for the demo starts with:

    cd ~/jacobian_online_estimator && source demo_env.sh

demo_env.sh sources ROS and the build, puts the terminal on the default ROS domain (the one the real arm uses) and keeps ROS from talking to other computers on the room's network. If a terminal skips it, its nodes won't see the others.

To get a later fix: `cd ~/jacobian_online_estimator && git pull && colcon build --symlink-install`.

## 5. Plug in the arm and the camera (at the demo spot)

Nothing moves in this section.

1. Plug the 12 V supply into the Waveshare board. Plug the board and the camera into the Mac (through the hub).
2. UTM asks whether to connect each new USB device to the VM. Say yes for both. If it doesn't ask, click the USB icon in the VM window's toolbar and pick them there. The camera shows up as "Arducam OV9281" or "Microdia", the board as "USB Single Serial".
3. Check they are in the VM:

       ls /dev/ttyACM* /dev/video*
       v4l2-ctl --list-devices

   Expect /dev/ttyACM0 and the Arducam on /dev/video0. If the Arducam is on another number (for example /dev/video2), change `device: 0` under aruco_pose_node in config/params.yaml to that number, and add `--device 2` to the rig check below.
4. Rig check (read only, never moves the arm):

       cd ~/jacobian_online_estimator && source demo_env.sh
       /usr/bin/python3 scripts/check_rig.py

   What matters:
   - 100/100 frames at more than 90 fps, and the image is not black.
   - ID 1 (the gripper marker) found in at least 95 of 100 frames.
   - All servos answer, torque is off, temperatures are normal, homing offsets match the calibration.

   What to ignore: the lines for ID 2, 3 and 4 say CHECK because those are the wall markers at home. The camera bump check fails for the same reason. The kernel log line may also say CHECK in a VM.

   Run it two or three times. If the frame rate is low or frames are missing, see section 8.

## 6. Prep at the demo spot (about 15 minutes before the talk)

The prep has to be redone every time the rig is carried somewhere, because the targets are saved in camera coordinates. It takes about 13 minutes.

The arm moves from here on. Keep your hand near the stop (the 12 V plug or the power switch) whenever it moves.

Terminal 1, the bringup. It stays running for the prep and the whole demo:

    cd ~/jacobian_online_estimator && source demo_env.sh
    ros2 launch jacobian_online_estimator bringup.launch.py extra_params_file:=config/params_demo.yaml

It starts the four nodes: the joint interface (talks to the servos), the ArUco pose node (camera), the estimator and the controller. params_demo.yaml turns on the camera image for the screen. Expect "connected to 6 servos" and no errors. Torque stays off until the prep turns it on.

Don't Ctrl-C this terminal while the arm is up. Stopping the bringup turns torque off and the arm drops. (On the desktop the prep was done with the plain bringup and then the bringup was restarted with the demo file. Here one bringup with the demo file is used for both, so there is no restart and no drop. The only difference is the camera image for the screen.)

Terminal 2, the prep:

    cd ~/jacobian_online_estimator && source demo_env.sh
    /usr/bin/python3 scripts/prepare_batch.py demo/demo_targets.yaml --operator Abdullah --out-dir demo_out --trials-dir demo_out/trials

What it does: torque on, goes to the start pose, does the test moves there (10 deg on each joint) to measure the real Jacobian, then visits the 15 targets (A to F around the middle, G H I S far right, P Q R T far left, O low) and saves the camera pose of each one. It ends with the arm holding at the last target, torque on. The result is saved to demo_out/<date>_demo_prep.yaml. If a prep file for today is already there, it makes prep2, prep3 and so on.

## 7. The demo

Terminal 3, the screen. Drag the VM window to the projector and make it full screen first (View, Full Screen in UTM).

    cd ~/jacobian_online_estimator && source demo_env.sh
    PREP=$(ls -t demo_out/*_demo_prep*.yaml | head -1)
    /usr/bin/python3 scripts/demo_screen.py --prep $PREP --fullscreen

The left side is the camera with the target ring, the right side shows the times. Click the screen window once so it has the keyboard. Then Space (or Enter) on the screen moves the demo to its next step, so you can run the whole demo from the projector window without going back to the terminal. Enter in terminal 2 does the same thing. q or Esc quits the screen. v switches between the camera and the comparison at the end.

Terminal 2, a short test first (targets A, B and C with Kalman):

    PREP=$(ls -t demo_out/*_demo_prep*.yaml | head -1)
    /usr/bin/python3 scripts/demo.py --prep $PREP --wrong flip_pan --estimator kalman --home-between --chain B C --order A B C

Press Space on the screen for every step. Check that after each target the ring turns green and the arm holds there until you press Space. This is the first real run of that change (before run 5 the next chained target went up right away), so if it doesn't hold, use the run 5 video.

Then the full demo, all 15 targets:

    /usr/bin/python3 scripts/demo.py --prep $PREP --wrong flip_pan --estimator kalman broyden --home-between --chain B C D E F G H I S Q R T

Press Space on the screen before every step. The steps: torque on, start pose, send the wrong starting guess, then the first target shows on the screen and the arm servos to it. When it reaches a target the ring turns green and the time stays up, and the arm holds there. Space again and the next target shows for 1.5 s, then the arm goes to it.

The targets run in this order, with the distance changing as it goes:
- A to F: close, on a ring around the start pose (right up, right down, down, left down, left up, up).
- G, H, I: the base turns right by 18, 38 and 55 deg, one step at a time. At I the camera only sees the side marker (ID 8).
- S: far right with the gripper lifted.
- P, Q, R: the base turns left by 18, 38 and 55 deg (side marker ID 7 at R).
- T: far left with the gripper lifted.
- O: low in the middle.

Targets in --chain start from where the arm is, so the base gets to the far sides in steps. P and O go back to the start pose first. After both methods the screen shows the times side by side.

What it looked like in run 5 on the desktop (all 30 targets reached): Kalman took 3.5 s for the first target, 1.3 to 2.7 s for the rest, 33.5 s in total. Broyden took 2.5 s for the first target, 1.2 to 3.3 s for the rest, 32.6 s in total.

For a shorter demo, add for example `--order A B C G H I` (keep the far targets in their order, because each one starts from the one before).

Ctrl-C in terminal 2 stops the arm at any time and it holds where it is. Running demo.py again starts from the start pose.

When the demo is done the arm holds with torque on. To put it down, hand under the arm first, then in terminal 2:

    ros2 service call /enable_torque std_srvs/srv/SetBool "{data: false}"

Then Ctrl-C the bringup in terminal 1.

## 8. Common problems

The camera doesn't show up in the VM, or check_rig shows low fps or missing frames
- Check UTM's USB menu shows the camera connected to the VM, not to the Mac.
- Unplug and replug the camera, then connect it to the VM again.
- Try the other USB controller setting: shut the VM down, set USB to 2.0 in Input, start it again. The camera dropped out on the old VM in September and it was never fixed, so this is the biggest risk.
- Plug the camera straight into the Mac instead of the hub.
- If it still drops, the VM can't run the demo. Use the run 5 video.

The image is all black
- The camera sometimes gets stuck sending black frames. Only a replug fixed it on the desktop.

ID 1 found in fewer than 95 of 100 frames
- Check the light on the gripper marker. Use the lamp, and avoid glare on the marker.

/dev/ttyACM0 is missing
- Check the board is connected to the VM in UTM's USB menu and the 12 V supply is on (USB alone does not power the servos, but the board still shows up without it).
- If it shows up for a second and disappears, remove brltty, which sometimes grabs USB serial devices: `sudo apt remove -y brltty`, then replug.

"Permission denied" on /dev/ttyACM0 or /dev/video0
- The groups from section 3 didn't apply. Log out and back in, then check with `groups`.

The joint interface refuses to start because of homing offsets
- It checks that the servos still have the calibration in config/observo_follower.json. Don't recalibrate. Check that it is the right arm, then ask before doing anything else.

The bringup can't open the camera
- Another program has it open. Close check_rig.py or any camera viewer first. Only one program can use the camera at a time.

The nodes don't see each other (ros2 node list is empty or missing some)
- Every terminal has to `source demo_env.sh`. A terminal on another ROS_DOMAIN_ID, or without the LOCALHOST setting, won't see the others.
- Run `ros2 daemon stop`, then try again.

"guard: joint N ... deg from the start pose"
- The arm went more than 20 deg from the start pose (or more than 10 deg past a far target) and was stopped on purpose. Run demo.py again. It goes back to the start pose first.

The controller stops with "marker timeout"
- The camera lost the gripper marker for 0.3 s. Check the lighting, then run demo.py again. If it happens a lot, the VM might be dropping camera frames (see the first problem).

The screen says "no camera image"
- The bringup was started without `extra_params_file:=config/params_demo.yaml`. Everything else still works. Fixing it means restarting the bringup, which drops the arm, so only do that with your hand under the arm.

The screen window crashes right away with "GLib-GIO-ERROR ... antialiasing"
- The terminal was opened from VS Code installed as a snap. Use a normal Ubuntu terminal.

Space on the screen does nothing
- The screen window doesn't have the keyboard. Click on it once. Enter in terminal 2 always works too.
- The screen and demo.py have to be in terminals that both sourced demo_env.sh, or they can't talk.

demo.py says the prep file is missing
- The prep in section 6 didn't finish, or demo_out/ is empty. Run the prep again.

A servo gets hot
- The joint interface warns at 50 C and cuts torque at 60 C (the arm drops). Between runs, put the arm down with torque off for a few minutes.

If none of this works in time, present slides 7 and 8 (the run 5 video and the comparison), or bring the desktop, where everything was tested.

## 9. What is in this branch

- jacobian_online_estimator/: the ROS 2 package (the nodes, the Broyden and Kalman estimators, the servo driver).
- launch/bringup.launch.py: starts the joint interface, the ArUco pose node, the estimator and the controller.
- config/: params.yaml (all node settings), params_demo.yaml (camera image for the screen), observo_follower.json (the locked arm calibration), camera_intrinsics.yaml, gripper_board.yaml, calibrated_model.yaml, rig_reference.json.
- urdf/: the SO-101 URDF.
- scripts/demo.py and scripts/demo_screen.py: the demo and the projector screen.
- scripts/prepare_batch.py and scripts/run_batch.py: the prep (run_batch.py has the trial logger it uses).
- scripts/check_rig.py: the read only rig check.
- demo/demo_targets.yaml: the 15 demo targets.
- demo_env.sh: what every demo terminal sources.

The code is the same as on main at 514bd3b. Three modules the demo never imports (dither_condition.py, handeye.py, trial_order.py) and the joint interface only launch file were left out. Only this README and demo_env.sh are new.
