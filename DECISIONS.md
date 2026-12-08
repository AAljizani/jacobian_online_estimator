# Decisions

This file is where we write down the decisions we make for the project, when we made them, and why. We started it so that later on, when we're busy and don't remember why we did something a certain way, we can come back here and check. If a decision changes, we add a new entry and mark the old one as replaced instead of deleting it.

## 2026-09-01 - Fixed camera watching the arm (eye-to-hand)

Decision: The camera is on a fixed stand watching the arm, instead of being mounted on the arm. It tracks a marker on the end of the arm. This setup is called eye-to-hand.

Why: With the camera in one fixed spot, we only have to figure out where the camera is compared to the arm base once. This is called hand-eye calibration. The downside is that everything after that depends on that calibration being right, so if it's off, everything else will be off too.

## 2026-09-01 - The arm has to work in 3D

Decision: The end of the arm has to move and be tracked in full 3D, not just on a flat surface.

Why: Our first idea was to track a dot moving on a wall, which is only 2D. Our advisor said that was too limited for a capstone. Working in 3D affects a lot of other choices, like where the camera goes, what marker we use, and how we set up the workspace.

## 2026-09-01 - Using ROS 2 Jazzy and Gazebo Harmonic

Decision: We are using ROS 2 Jazzy and Gazebo Harmonic instead of the newer ROS 2 release (Lyrical).

Why: Jazzy is a long term support release, so it's supported until 2029, and most packages already work with it. Since we have deadlines, we care more about things working than about having the newest version.

## 2026-09-01 - Buying an arm instead of building one

Decision: We are buying an arm instead of building our own. Our budget was around $300 to $500. We don't have a 3D printer, so kits where you print your own parts were out. We picked the SO-101 on 2026-09-08 (see that entry below).

Why: The arm is just what we run our experiments on. The actual project is the Jacobian estimation, so we didn't want to spend our time building an arm when we could buy one and focus on the estimators.

## 2026-09-01 - Both estimators have to run on the real arm

Decision: For our minimum working version, both Broyden and Kalman have to run live on the real arm, not just Broyden.

Why: At first the plan was to only have Broyden running for the minimum version, but we changed it because comparing the two is the whole point of the project. This makes things riskier, because Kalman is harder to tune. Kalman needs to know how noisy the real sensors are, and we can only really find that out on the real hardware, not in the sim. Because of that, we need to start working with the hardware earlier than we first planned, so we have time to tune Kalman before the end of the semester.

## 2026-09-01 - Keeping the controller simple

Decision: The controller that moves the arm toward the goal is a basic proportional controller. We are not doing any trajectory planning or optimization.

Why: What's new in this project is the Jacobian estimation, not the controller. Controllers like this have already been figured out, so there's no reason to spend time on a fancy one or add more things that could go wrong.

## 2026-09-01 - Extra demos if we have time

Decision: If we are ahead of schedule, we will try some extra demos. These are recovering after the arm gets pushed, how it acts near singularities, and changing the target while it's moving. If we aren't ahead, we will only try them at the end if there's time left.

## 2026-09-01 - Things that are out of scope

Decision: We are not doing multiple cameras or stereo cameras, force or torque sensors, more than one arm, custom firmware or circuit boards, putting the arm on a mobile base, or using neural networks to learn the Jacobian. We might mention the neural network idea as future work in the final report.

Why: None of these help with what we're actually trying to show, and each one would take a lot of time we don't have.

## 2026-09-01 - Dual booting Ubuntu on the desktop

Decision: We set up Ubuntu 24.04 as a dual boot on the desktop PC, and that's where all the ROS 2, Gazebo, and hardware work happens. The M1 MacBook Air is only for things that don't need ROS 2, like writing the report, using git, and trying out the math in plain Python.

Why: The project needs a steady, fast USB connection to two things, the camera and the servo bus. If we ran Ubuntu in a virtual machine or used WSL2 on Windows, the USB has to be passed through an extra layer, and that could cause problems. Hand-eye calibration and getting the sim to match the real arm are already the hardest parts of the project, so we didn't want to add another thing that could break. We couldn't dual boot the Mac because Apple Silicon Macs don't support Boot Camp.

## 2026-09-01 - Calling it Project ObserVo

Decision: We call the project Project ObserVo (observe + servo) when we talk about it, in the demo video, and in the writeup. The ROS 2 package is still called jacobian_online_estimator.

Why: ObserVo is short and easier to remember than the package name, which helps when talking about the project or writing about it. We kept the package name the same because ROS 2 packages are supposed to be lowercase with underscores, and renaming it would break paths we already committed.

## 2026-09-08 - Using the SO-101 follower arm

Decision: We are using one SO-101 follower arm. We ordered it from PartaBot, unassembled, with the 12V STS3215 servos.

Why: The biggest reason is the URDF. In simulation we compare our estimators against the real Jacobian that KDL calculates from the URDF, so the URDF has to match the actual arm. The SO-101 has URDF and MJCF models made from its original CAD files, and there is already a ROS 2 Control package for it (so_arm_100_hardware). None of the other arms in our budget had both of those.

The servos also report back a lot of useful information: position, speed, load, voltage, temperature, and errors. That means we can get the real joint angles for the estimator and also log the servo temperature during trials.

The arm has five joints (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll) and a gripper. Some sellers call it a 6-DOF arm because they count the gripper, but the gripper doesn't move the arm around, so it's really a 5-DOF arm plus a gripper. We always call it 5-DOF in our docs.

Other arms we looked at and why we didn't pick them:
- Hiwonder xArm 1S and 2.0: they use their own protocol and there is no ROS 2 URDF we could trust.
- Hiwonder LeArm: one version uses PWM servos, which don't report position back.
- Hiwonder ArmPi FPV: its camera is mounted on the gripper, but our camera is fixed and watches the arm. It also needs its own Raspberry Pi.
- ROBOTIS Koch v1.1: you need a 3D printer to build it, and the motors cost about twice as much.
- Waveshare RoArm-M1: it has no wrist roll joint, and its board does its own inverse kinematics and smoothing, so we couldn't clearly see what we commanded versus what actually happened.
- Hiwonder's version of the SO-ARM101: they changed some of the parts to make them stronger, so the arm doesn't match the original CAD and the URDF would be off.

## 2026-09-08 - Going with the 12V servos

Decision: We are keeping the 12V STS3215 servos that came with the kit. This means we need a 12V power supply that can give at least 5A.

Why: The 12V servos have about 30 kg*cm of torque, compared to about 16.5 for the 7.4V ones. With more torque, each servo works less hard to do the same motion, so it should heat up less. Heat is a problem for our experiments (see the thermal entry below), so this helps. Also, the test data we found online about the STS3215 (backlash, deadband, heating) was measured on this same 12V version, so we can use those numbers directly. The voltage doesn't change the encoder, the protocol, or the kinematics, so the URDF and ROS 2 package still work.

The downside is that the default servo gains in the ROS 2 package were probably tuned for 7.4V servos, so we will need to retune them. The extra torque could also damage the plastic parts, so before we power the arm for the first time we need to lower the torque limit and the overload timeout in the servo settings. We also plan to run the arm slowly on purpose.

Still to do: On 2026-09-15 the spare servo we looked at was the 7.4V C001, which doesn't match this. We need to check the label on the servos we actually get before buying any spares.

## 2026-09-08 - Jacobian size and keeping the wrist roll joint

This entry was partly replaced by the 2026-09-24 entry, because we switched from position only (3x5) to full pose (6x5). We are keeping it here so the history makes sense. The part about keeping wrist_roll active still applies.

Decision: At first we only tracked the marker's 3D position, which made the Jacobian 3x5 (3 position values and 5 joints). To turn the error into joint commands we use damped least squares:

    q_dot = J^T (J J^T + lambda^2 I)^-1 s_dot

We also decided to keep the wrist_roll joint active and never lock it.

Why: Broyden's update only changes the Jacobian in the direction the joints actually moved. So if the arm never moves in some direction, that part of the estimate never gets updated and just gets older and older. It doesn't blow up, it just goes stale. The problem feeds itself too. The controller only moves the arm in directions the current estimate thinks are useful, so the directions the estimate got wrong never get moved in, and never get fixed.

The Kalman filter handles this differently because it keeps track of how uncertain it is about each part of the Jacobian. Directions that aren't moving show up as growing uncertainty instead of just staying stale. This difference between the two methods is the main thing we are comparing. If we locked wrist_roll, a lot of this behavior would go away, and so would the thing we are trying to study.

## 2026-09-08 - Only update the estimator when the joints actually moved

Decision: The estimator only updates when the measured joint change is at least 1.5 degrees. We use the joint angles the servos report back, not the angles we told them to go to. On 2026-09-28 we also changed it to add up the joint change since the last update instead of looking at one control step at a time.

Why: The STS3215 servos have a deadband of about 10 encoder counts, which works out to around 0.88 degrees. If the error between where the servo is and where it's told to go is smaller than that, the servo just doesn't move. On top of that there is some backlash in the gears, around 0.5 to 0.9 degrees, which shows up when a joint changes direction. Put together, small commands can pile up without the joint moving at all, and then the joint jumps once the error gets big enough. This is called stick-slip. It also means the joint moves at uneven times, so the Kalman filter can't assume the time between updates is always the same.

This matters for the estimator because Broyden and Kalman both learn from pairs of "how much the joints moved" and "how much the marker moved." If we used the commanded angle, we would be telling the estimator the joint moved when it really didn't, and the marker change would just be camera noise. Over time that pulls the Jacobian estimate in the wrong direction. It's also where the estimate can blow up, because the update divides by the size of the joint change squared, and dividing by a number close to zero gives huge values.

In the sim we found that looking at one step at a time almost never passed the 1.5 degree check when the arm moves slowly, so we switched to adding up the change since the last update.

Still to do: The deadband is a setting stored in the servo, so we need to read the real value off our servos once the arm arrives instead of assuming 10 counts. On Ubuntu we can use FT_SCServo_Debug_Qt for this. The 1.5 degree number might change after that, and we should log whatever value we end up using.

## 2026-09-08 - Adding a small back and forth motion (dither)

Decision: To keep the estimator learning, we add a slow, small back and forth motion on top of the joint commands. This is called dither. It has to be bigger than the deadband and backlash, so for now bigger than 1.5 degrees.

Why: If the dither is too small or too fast, the servo and the gear backlash basically swallow it. The joint doesn't really move, but we would still be commanding a change. That gives the estimator the same bad data we talked about in the gating entry, where it thinks the joint moved but the marker change is just noise.

Still to do: Once the arm arrives, move each joint back and forth with smaller and smaller steps until the marker stops responding. That number tells us both the dither size and the gating threshold.

## 2026-09-08 - Mixing up trial order because of servo heat

Decision: We will mix Broyden and Kalman trials together in a random order instead of running all of one and then all of the other. We will log the servo temperature the whole time, and the software will stop the experiment well before 70 C.

Why: Someone tested the STS3215 moving back and forth continuously, and it went from 48 C to 71 C in about 110 minutes. They didn't see the servo shut itself off when it got too hot, and the position error got worse as it heated up. Our experiments are a lot of small repeated motions, which is pretty much the same thing. If we ran all the Broyden trials first and all the Kalman trials after, the Kalman trials would happen on hotter servos. Then we wouldn't know if Kalman did worse because of the method or because of the heat, and there would be no way to fix that after the fact.

## 2026-09-08 - Where to put the ArUco marker

This entry was partly replaced by the 2026-09-22 entry, because we decided to put the marker directly on the arm instead of on a separate tab. The reasoning about the offset still matters.

Decision: The marker should not sit exactly on the wrist_roll axis. We planned to pick how far off the axis it sits by testing different distances in the sim.

Why: If the marker is right on the wrist_roll axis, rolling the wrist only spins the marker in place and doesn't move its position, so that joint's column in the Jacobian is basically zero. If the marker is too far off the axis, it tilts away from the camera when the wrist rolls, and ArUco pose gets worse at steep angles. The depth estimate gets bad first. So there is a middle range that works best.

Still to do: In the sim, try different offsets and plot how big the wrist_roll column is against how tilted the marker gets. Before trusting any estimator results, also log the size of each column of the KDL Jacobian across the workspace.

## 2026-09-08 - Checking the joint zero positions

Decision: Before we trust any comparison between the sim and the real arm, we need to check that the joint zero positions on the real arm match the URDF.

Why: There are two ways this could go wrong without us noticing. First, the SO-101 models support two different ways of setting zero. The newer way puts zero in the middle of each joint's range, and the older way puts zero with the arm stretched out flat. If ours doesn't match the URDF, KDL will calculate the Jacobian for the wrong arm pose. Second, if there is no calibration file, the hardware package falls back to a generic formula, (ticks - 2048) * 2pi / 4096, which gives the wrong joint range. Either problem would still let the sim check pass, just against the wrong answer, so we would never see an error.

Still to do: Command a known angle, measure the actual joint angle by hand, and compare it to /joint_states. Take a photo of each joint at zero while building the arm. Ask PartaBot which zero convention their build uses. Until this is done, Phase 1 isn't really finished.

## 2026-09-08 - Camera type and keeping everything rigid

Decision: We are using a global shutter black and white camera watching the arm from a fixed spot. The camera and the arm base will be clamped to the same rigid surface, and we will use our own diffuse lighting instead of just room lights.

We bought the camera on 2026-09-12. It's an Arducam B0332 (OV9281, USB). We also bought a SmallRig magic arm clamp, a CAMVATE cheese plate, and Velcro straps to mount it. We still haven't picked the baseplate.

Why: A normal rolling shutter camera captures the image one row at a time, so a moving marker looks slightly bent. That would mess up the pose, and the error would change with how fast the arm moves, which the estimator would think is part of the Jacobian. A global shutter captures the whole image at once, so this doesn't happen. The catch is that global shutter with a short exposure needs a lot of light, and if the marker corners are too dark, the pose gets noisier. That's why we need our own lighting.

The camera and arm have to stay locked together because the camera to arm transform is only correct while nothing moves. If the camera shifts even a little during a session, from a cable getting pulled or someone bumping the desk, it would look like Jacobian error that neither estimator actually caused.

## 2026-09-22 - Camera placement and marker mounting

Decision: The camera sits straight ahead of the arm and is level, with no tilt up or down. It's fixed to the same rigid surface as the arm. The ArUco marker goes directly on the arm, not on a bracket. ROS 2 runs on the desktop PC.

Why: With the camera straight ahead and level, the marker faces the camera pretty directly in the working pose. ArUco pose is most accurate when the marker faces the camera, so this gives us the best data.

## 2026-09-24 - Tracking the full marker pose (6x5 Jacobian)

Decision: We now track the full pose of the marker, which is 3 position values and 3 rotation values. With 5 joints, the Jacobian is now 6x5. This replaces the 3x5 position only setup from 2026-09-08. We are using one ArUco marker for now, and maybe more later. For frame notation we write the frame it's measured in as a superscript before the letter and the frame it describes as a subscript after, so {}^C T_M is the marker pose in the camera frame.

Why: The arm doesn't just move the marker around, it also rotates it. Only tracking position throws away the rotation information, and a lot of what wrist_roll does is rotation.

Still to decide: The 2026-09-08 entry talked about the null space, which is the set of joint motions that don't change what we're tracking. That made sense for 3x5, where there are more joints than things being tracked. But 6x5 has more tracked values than joints, so if the Jacobian is full rank there isn't a null space anymore. The problem is still there, it's just better described as directions that don't get moved much or are hard to see. The 2026-09-28 sim showed this with the rotation rows. We need to pick one way to describe this and use it everywhere in the report.

## 2026-10-26 - Keeping one joint calibration for all trials

Decision: We calibrated the follower arm with LeRobot and saved the file in config/observo_follower.json. We use this same calibration for every trial. If we ever have to calibrate again, like after swapping a servo, we write it down and treat the trials from before and after as separate groups.

Why: The calibration sets each joint's zero from where we hold the arm by hand, so it never comes out exactly the same twice. Between two runs the zeros moved by about 5 to 10 degrees. If that happened between Broyden and Kalman trials, the joint angles wouldn't line up, and it could look like a difference between the estimators when it's really just a different zero.

Still to do: Check that wrist_roll reads close to 0 degrees in the middle pose, because its offset hit the 2047 limit.

## Nov 2: Servo deadband
The servo dead zone registers read 1 count on every joint, not 10 like we assumed.
Measured deadband in the working pose is 2 to 6 counts (0.18 to 0.53 deg), see data/deadband/.
Elbow and shoulder lift are bigger in the minus direction because of gravity.
Small steps under about 1 deg land up to 0.3 deg off because of stick-slip. Above 1.5 deg joints track within about 0.2 deg.
Dither is set to 8 counts (0.7 deg) so it stays above every joint's deadband.
The 1.5 deg update gate stays for now. It gets set for real after marker noise is measured.

## 2026-12-02 - Talking to the servos with our own driver

Decision: The joint interface node talks to the STS3215 servos with our own small driver (jacobian_online_estimator/feetech_bus.py) written with pyserial. It doesn't use LeRobot or the so_arm_100_hardware ros2_control package. It still reads the LeRobot calibration file and turns counts into angles with the same formula LeRobot uses, so the angles match the locked calibration.

Why: We want to release this as a ROS 2 package, so everything it needs has to install through rosdep. pyserial does (python3-serial). LeRobot only lives in our conda env, and mixing a conda env into ROS 2 is fragile anyway, since it has a different numpy than ROS. so_arm_100_hardware isn't released on the ROS buildfarm, and it handles calibration its own way, so its angles wouldn't match our locked calibration without more work. The Feetech protocol is simple, and the register addresses were checked against the table LeRobot uses. If we want ros2_control later, the same driver code can sit inside a plugin.

The node also refuses to start if the homing offsets stored in the servos don't match the calibration file. That way it catches it if the arm ever gets calibrated again by accident.

## 2026-12-04 - Camera intrinsics from 65 ChArUco images

Decision: The camera intrinsics in use are data/derived/intrinsics_mjpg_65img.yaml, calibrated from all 65 ChArUco images in data/raw/2026-12-03_intrinsics/mjpg. The reprojection error is 0.44 px and fx is 903.6 px.

Why: The first 40 images had a lower error (0.27 px) but the board was never tilted more than 22 degrees, so the focal length was only known to about 2 px. We took 25 more images with the board tilted up to 72 degrees. With all 65 the focal length is known to about 0.8 px. We also tested each calibration on images it was not made from. All of them did about the same on both groups of images, so the higher error with 65 images comes from the new images being a bit noisier, not from a worse calibration. The images are MJPG because that is what the camera runs at 100 fps.

## 2026-12-04 - How the Kalman estimator is set up

Decision: The Kalman estimator treats the 30 entries of J (row by row) as the state and models them as a random walk. Q gets added to P once every time an update is accepted, not per second. The covariance update uses the Joseph form, P = (I - KH) P_minus (I - KH)^T + K R K^T, and then P is made symmetric again. Both estimators log the innovation, and the Kalman one also logs NIS, so we can check if Q and R fit the data.

Why: Updates only happen when the arm has moved more than the gate since the last one, so the time between updates depends on how fast the arm is moving. If Q was per second, a slow move would make the filter forget more than a fast move over the same distance. Per update ties the forgetting to the moves themselves. The Joseph form gives the same answer as the simple formula, but it can't lose positive definiteness from rounding. NIS should average about 6 if Q and R are right, which gives us a way to tune R from real data.

We also found the right citation. Our notes called this "Piepmeier style", but Piepmeier, McMurray and Lipkin (1999, 2004) use recursive least squares with a forgetting factor. The Kalman filter on the Jacobian entries is from Qian and Su (ICRA 2002). Piepmeier's method is a special case of the Kalman filter, and so is Broyden with alpha = 1 (P = I, R = 0). We checked both in the tests.

## 2026-12-04 - When the estimators skip an update

Decision: Both estimators go through the same gate. It only updates when the measured joint motion since the last accepted update is at least delta (1.5 deg for now). It skips and logs the reason when there's no gripper marker, when the marker reading is bad (reprojection error or ambiguity over the limit), when the set of gripper markers used changes, when the pose jumps, or when joint data is missing. After a marker switch or a pose jump it starts counting from that frame again, so no update ever spans the bad frame. Each camera frame is paired with the joint angles at the moment the frame was taken.

Why: Dividing by a tiny dq is what makes Broyden blow up, and the encoder can't see backlash, so the gate uses measured motion and not commanded motion. A switch between the two gripper markers or a flipped pose would look like a real move of a few mm or degrees, and the estimator would learn something wrong from it. Using the same gate for both estimators keeps the comparison fair.

## 2026-12-04 - How the controller turns dq into a servo goal

Decision: The servo goal is the last goal plus dq_cmd, kept within 5 deg of where the joint really is (command_mode integrate). The controller uses a damped pseudo-inverse where the damping only turns on when the smallest singular value of J gets small, and if a step is too big the whole step gets scaled down instead of clipping each joint.

Why: Our servos don't move for a goal that's only 3 to 5 counts away (it depends on the joint, see data/deadband/). Near the target the steps get smaller than that, and with goal = q + dq the joints just stop. With integrate the small steps add up until they get past the deadband, and it doesn't need to know the deadband. On a made up arm with our measured deadband, integrate reached the target in every run. The plain goal missed by up to 2.5 mm past the 5 mm line at gain 0.2 (analysis/fake_arm_study.py, made up arm, not hardware). Scaling the whole step keeps its direction, so the arm moves the way the control law asked and the estimator learns from the move that was planned.

## 2026-12-04 - Marker layout and the two gripper markers

Decision: The markers are ID 1 on the front of the gripper (50 mm), ID 11 on the right side of the gripper (25 mm), ID 12 on the shoulder (25 mm), ID 4 standing up on the table facing the camera (40 mm), and ID 2 and ID 3 on the wall (40 mm). All DICT_4X4_50, sizes measured. The two gripper markers get solved together as one rigid set, so the pose comes from all the corners that are visible. Until the offset between ID 1 and ID 11 is calibrated on the rig, the node uses ID 1 alone.

Why: The first reference marker turned out to be on the part that turns with shoulder_pan, so it couldn't be a fixed reference. ID 4 is on the same table the arm is bolted to. The wall markers aren't on the same rigid body, but they show if the desk moves. A single marker that faces the camera head on can only give rotation to about 2 to 3 degrees on our test images, and it can flip. With both gripper markers in one solve, the ambiguity dropped under 0.05 on the test images, and there's no jump when the pose switches from one marker to the other. Which frame the gripper pose is given in (camera or ID 4) is still open.

## 2026-12-05 - Pilot batch protocol

Decision: All trials in a batch start from one shared starting Jacobian (J0). It comes from one set of test moves at the start pose, is saved to a file, and gets sent to the estimator right before servoing in every trial. The pilot uses 3 targets (joint offsets from the start pose), each checked at the rig first so the gripper marker stays in view. Every estimator gets every target, twice, in a shuffled order made from a recorded seed. A trial starts only after 60 s since the last one and with every servo at 40 C or less. A trial ends when it reaches the target (5 mm and 3 deg) or after 30 s of servoing. A trial that doesn't reach the target counts as failed, is kept and reported, and isn't run again.

Why: With the same J0, the same targets and the same cooldown, a difference between Broyden and Kalman comes from the estimators and not from how each trial started. The estimator also updates during the moves that set up the target, so J0 is sent again right before servoing. The bringup stays up for the whole batch, because the joint interface cuts torque when it shuts down and the arm would drop, so the estimator kind is switched while it runs. The shuffled, interleaved order spreads servo heating over both estimators. Failed trials aren't rerun because that would favor the trials that worked and push reruns later in the session when the servos are warmer. The heating rate hasn't been measured yet, so the 60 s and 40 C may change after the pilot.

## 2026-12-05 - Main batch design

Decision: In the main batch each trial sends J0 once and then servos through 6 targets in a row without resetting J. A leg ends 1 s after the target is reached, or fails after 15 s and the trial goes on to the next target, with 60 s for the whole trial. There are 4 orders of the 6 targets, run 3 times with each estimator, so 24 trials in a shuffled, interleaved order from a recorded seed. The main thing we compare is the median prediction error of each trial (how well J predicted the measured motion before each update). We also measure a probe J at every target with 10 degree test moves, once per batch, and compare the estimated J to it. The update gate stays at 1.5 degrees on the measured joint motion, and dither is off. The analysis plan (metrics, the paired Wilcoxon test, effect sizes and exclusion rules) is fixed before any main trial runs.

Why: The pilot trials lasted about 1 second with 5 to 10 updates, which is too short to show staleness, and the final error mostly showed where the last step landed inside the tolerance. With 6 targets in a row, J keeps getting updated across legs, and legs where wrist roll doesn't move can show its column going stale, which is what the project studies. There's no true Jacobian on the real arm, so the prediction error works on every trial, and the probe J gives a measured reference at the targets. The backlash test showed no play between the servo shaft and the link, and the noise at rest showed that a smaller gate would let one update change the rotation part of J by 20 to 50 percent from camera noise alone, so 1.5 degrees stays. Dither would hide the staleness we want to see, so it can be its own comparison later. Fixing the analysis before the data exists means we can't pick the metric that happens to look best.

## 2026-12-05 - Kalman noise settings and Broyden step

Decision: For the main batch the Kalman filter uses a dx noise std of 0.489, 0.645 and 0.431 mm for position and 0.465, 0.442 and 0.076 degrees for rotation, a starting uncertainty P0 of 1e-4 (m/rad)^2 on every entry of J, and Q of 1e-5 per update (unchanged). Broyden keeps alpha = 1.

Why: The old noise values came from the marker sitting still, and they were 6 to 64 times too small for real motion, which made the Kalman filter far too sure of itself (its NIS check came out 49 to 1158 when it should be about 6). The new values are what one Jacobian can't explain over all 83 updates of the pilot, so they include camera noise during motion, timing between the joints and the camera, and stick-slip. With them and P0 = 1e-4 the NIS check is 6.01, inside the expected range, even when each trial is checked with noise values worked out from the other trials. P0 = 1e-4 also matches how far J0 was off on the pilot. A smaller Broyden step looked better on the pilot, but only because the pilot trials were short and J0 was already good, so barely changing J0 wins there. That won't hold in longer trials, and alpha = 1 is plain Broyden, the special case of the Kalman filter we explain in the method. Both estimators were set from the pilot data, and the main batch is new data, so the comparison data doesn't shape the settings (analysis/tune_kalman_noise.py).

## 2026-12-06 - Smooth goals in the joint interface

Decision: The joint interface doesn't jump to a new goal anymore. When a command comes in, the goal it writes to the servos slides there in a straight line over 0.1 s (smooth_time_s), written 50 times a second, so a 1 degree step becomes five 0.2 degree steps. Every written goal still stays within 5 degrees of the joint and inside the limits. This is used for every move from now on, gotos and servoing both.

Why: The arm shook while it moved, and we could see it on the gripper marker. Reading the servo settings showed acceleration and speed are both 0, which means as fast as possible, so every new goal was a full speed start and then a hard stop. With goals every 0.1 s that happened 10 times a second, and the shake in the encoders and on the marker peaked right at 10 Hz. We ran the same moves both ways. With the slide the 10 Hz part of the shake was about two thirds smaller (shoulder_lift 0.104 to 0.038 degrees, marker 1.12 to 0.38 mm) and the moves took the same time. We changed it in the joint interface and not in the servo settings so the change is in our code and gets recorded with every trial. The main1 batch and everything before it used the old jumps, so the next batches don't move the same way as main1. That is why the wrong J0 batch will have its own good J0 trials instead of being compared to main1.

## 2026-12-06 - Side markers ID 7 and ID 8 on the gripper

Decision: Two more gripper markers, ID 7 on the right and ID 8 on the left edge of ID 1's plate, each at 90 degrees to ID 1, 30 mm. Together with ID 1 they make three faces of a cube on one rigid piece. ID 11 stays on the right side of the arm. The gripper pose keeps coming from ID 1 alone until the side markers are calibrated relative to ID 1.

Why: The camera is straight ahead, so ID 1 turns edge on when shoulder_pan turns far and the gripper is lost. Wrist roll doesn't help, because ID 1 faces along the wrist roll axis and rolling only spins it in place. Turning the pan by hand about 90 degrees each way with the new markers, at least one gripper marker was seen in every frame, and at each handoff two markers were seen together for a while, which is what we need to find where the side markers sit relative to ID 1. Putting them on ID 1's own plate keeps them on the same rigid piece, so the transforms between them don't change.

## 2026-12-06 - Use the pooled cube1 and he1 fit as the hand-eye calibration

Decision: The hand-eye calibration we use from now on is one fit of the he1 capture and the cube1 capture together, with markers ID 1, ID 7 and ID 8. It has one camera to base transform, one set of joint offsets (shoulder_lift, elbow_flex, wrist_flex) and one gripper to marker transform per marker. ID 11 is left out. The file is data/derived/handeye/20261206_cube1_pooled_solution.yaml, made by analysis/cube_solve.py with --pool-with.

Why: The he1 model still predicts ID 1 at the he1 test poses about as well as it did in he1 (1.33 mm and 0.66 degrees against 1.22 mm and 0.42 degrees), so the camera and ID 1 did not move between the two captures and both describe the same rig. Pooling uses all 72 observations, covers shoulder_pan out to about 90 degrees each way, and gets the offsets to about 0.3 degrees. Solving cube1 alone, solving with he1 held fixed, and the pooled fit all agree on where ID 7 and ID 8 sit relative to ID 1 within about 2.5 mm and 0.3 degrees. ID 11 turned out to be on the wrist link, before wrist roll, so it is not fixed to the gripper. Treated as a gripper marker its rotation error followed wrist roll almost one to one, and its single 25 mm marker also flipped in some frames.

## 2026-12-06 - Gripper pose from one board of ID 1, 7 and 8

Decision: The gripper pose is solved from every glued gripper marker in view (ID 1, 7 and 8) together, as one rigid board, and stays in ID 1's frame. We picked this over solving each marker on its own and switching between them. The layout of the board is fitted to the marker corners in the image, not taken from the hand-eye fit. If two or more markers are in view and one of them is off by more than 3 px under the joint solution, it is dropped and the rest are solved again (board_max_marker_px, provisional).

Why: With two faces in view, a flipped solution for one face doesn't fit the other, so the pose can't flip, and every corner in view gets used. The estimator already skips its update whenever the set of markers behind the pose changes, so a small difference between faces at a handoff can't get into J. With only ID 1 in view the pose is exactly what it was before, so earlier data is still comparable. The layout from the hand-eye fit was off by 0.5 px (ID 7) and 1.24 px (ID 8) in the image, while the layout fitted to the corners is off by about 0.16 px, also on views it wasn't fitted to. The drop rule is there because in the first sweep a nearly edge on ID 1 pulled the joint solution 14 to 21 mm off at the handoffs. With both changes the pose covered shoulder_pan from -85 to +85 degrees with no gaps, and a change of markers moved it by 0.13 to 0.58 mm.

## 2026-12-06 - The package also saves a calibrated model of the arm

Decision: After enough measurements the package saves a calibrated model of the arm: the camera to base transform, the gripper to marker transform, and joint zero offsets for the URDF. With it, J at any pose comes from the model. Whether that J is good enough to run the arm without the camera is something we will test, by comparing the model J with the J measured by the estimators. The online estimators stay for when the arm changes, like heat drift, a bump or gear slack. This adds to the Sep 1 scope and doesn't replace anything in it.

Why: We can't hand over one measured J, because J changes with the pose. In main1 the probe J at targets 11 to 15 degrees of joint motion away was 6 to 14 percent different from J0. Most of the model already comes out of the hand-eye calibration, so what is left is saving it in a form someone else can load.

## 2026-12-06 - Wrong J0 batch design

Decision: The next batch (wj1) starts each trial from a J0 that is wrong on purpose, made from the batch's own good J0 the same way every time. There are four conditions: the good J0, the camera frame turned 60 degrees about the optical axis (rot_z60), the position rows times 2 (pos_x2), and the shoulder_pan column with the wrong sign (flip_pan). Every trial runs the same target sequence, A C B E D F from main1, so leg 1 is always the same move. 2 estimators x 4 conditions x 3 repeats = 24 trials in a seeded interleaved order, with every (estimator, condition) pair once per block and at most 2 of one estimator in a row. The estimator settings stay the same as main1 (Broyden alpha 1, Kalman P0 1e-4, Q 1e-5, the measured R, gate 1.5 degrees, gain 0.2, 1 degree steps), plus the goal smoothing and the gripper board from Dec 6. The reference J at every update is the model J from the pooled hand-eye fit. There are two primary metrics: recovery, the median prediction error over the first 10 updates, and staleness, the J error against the model J after the last update. Both are tested on the 9 wrong J0 pairs pooled (condition, repeat), with a Wilcoxon signed-rank test, a rank-biserial r and a bootstrap CI as in main1. Each condition on its own is only described. Kalman with P0 sized to the J0 error is only tried offline on the recorded motion. A trial stops as failed if any joint gets more than 20 degrees from the start pose. The gripper pose stays in the camera frame and the board keeps its 3 px drop threshold.

Why: main1 started from a J0 that was already good everywhere it went, so it couldn't show what updating J is for. Each condition here is a mistake someone could actually make: a turned camera or a bad hand-eye rotation, a marker size entered wrong, a joint direction set backwards. We didn't use random errors because at only 25 percent random error about a quarter of them are already unstable, since the weak directions of J flip easily. With the structured ones we know ahead of time how far each is from unstable (the margin is 0.5 for rot_z60 and pos_x2, and flip_pan starts out unstable). In a simulation on the calibrated model, every condition still reached every target. What differed was how much of the J error was left after 6 legs, and that depends a lot on Kalman's P0. We kept P0 at the main1 value so the hardware comparison is between the same two estimators as before, and try the matched P0 offline instead. The model J matches the measured J0 to 7.6 percent, so it can be the reference at every pose instead of only at the targets. The guard is there because a flipped column sends a joint the wrong way first.

## 2026-12-07 - Calibrated model batch design (mj1)

Decision: The mj1 batch tests if the calibrated model J is good enough to servo with, next to the two online estimators. A third estimator kind called model gives J from the calibrated model at the joints of every frame and never learns. It runs on the same gate, controller and settings as wj1. The estimators are model, Broyden and Kalman, all from the good J0, with the same sequence A C B E D F from the main start pose. Each block has each estimator once, in a seeded random order, and there are 4 blocks, so 12 trials. We look at legs reached, leg times, final error, the prediction error of each J on the logged moves, J error against the model J per column and the smallest singular value of the J in use. Results are medians per estimator and the difference between model and each estimator within a block. There is no statistical test because 4 blocks is too few. Exclusions are the same as wj1 and nothing gets rerun.

Why: The Dec 6 decision says we would test the model J against the J measured by the estimators. If the model servos as well as the estimators, then the online estimators are only needed when the arm changes. If not, then the model is missing something the arm does, like gear slack or the elbow stopping short. The model uses the same gate and logs the same prediction error so all three are measured the same way.

## 2026-12-07 - Robustness batch design (rb1)

Decision: The rb1 batch covers the robustness demos in stretch 2. There are two kinds of trial. In a target change trial the arm starts toward target A and 1.0 s later the target switches to C while the arm is still moving. In a disturbance trial the arm reaches A, holds, then gets moved by a goto to its joints plus 6, -6, 6, -6 and 10 degrees, and then has to servo back to A. Targets A and C are the main1 offsets. The estimators are Broyden, Kalman and model. Each block has every (estimator, kind) pair once, and there are 2 blocks, so 12 trials. A trial stops as failed if any joint gets more than 25 degrees from the start pose. We measure time from the switch or knock to reaching the target, error left, path ratio, updates fired and their prediction error, and J error against the model J. All of it is only described, with no test.

Why: The scope says disturbance recovery and a target change mid trial. The knock is a goto and not a hand push so it is the same every time and gets logged. Moving the joints like this is not the same as the arm being knocked loose, because the servos hold position, but it does put the arm somewhere the estimate has not been yet. The guard is wider than wj1's 20 degrees since the knock alone moves the wrist roll 10 degrees.

## 2026-12-07 - Near singular batch design (sg1)

Decision: The sg1 batch starts from a near singular pose, 3.6, -60, -58, -40, 3.6 degrees, with the elbow close to straight. It runs the same A to F offsets and the same sequence A C B E D F as main1. The estimators are model, Broyden and Kalman with the good J0 measured at that pose. Each block has each estimator once, and there are 3 blocks, so 9 trials. The arm gets there with goto_deg.py through 3.6, -76, 10, -3, 3.6 so it only goes up on the way. The guard and exclusions are the same as wj1. Everything is only described: legs reached, leg times, final error, prediction error, J error against the model J and the smallest singular value of the J in use and of the model J.

Why: The scope says near singularity behavior. Near the main start pose and inside the joint limits there is no near singular pose. The lowest smallest singular value there was 0.0168 m/rad against 0.0198 at the start. The only near singular region in reach is the elbow close to straight, near -67 degrees. From this start pose the model gives 0.0031 at the start and 0.0010 to 0.0060 at the targets, and the marker stays within 16 degrees of facing the camera. The confound is distance: the marker is about 877 mm from the camera here against about 330 mm at the main start, so camera noise is bigger. We will report that next to the results.

## 2026-12-07 - Correction to the near singular batch design (sg1)

Decision: This replaces the start pose and targets in the sg1 entry above. The start pose is now 3.6, 24.1, -66.8, 82.4, 3.6 degrees and the targets are the main1 offsets A to F at half size: A 4 -3 2.5 3.5 4, B -3 2 -2.5 -3 4, C 2.5 2.5 -2.5 4 4, D -4 -2 3 -2 -4, E 2 -3 3 -3 -4, F -2 3 -3 2 -4. The arm gets there with goto_deg.py through 3.6, -34, 6, 58, 3.6. Everything else in the sg1 entry stays the same (model, Broyden and Kalman, 3 blocks, 9 trials, the sequence A C B E D F, the guard and exclusions, described only).

Why: The search behind the first sg1 entry compared the facing angle without its sign, so it counted a marker facing away from the camera as facing it. At the old start pose ID 1 faces 175 degrees away from the camera, so the camera would not see the gripper there. The dry run did not catch it because the fake arm doesn't check which way the marker faces. With the sign fixed (analysis/singularity_map.py), the only near singular poses where ID 1 faces the camera have the elbow almost straight with the arm reaching toward the camera, and the full size targets run out of the image there. The new start has a model sigma_min of almost 0, the targets 0.0006 to 0.0007 m/rad (the main start is 0.0198), and the marker stays in the image and within 44 degrees of facing the camera at every target and probe move. The marker is about 209 mm from the camera here against about 324 mm at the main start, so camera noise is smaller, not bigger. The moves are half size, so the legs are shorter than in the other batches.

## 2026-12-07 - Rest the arm with torque off between trials

Decision: Between trials the sequence and robustness runners turn torque off for the whole wait (60 s), with no prompts, and turn it back on and go to the start pose right before the next trial. If a servo is still over the start limit (40 C) when the wait is up, torque stays off until every servo is at 36 C or less. What happened in the wait and the temperatures are written into the notes of the next trial. --hold-between gives the old way back. This starts partway through wj1 (the first trial after the runner is restarted with it) and is used in every batch after it.

Why: The old cooldown held the start pose with torque on, and at the start pose the elbow carries the weight of the arm. During wj1 the elbow went from 41 C after trial 7 to 49 C while it waited, so waiting there with torque on heats it instead of cooling it. In every wj1 trial the elbow also sat 3.2 to 3.9 degrees short of its command when it moved lower, while the other joints were within 0.6 degrees, so it works hardest of all the joints. In main1 we already had to stop the runner by hand and cool with torque off. The start pose is within about 1 degree of where the arm rests with torque off, so turning torque off there barely moves it, and every trial starts with a goto to the start pose anyway. The trials themselves don't change, only what happens between them.

## 2026-12-07 - Rest at the main start between sg1 trials

Decision: In sg1 the arm goes from the near singular start pose back through 3.6, -34, 6, 58, 3.6 to the main start between trials, rests there with torque off, and goes back out the same way before the next trial (run_sequence_batch.py --rest-path, given once per pose).

Why: Resting with torque off between trials only works where the arm already rests with torque off, which is the main start. The sg1 start pose has the arm stretched toward the camera, so with torque off it would drop, and holding it there with torque on loads the shoulder and elbow even more than the main start does, so they would heat up faster than in wj1.

## 2026-12-07 - Near singular batch with 5 degree test moves (sg2)

Decision: The near singular batch runs as sg2 instead of sg1. The start pose is 3.6, 22, -66.8, 82.4, 3.6 degrees (shoulder_lift 22 instead of 24.1) with the same half size targets and everything else from the sg1 entries. The bringup runs with config/params_explore5.yaml for sg2, which is params.yaml with 5 degree test moves instead of 10. The sg1 order and its failed prep are kept and not used.

Why: The sg1 prep stopped at its first test moves. With the arm stretched toward the camera, shoulder_lift sagged about 4 degrees under the weight (28.2 for a goal of 24.1), and the 10 degree shoulder test move from there turned ID 1 49 degrees away from the camera, where it was lost. Checked against the model with 0 to 6 degrees of shoulder sag and 0 to 3 degrees of elbow shortfall, no start pose near this singularity keeps every 10 degree test move in view, because the camera is only about 200 mm away, so turning the marker toward the camera moves it out the top of the image. With 5 degree test moves and the shoulder at 22, the test moves at the start stay under 40 degrees from facing the camera even with that sag. The test moves only make J0 and the probe J, the trials themselves don't use them.

## 2026-12-07 - Near singular batch back at shoulder_lift 24.1 (sg3)

Decision: The near singular batch runs as sg3, from the option 1 start pose 3.6, 24.1, -66.8, 82.4, 3.6 with the half size targets, and with the 5 degree test moves from the sg2 entry. The sg2 order is kept and not used.

Why: At the sg2 start (shoulder_lift 22) the target check lost the marker completely at target B, because lowering the shoulder raised the marker past the top of the image. At 24.1 all six targets passed again (100 percent of frames, ambiguity 0.031 to 0.056). The sg1 prep failed there only because of the 10 degree shoulder test move, and with 5 degree test moves and the measured 4 degree sag the shoulder only reaches about 33 degrees, where the model has ID 1 about 34 degrees from facing the camera against 49 where it was lost.

## 2026-12-07 - Near singular batch dropped

Decision: The near singular batch is not run. The sg1, sg2 and sg3 orders and the two stopped preps are kept and not used. The near singular region goes in the paper from the singularity map and from main1, where the J in use already got as low as sigma_min 0.0015, and the failed attempts go in as a limitation.

Why: At sg3 the marker was lost at the same shoulder test move even with 5 degree moves (lost from shoulder_lift 33.0 on). Near the elbow straight singularity, with the marker facing the camera, the arm reaches toward the camera and the marker is only about 200 mm away, so it stays in view over only a few degrees of shoulder lift. That is a limit of one fixed camera at this distance, not of the estimators. Abdullah chose to report what we have.

## 2026-12-07 - Dither batch (dt1)

Decision: Run a dither batch called dt1. Broyden and Kalman, two conditions: good (no dither) and dither_roll1p5 (a 1.5 degree sine on wrist_roll with a 2 second period, only while servoing), both from the good J0. Sequence A C B E D F with the main1 targets, 4 repeats, 16 trials in a seeded interleaved order. Everything else as mj1. The primary result is the wrist_roll column error against the model J after the last update, dither minus no dither, paired by estimator and block, 8 pairs pooled over both estimators, with a Wilcoxon signed rank test, the median difference and a bootstrap 95 percent CI. The rest is described only. Exclusions as main1. The analysis is analysis/dither_batch.py, written and checked on the fake arm before the batch.

Why: The project description promises the effect of gating and dither. The gate is covered by the gate replay of the recorded trials, but dither has been 0 in every batch since the 2026-12-05 decision, which left a dither on condition for later. Dither goes on wrist_roll only because that is the column that goes stale in every batch, and roll barely moves the gripper (about 0.2 mm per degree), while the other joints move it 3.6 to 5.7 mm per degree and would fight the 5 mm reach tolerance. 1.5 degrees (3 degrees peak to peak) is about 5 times the lost motion measured on roll (0.49 to 0.61 degrees), so the backlash doesn't swallow it, and it stays under the 3 degree rotation tolerance. A 2 second period gives most of a cycle in each leg of about 1.3 seconds.
