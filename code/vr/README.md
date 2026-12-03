# Vision Pro teleop

Wear the Vision Pro, see what the robot's head camera sees, and move the robot's arms with your hands. Pinch to close a gripper. It works with the simulated playground now and with the real robot once it's built.

There are three parts:

- **The Mac bridge** (`code/xlerobot_rl/vr/`, Python). It runs the robot, real or simulated, turns your hand movements into joint angles, and streams the cameras to the headset.
- **The Vision Pro app** (Swift). It shows the cameras, sends your hand and head tracking, and has buttons for everything. It lives in `~/Developer/XLeRobot/visionos/`, outside iCloud Drive, because Xcode hangs loading projects inside `~/Documents` on this Mac. `code/vr/visionos` links to it. See `visionos/README.md` to build and install it.
- **XLeRobot Control**, a Mac app (in `~/Applications`, built from `~/Developer/XLeRobot/control_app/`). It starts and stops the bridge, shows who is connected and what each arm is doing, records demos and datasets, installs and opens the headset app, and walks through the real robot's setup. It runs the same bridge as the commands below. See `control_app/README.md` there.

`PROTOCOL.md` defines how the bridge and the headset app talk, and the mapping from hands to arms.

## Quick start with the simulator

The quickest way: open XLeRobot Control, press Start, then open XLeTeleop on the headset (the app's Vision Pro page can open it for you). From a terminal instead:

1. On the Mac, from `~/Documents/XLeRobot/workspace.nosync` with the environment active, start the bridge:

   ```fish
   python -m xlerobot_rl.vr.teleop --viewer
   ```

   It prints the Mac's addresses. `--viewer` also opens a window on the Mac that shows the simulation. The first time, macOS may ask whether Python may accept incoming network connections. Allow it.

2. Install the app on the Vision Pro from Xcode (see `visionos/README.md`). The Mac and the Vision Pro must be on the same Wi-Fi network.

3. Open XLeTeleop on the Vision Pro. Allow local network access and hand tracking when it asks. Pick your Mac from the list (or type its address), then press Start.

4. You see the robot's head camera on a large screen, with the two wrist cameras below it. The robot is at a table with four cubes, a can and a bin.

## 3D view: the robot's arms on yours

Set **View** to **3D** in the control panel (or start the bridge with `--view 3d`). Instead of camera screens, the headset draws the simulated scene around you in 3D: table, cubes, bin and the robot's two arms. The scene is drawn larger than real (**Robot size**, 1.6 times by default, or from your range scan), so the robot's arms are as long as yours, and placed so the robot's shoulders sit on your shoulders. Each gripper sits just in front of your palm and turns with your hand, and your own hands are hidden, so you see the robot's arms where your arms are. Reach out and grab a cube where you see it: engage with the thumb-to-middle-finger hold, then pinch to close the gripper.

- Each gripper goes to the point between your thumb tip and index fingertip, and its jaws close along your thumb-to-index line, so a pinch is a grasp.
- The drawn jaw tips open as far apart as your thumb and index fingertips, so they sit on your fingertips. To grab a cube, open your fingers a little wider than it looks, close in, and pinch through it.
- **Fit size**: stretch both arms straight forward toward the spheres for 3 seconds, and the robot is drawn at the size where your full reach is its full reach. It's saved for next time. (The Robot size slider adjusts it by hand.)
- **Place on me** (or the Digital Crown hold) puts the robot back on your shoulders after you move.
- **Hand prediction** (launch window, 40 ms by default) sends your hand poses slightly ahead, which hides most of the delay. Lower it if fast moves overshoot.
- Start the bridge with `--view 3d` to begin in this view; it then runs at 60 steps a second, so the arm moves smoothly.

- A see-through blue **ghost gripper** shows where each gripper is commanded to be: it sits on your fingers at once, and stops at the edge of the arm's reach. The solid robot follows as fast as its motors allow, as the real robot will.
- While an arm is engaged, the control panel shows only Stop, so a pinch to grab can't press a control by accident. Release both arms to see the rest.

How the arm follows your hand: a closed-form solver for the SO-101 (like XLeRobot's own kinematics) turns the base toward the target, places the wrist for the tilt you want, solves shoulder and elbow as a two-link chain, and sets the wrist tilt and roll. Position always comes first; if the arm can't match your hand's tilt there, it uses the nearest tilt it can, and that tilt changes smoothly. It never picks a pose where the arm would hit itself or the cart (a table measured from the model), keeps the elbow and wrist above the table, and chooses which jaw your thumb drives so the wrist roll starts mid-range.

How well it maps:

| Test | Grasp point to fingers | Lag |
| --- | --- | --- |
| Simulated person reaching across the table (`python -m xlerobot_rl.vr.eval_teleop`) | 0.2 cm median, 0.2 to 0.3 cm while still | about 18 ms (it was 74 ms) |
| Your three sessions from 2026-11-28, replayed (`python -m xlerobot_rl.vr.replay`) | 0.3 to 0.8 cm median (it was 0.6 to 1.4 cm) | 37 to 48 ms (it was 76 to 88 ms) |

Lag here is how far the solid robot's grasp point trails your predicted hand pose. Two changes on 2026-11-28 halved it:

- **Lead.** A position motor trails a moving target by its damping over its stiffness, 40 ms for the simulated motors. The bridge sends each arm joint ahead by that time at its current speed, capped at 0.04 rad (about 2 degrees). That way the arm keeps up in small, careful moves without overshooting after fast swings. For a real robot it is off until its motors' delay is measured (`--lead`).
- **A lighter pinch filter.** It smooths the pinch point less: 17 ms of delay instead of 33 ms, for about 1 mm more shake.

The first 3D view was 19 cm off and 150 ms behind with the simulated person. The fixes: aim at the pinch point, not the palm; stiffer simulated motors; gravity compensation on the arms; predicted hand poses; the closed-form solver; holding the simulated cart in place (pressing on the table used to push it away); and keeping the arm out of poses where it hits itself, the cart or the underside of the table.
- This works in the simulator, where the Mac knows the whole scene in 3D. With the real robot, the 3D view shows the robot's arms from their measured joints but not the real objects; use the camera view for those.

## Controls

| To do this | Do this |
| --- | --- |
| Take control of an arm, or let go of it | Touch your thumb to your middle fingertip and hold for half a second. Or press Engage in the control panel. |
| Move the gripper | Move your hand. The gripper moves the same way, in the directions you see on the screen. |
| Tilt or roll the gripper | Tilt or roll your hand. |
| Close or open the gripper | Pinch your thumb and index finger together, or apart. |
| Stop everything at once | Press Stop. |
| Put both arms back in front | Release both arms, then press Home. |
| Reset the cubes (simulator) | Press Reset scene. |
| Drive the base | Use the joystick in the control panel. |
| Turn the robot's head with yours | Turn on Head tracking. |
| Fit the robot's arms to yours | Press Calibrate (range scan) and reach for the spheres that appear. |
| Switch between body and relative mapping | Use the Arm mapping switch in the control panel. |
| See the scene in 3D with the robot's arms on yours | Set View to 3D. |
| Bring the screens back in front of you | Hold the Digital Crown, or tap "Bring screens back" when it appears. |

Details worth knowing:

- Movement is relative. When you engage, the arm stays where it is, and from then on it moves as your hand moves. To get more room, release the arm, move your hand back, and engage again.
- The bridge follows your hand's position in space, not your arm's joints, and inverse kinematics works out the robot's joint angles. Position comes first; the gripper's tilt follows your hand's only as far as the arm has freedom left, so the arm can straighten fully.
- **Body mapping** (after the range scan): the direction of your hand from your shoulder sets the direction of the robot's gripper from its shoulder, and how far out your hand is, as a fraction of your reach that way, sets how far out the gripper is. Hands pulled in close to your shoulders fold the robot's arms; full reach extends them, in any direction. Your hand's orientation sets the gripper's. When you engage, the arm moves to match yours, slowly for the first 1.5 seconds. Turning or nodding your head doesn't move the arms; if you step to a new spot, release and engage again.
- **Calibrate (range scan)** takes about 30 seconds. A sphere appears for each hand; reach toward it as far as you can. It stays about 10 cm beyond your farthest reach, so keep reaching until you can't, and the scan moves on: forward, up, down, out, across your body, and finally close in to your shoulders. Small dots show the edge of your reach as it grows. The headset can't see hands hanging at your sides, so the scan stays in front of you. The bridge saves the result in `workspace.nosync/vr_calibration.json` and starts with body mapping next time (`--mapping relative` or `--no-calibration` skip it).
- **Relative mapping** (before calibrating, or with the switch): the gripper moves as your hand moves since you engaged, by the Scale slider's amount (0.8 before calibrating).
- The arm has five joints, so it can't follow every hand rotation. Turning your hand sideways (left or right, like a steering wheel lying flat) does nothing. Tilting the fingers up and down, and rolling the wrist, both work.
- If the headset loses sight of your hand, the arm holds still. When the hand comes back, the arm continues from where it stopped.
- If the app disconnects, both arms let go at once.
- Joint speeds are limited, and the grippers can't go through the table or the floor, or out of reach.
- Grab mode (in the control panel) closes the gripper as you close your whole hand, instead of pinching. In grab mode the middle-finger gesture is off, so use the Engage buttons.

## Without a headset

XLeRobot Control's Mac control page drives the robot from the keyboard or a PS5 controller. It works for the simulator and the real robot, whichever the session runs. One arm at a time:
- **Movement:** the gripper moves forward and back, left and right, and up and down in the robot's own directions (forward is away from it). It also tilts, and the wrist rolls.
- **Gripper:** opens and closes.
- **Base and head:** the base drives, and the head turns.

It goes through the same solver and limits as headset control: reach, the table, the robot's own body, and joint speeds. Datasets and demo videos record the same way. An arm engaged from the headset follows your hand instead.

## Scenes

```fish
python -m xlerobot_rl.vr.teleop --scene tidy     # cubes, a can and a bin (the default)
python -m xlerobot_rl.vr.teleop --scene towel    # a 23 cm cloth, for folding practice
python -m xlerobot_rl.vr.teleop --scene empty    # just the table
```

In the towel scene, the simulator helps the grippers hold the cloth: a gripper that closes within 2.5 cm of the cloth holds the nearest point of it until it opens. Simulated jaws can't pinch thin cloth off a table the way real ones can. The cloth is good for practicing the motions of folding, but it doesn't behave like a real towel, so don't train policies on it. While recording, the towel scene runs a little slower than real time.

## Record demonstrations

```fish
python -m xlerobot_rl.vr.teleop --record tidy_cubes --task "Put the cubes in the bin."
```

In the headset, press Record to start an episode, Save to keep it, or Discard to throw it away. Saving takes under a second (0.16 s for a 10-second episode here), and the arms hold still meanwhile. Reset the scene between episodes. Add `--resume` to add episodes to an existing dataset, or `--overwrite` to replace it.

The dataset goes to `workspace.nosync/datasets/<name>/`, in the same layout `lerobot-record` writes: 17 joint values, the 17 motor targets as the action, and three camera videos. `lerobot-train` reads it directly. On the real robot, the same command records real demonstrations.

## The real robot

The same bridge and headset app drive the real XLeRobot; only the robot type changes. The easiest way is the Mac app: its Robot setup page walks through connecting, calibrating and checking the joints, then the Teleop page runs it like the simulator. From a terminal, the kit's two-wheel base is:

```fish
python -m xlerobot_rl.vr.teleop --robot-type xlerobot_2wheels \
  --robot-kwargs '{"id": "xlerobot", "port1": "/dev/tty.usbmodemA", "port2": "/dev/tty.usbmodemB", "use_degrees": true, "max_relative_target": 5}' \
  --cameras '{"head": 0, "left_wrist": 1, "right_wrist": 2}' --table-height 0.75
```

- `port1` is the board for the left arm and the head, `port2` the right arm and the wheels. `lerobot-find-port` finds them, and `lerobot-find-cameras opencv` finds the camera numbers. On a MacBook, camera 0 is often the built-in camera.
- Calibrate the motors once with `lerobot-calibrate` and the same `id`. The bridge then restores that calibration by itself. It refuses to start a real robot that has no calibration, because calibrating needs a person moving the joints.
- Before the first session, run `python -m xlerobot_rl.mirror` with the real robot to check that every joint turns the way the simulator expects. Shoulder pan, wrist roll, the head motors and the grippers haven't been checked yet. A wrong one is a one-line fix in `CONVENTIONS` in `lerobot_format.py`.

Safety limits for a real robot:

- The arm joints move at most 3 rad/s (8 in the simulator), and an arm starts slowly when engaged.
- `max_relative_target` limits how far a motor moves in one step, in degrees.
- `--table-height` (meters from the floor) keeps the grippers, elbows and wrists above your table.
- If the headset disconnects, or the Mac app quits, both arms let go and the bridge stops.
- When the bridge stops, the arms move slowly back to where they were when it started, before the motors turn off. Otherwise they would drop.

Keep a hand near the power switch for the first runs. `--lead` makes up for the motors' delay; it's off for a real robot until that delay is measured.

## Demo videos

Press **Record demo video** in the control panel (or start the bridge with `--demo`), do your demo, then press **Stop demo video**. Three recordings run at once and are put together side by side:

- what you see in the headset (recorded from the Vision Pro over the cable or Wi-Fi),
- you, from the Mac's camera, with the microphone so you can talk over it,
- the robot from an outside view in the simulator (with the real robot, its head camera).

The combined video goes to `2 Sim and Training/Results/Demo <time>.mp4`, and the separate recordings to `workspace.nosync/demos/<time>/`. For editing, `demos/<time>/views/` has each view as its own video, trimmed to start and end with the combined one: `headset.mp4`, `camera.mp4` (blurred, with the sound) and `simulator.mp4`. Saving runs in the background, and the arms keep working.

The camera view blurs the room behind you, so people watching can't see your room. The tool `~/Developer/XLeRobot/blur_background/blur_background` finds you in each frame with Apple's person segmentation and blurs everything else. It takes about as long as the video, so a 1-minute demo takes about a minute to save. To keep the background, start the bridge with `--demo-keep-background`. To blur an older demo's camera corner, run:

```
~/Developer/XLeRobot/blur_background/blur_background demo.mp4 demo_blurred.mp4 --region 1280 0 640 360 --keep 1292 12 66 44
```

Here `--region` is the camera corner and `--keep` leaves its "Me" label sharp.

The three recordings are lined up by their start times. The camera helper writes the time its first frame was taken. The headset recording starts a moment after the Vision Pro reports it started, by a different amount each time (0.3 to 0.7 s in three demos). So the recorder lines the headset view up with the camera by matching their motion, because both show you moving. The video starts once all three recordings have begun, so no corner starts black. To put a saved demo together again with these fixes, run `python -m xlerobot_rl.vr.demo_video rebuild workspace.nosync/demos/<time>`. It replaces the demo's copy in Results.

- Point the Mac's camera at where you stand. An iPhone near the Mac works too (Continuity Camera). To list the cameras, run `~/Developer/XLeRobot/camera_helper/"XLeRobot Camera.app"/Contents/MacOS/XLeRobotCamera --list`, then pass `--demo-camera <number or name>`.
- The headset view only records while you wear the headset.

A small helper app, `~/Developer/XLeRobot/camera_helper/XLeRobot Camera.app`, records the Mac's camera. macOS gives camera access to an app, not to a script, and the terminal the bridge runs in doesn't ask for the camera, so macOS stopped ffmpeg there without a prompt. The helper asks for access as "XLeRobot Camera":

- To grant access before a demo, run `~/Developer/XLeRobot/camera_helper/"XLeRobot Camera.app"/Contents/MacOS/XLeRobotCamera --request-access` and click Allow twice, once for the camera and once for the microphone.
- After you rebuild the helper with `build.sh`, macOS asks again, because it treats the rebuilt app as a new app.
- If the camera part is missing from a demo, the reason is in `~/Library/Logs/XLeRobot Camera.log`.

## Session logs

The bridge logs every session's hand data, commands and arm state to `workspace.nosync/vr_sessions/<time>.jsonl` (about 7 MB a minute; `--no-log` turns it off). `python -m xlerobot_rl.vr.replay` runs the newest log through the current code and reports how far the drawn gripper was from your fingers, how often the arm was blocked, and joint stops, so a change can be judged on your real movements before you try it.

## Test without a headset

| Command | What it checks |
| --- | --- |
| `python -m xlerobot_rl.vr.selftest` | The whole Mac side in about 20 seconds: a fake headset engages both arms with the gesture, moves them, pinches, records and saves an episode, and resets the scene. It checks frame rates, arm motion, gripper motion and the saved dataset. |
| `python -m pytest code/tests/test_vr.py -q` | Unit tests: the message format, hand measurements, the hand-to-arm mapping, gestures, safety limits and the server. |
| `python -m xlerobot_rl.vr.fake_headset --save-dir /tmp/fake` | Connects to a running bridge like the app does and runs the demo. It saves what the headset would show. |

The app also runs in the visionOS simulator with simulated hands. To run the real bridge and the app in the simulator together, run this in a terminal (it needs to open port 8765, which a sandboxed shell can't):

```fish
~/Developer/XLeRobot/visionos/scripts/sim_integration_test.sh
```

It builds the app with Xcode, starts the bridge, launches the app with scripted hands, takes screenshots, and checks that the app connected and engaged both arms.

## What has been tested

- The Mac side: the unit tests and the self-test above.
- The app in the visionOS simulator, with its built-in demo Mac and with a stub server, by the agent that wrote it.
- The app's real hand messages (a recorded scripted session) replayed through the real bridge: both arms engage and release by gesture, move, and open and close their grippers.
- The bridge's real messages decoded by the app's own Swift code: welcome, status, notices, pong and all three cameras.
- A full Xcode build of the project, with no compiler warnings.
- The app in the simulator connected to the real bridge over TCP (the integration script, 2026-11-28): the head camera streamed at 28 frames a second, and the scripted hands engaged and released both arms by gesture twice.

Not tested yet: anything on the headset itself, such as ARKit hand tracking, the permission prompts, Bonjour discovery over Wi-Fi, and how the screens and panel sit in your view.

## Files

| File | What it does |
| --- | --- |
| `PROTOCOL.md` | The message format between the app and the bridge, and the control design. |
| `xlerobot_rl/vr/teleop.py` | The bridge: the control loop, recording and streaming. |
| `xlerobot_rl/vr/server.py` | The TCP server and Bonjour advertising. |
| `xlerobot_rl/vr/protocol.py` | Message framing. |
| `xlerobot_rl/vr/hands.py` | Reads hand poses and measures pinches and fists. |
| `xlerobot_rl/vr/retarget.py` | Turns hand and head poses into joint targets: engage, gestures, mapping, limits. |
| `xlerobot_rl/vr/teleop_ik.py` | Inverse kinematics that follows a moving gripper pose. |
| `xlerobot_rl/vr/filters.py` | Smoothing for hand tracking (the One Euro filter). |
| `xlerobot_rl/vr/recorder.py` | LeRobot dataset recording. |
| `xlerobot_rl/vr/calibration.py` | The range-of-motion scan. |
| `xlerobot_rl/vr/scene3d.py` | Sends the simulated scene and its poses for the 3D view. |
| `xlerobot_rl/vr/eval_teleop.py` | Measures mapping error and lag with a simulated person. |
| `xlerobot_rl/vr/replay.py` | Replays a logged session through the current code and measures it. |
| `xlerobot_rl/vr/demo_video.py` | Records and combines the demo video. |
| `xlerobot_rl/vr/synthetic.py` | Makes hand messages from simple poses, for tests. |
| `xlerobot_rl/vr/fake_headset.py` | A stand-in for the app. |
| `xlerobot_rl/vr/selftest.py` | The end-to-end check. |
| `xlerobot_rl/playground.py` | The simulated world and its scenes. |
| `plugins/lerobot_robot_xlerobot_sim/.../playground_robot.py` | The `xlerobot_playground` robot type, so the bridge drives the simulator like a real robot. |
| `vr/visionos/` | A link to the Vision Pro app in `~/Developer/XLeRobot/visionos/`. |

## Troubleshooting

- **The bridge stopped when you dragged in the simulator window** (a `TypeError` from `mjv_moveCamera` in the log). The viewer library called MuJoCo's camera function the MuJoCo 3 way. Fixed on 2026-11-30 by `xlerobot_rl/viewer_compat.py`. Under XLeRobot Control, a problem with the simulator window, or closing it, no longer ends the session.

- **The app doesn't list the Mac.** Check that both are on the same Wi-Fi network. Some office and school networks block devices from finding each other. Type the Mac's address instead (the bridge prints it). If that also fails, the network blocks the connection itself; a phone hotspot or a home network works.
- **The video stutters.** The bridge drops frames instead of letting the delay grow. Move closer to the Wi-Fi router, or use `--jpeg-quality 60`.
- **An arm doesn't engage.** The app has to see that hand. Hold it in front of you, in view of the headset.
- **The arm stops short.** The target is outside the arm's reach or below the table; the arm's pill in the status bar shows this. Release, move your hand back, and engage again.
