# XLeRobot Control

A Mac app for running Vision Pro teleop sessions. It runs the same bridge as `python -m xlerobot_rl.vr.teleop`, so everything in `code/vr/README.md` applies.

## Pages

- **Teleop:** choose the simulator or the real robot, the scene and the view, and press Start. It shows the Mac, the Vision Pro and the robot, with each connection's state, the address to type in the headset, and live status for each arm. While a session runs, you can record a demo video, place the robot on you, fit its size, send the arms home, reset the scene, release the arms, and record dataset episodes.
- **Mac control:** drive the robot without the headset, from the keyboard or a PS5 (DualSense) or other game controller. It moves one arm's gripper at a time in 3D, tilts it, rolls the wrist, and opens and closes it. It also drives the base and turns the head, on whichever robot the session runs. The page lists the keys and buttons, and shows the input live. The bridge uses the same solver and limits as headset control. Keys only count while the window is in front, and not while you type in a text box. The controller works with the simulator window in front too. If input stops, the robot holds still within 0.25 s.
- **Vision Pro:** the paired headsets and whether each is in reach. It installs or updates the XLeTeleop app (which builds it with Xcode) and opens it on the headset.
- **Robot setup:** for the real XLeRobot. It lets you choose the two motor boards' ports, say whether the wheels are connected, and calibrate the motors on a guided page (pictures of the pose, live range bars; `tools/make_calibration_images.py` draws the pictures). Terminal calibration is still there as a fallback. It also opens the joint check (the simulated robot copies the real one), and sets the cameras and the safety limits (table height, most a joint may move per step).
- **Demos:** saved demo videos, to play, show in Finder, open the separate views, or rebuild with the latest fixes.
- **Log:** everything the bridge and the other tools print.

A menu bar item starts and stops the bridge and records demos when the window is closed. Settings (Command-comma) set the workspace folder and the demo camera, and turn the background blur on or off.

## How it talks to the bridge

It starts the bridge with two extra options:

- `--status-lines`: the bridge prints `@status {json}` twice a second (`monitor_status()` in `teleop.py`).
- `--control-stdin`: the app sends commands as JSON lines on the bridge's standard input, in the headset app's format (`{"action": "demo_start"}`). Mac control sends `{"type": "jog", "arm": "right", "move": [x, y, z], "pitch": ..., "roll": ..., "grip": ..., "drive": [forward, turn], "head": [pan, tilt]}` 30 times a second, each value -1 to 1 (`TeleopController._manual_arm`). When the app quits, that input closes and the bridge stops.

Stop sends the bridge Ctrl+C, so it saves a demo video in progress and, for a real robot, moves the arms back to where they started before the motors turn off.

## Build

```fish
./build.sh --install
```

This compiles `Sources/*.swift` with `swiftc` (no Xcode project) and draws the icon. It signs the app with the Apple Development certificate, and copies it to `~/Applications`. The app needs macOS 26 or later.

## Check it without the window

```fish
"XLeRobot Control.app/Contents/MacOS/XLeRobotControl" --selftest        # starts the real bridge offline, switches its view, drives an arm as the keyboard would, stops it
"XLeRobot Control.app/Contents/MacOS/XLeRobotControl" --snapshot /tmp/x # pictures of each page with sample data
```

The pictures show the layout, but not Liquid Glass, colors or the sidebar list, which macOS draws only on screen.
