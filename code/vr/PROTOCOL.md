# XLeRobot Vision Pro teleop: protocol and design

This file defines how the Vision Pro app (`code/vr/visionos/`) and the Mac
bridge (`code/xlerobot_rl/vr/`) talk to each other. Both sides must follow it.
Version 1.

## Roles

- **Mac bridge (server).** It owns the robot, real or simulated. It turns
  hand data into joint targets, detects gestures, records datasets, and
  streams camera frames. All teleop logic lives here, so it can change
  without rebuilding the app.
- **Vision Pro app (client).** It sends hand and head tracking, shows the
  camera feeds, shows status, and sends button presses. It makes no control
  decisions.

## Connection

- TCP. The Mac listens on port **8765** on all interfaces. The app connects.
- Both sides turn on TCP_NODELAY.
- The Mac advertises itself with Bonjour, service type **`_xleteleop._tcp`**.
  The app browses for it and also accepts a typed host and port.
- One app connection at a time. A new connection replaces the old one.
- If the connection drops, the app retries every 2 seconds, and the Mac
  disengages both arms at once.

## Framing

Every message is:

| Bytes | Content |
| --- | --- |
| 4 | Length L of the rest of the message (uint32, big-endian) |
| 1 | Kind: `1` = JSON message, `2` = video frame |
| L - 1 | Payload |

- **Kind 1 (JSON):** a UTF-8 JSON object with a `"type"` field.
- **Kind 2 (video frame, Mac to app only):** 2 bytes header length H
  (uint16, big-endian), then H bytes of UTF-8 JSON header, then the JPEG
  bytes. Header: `{"camera": "head", "seq": 812, "w": 640, "h": 480, "t": 1234.567}`.
  `t` is the Mac's clock (seconds) when the frame was captured.

Readers must reject L > 8 MB and close the connection.

## Coordinates

- The app sends poses in its ARKit world frame: meters, **y up**, x right,
  -z forward when the immersive space opened.
- Matrices are 4x4, sent as 16 numbers in **column-major** order (the order of
  `simd_float4x4` columns: column 0 first). The translation is numbers 12, 13
  and 14.
- Round numbers to 4 decimal places to keep messages short.

## App to Mac

### hello

Sent first, once per connection.

```json
{"type": "hello", "app": "XLeTeleop", "version": 1, "device": "Apple Vision Pro", "simulated_hands": false}
```

### hands

Sent on each hand-tracking update, at most 90 times a second.

```json
{
  "type": "hands",
  "seq": 1042,
  "t": 8812.331,
  "head": [16 numbers],
  "left":  {"tracked": true, "wrist": [16 numbers], "joints": [81 numbers]},
  "right": null
}
```

- `t`: the app's clock, in seconds (`CACurrentMediaTime()`).
- `head`: origin-from-device transform. Send the identity matrix if world
  tracking isn't running.
- A hand is `null` when ARKit has never seen it. `tracked` is false when ARKit
  lost it; send its last pose.
- `wrist`: origin-from-wrist-joint transform (hand anchor transform times the
  wrist joint's anchor-from-joint transform).
- `joints`: x, y, z world positions of all 27 skeleton joints, in this order:

  | # | Joint | # | Joint | # | Joint |
  | --- | --- | --- | --- | --- | --- |
  | 0 | wrist | 9 | indexFingerTip | 18 | ringFingerIntermediateTip |
  | 1 | thumbKnuckle | 10 | middleFingerMetacarpal | 19 | ringFingerTip |
  | 2 | thumbIntermediateBase | 11 | middleFingerKnuckle | 20 | littleFingerMetacarpal |
  | 3 | thumbIntermediateTip | 12 | middleFingerIntermediateBase | 21 | littleFingerKnuckle |
  | 4 | thumbTip | 13 | middleFingerIntermediateTip | 22 | littleFingerIntermediateBase |
  | 5 | indexFingerMetacarpal | 14 | middleFingerTip | 23 | littleFingerIntermediateTip |
  | 6 | indexFingerKnuckle | 15 | ringFingerMetacarpal | 24 | littleFingerTip |
  | 7 | indexFingerIntermediateBase | 16 | ringFingerKnuckle | 25 | forearmWrist |
  | 8 | indexFingerIntermediateTip | 17 | ringFingerIntermediateBase | 26 | forearmArm |

  Write this order out explicitly in code. Don't rely on `allCases`.

### command

Sent when the user presses a button.

```json
{"type": "command", "action": "engage", "arm": "left"}
```

| action | Fields | Effect |
| --- | --- | --- |
| `engage` | `arm`: left, right or both | The arm starts following that hand, from where both are now |
| `disengage` | `arm` | The arm stops and holds its pose |
| `toggle_engage` | `arm` | Engage if disengaged, and the reverse |
| `stop` | none | Disengage everything and stop the base, at once |
| `home` | none | Move both disengaged arms to the home pose |
| `calibrate` | none | Release both arms and run the range-of-motion scan (about 30 s): each hand reaches for target spheres in 8 directions, then pulls in close. It turns on body mapping and sets `scale`. The Mac sends `calibration` messages for the app to draw, and the steps show on the head camera image. `stop` cancels it. |
| `reset_scene` | none | Simulator only: put the objects and the robot back |
| `record_start` | none | Start a new episode |
| `record_save` | none | Save the episode |
| `record_discard` | none | Throw the episode away |
| `set` | `key`, `value` | Change an option; see below |
| `place` | none | 3D view: put the robot's shoulders on the user's shoulders again, facing where the user faces |
| `demo_start`, `demo_stop` | none | Start or stop a demo video: the headset view, the user (Mac camera) and the simulator, combined side by side. Status reports `demo: {active, seconds, saving}`. |
| `fit_size` | none | 3D view: the user stretches both arms forward for 3.5 s; the Mac sets `size` so their full reach matches the drawn arm's full reach, and saves it. Spheres to reach toward come as `calibration` messages. |

Options for `set`:

| key | value | Meaning |
| --- | --- | --- |
| `scale` | number, 0.3 to 1.5 | Robot movement per unit of hand movement |
| `rotation` | bool | Follow hand rotation (tilt and roll), or position only |
| `gripper_mode` | `"pinch"` or `"grab"` | Gripper follows thumb-to-index distance, or how closed the whole hand is |
| `head_tracking` | bool | Robot head follows your head |
| `mapping` | `"body"` or `"relative"` | Body: your arm pose sets the robot's (needs the range scan). Relative: the gripper moves as your hand moves since engage. (`"overlay"` is set by the 3D view, not by the app.) |
| `view` | `"camera"` or `"3d"` | Camera: the camera screens. 3D: the simulated scene drawn around you, with the robot's arms on yours (see "3D view" below). |
| `size` | number, 1.0 to 2.5 | 3D view only: how many times larger than the real robot the scene is drawn, so the robot's arms match yours. |

### drive

Sent about 20 times a second while the user holds the on-screen joystick.

```json
{"type": "drive", "forward": 0.5, "turn": -0.2}
```

Both values go from -1 to 1. Positive `turn` turns left. The Mac stops the
base if no drive message arrives for 0.3 seconds. Send one with zeros on
release.

### ping

Sent once a second. `{"type": "ping", "id": 17, "t": 8812.331}`. The Mac
replies with a pong carrying the same `id` and `t`, so the app can show the
round-trip time.

## Mac to app

### welcome

Sent right after hello.

```json
{
  "type": "welcome",
  "version": 1,
  "robot": "xlerobot_playground",
  "cameras": [{"name": "head", "w": 640, "h": 480}, {"name": "left_wrist", "w": 320, "h": 240}],
  "options": {"scale": 0.8, "rotation": true, "gripper_mode": "pinch", "head_tracking": false},
  "recording": {"enabled": true, "task": "Put the cubes in the bin."},
  "can_reset": true,
  "can_drive": true
}
```

### status

Sent 10 times a second.

```json
{
  "type": "status",
  "arms": {
    "left":  {"engaged": true, "tracked": true, "gripper": 35.0, "error_mm": 4.2, "limited": false},
    "right": {"engaged": false, "tracked": true, "gripper": 100.0, "error_mm": 0.0, "limited": false}
  },
  "options": {"scale": 0.8, "rotation": true, "gripper_mode": "pinch", "head_tracking": false},
  "recording": {"enabled": true, "active": false, "busy": false, "seconds": 0.0, "episode": 3, "saved": 2, "task": "Put the cubes in the bin."},
  "fps": 29.8
}
```

- `gripper`: 0 closed to 100 open.
- `error_mm`: how far the gripper is from where the hand asks it to be.
- `limited`: the target is outside the arm's reach, so the arm stopped at the
  edge.
- `busy`: the Mac is saving an episode. The arms hold still meanwhile.

### calibration

Sent 10 times a second while a range-of-motion scan runs, and once with
`"active": false` when it ends. Positions are ARKit world coordinates, so
the app draws them where they are.

```json
{
  "type": "calibration", "active": true,
  "text": "Range scan (2 of 9): reach each hand forward and up, as far as you can, toward its sphere.",
  "progress": 0.11,
  "targets": {"left": [-0.2, 1.8, -0.4], "right": [0.2, 1.8, -0.4]},
  "points": {"left": [[-0.2, 1.5, -0.6]], "right": [[0.2, 1.5, -0.6]]}
}
```

- `targets`: where each hand should reach now, or null when that hand is done.
- `points`: the outer edge of each hand's reach so far, at most 120 per hand.

### toast

A short notice for the user. `{"type": "toast", "text": "Saved episode 3", "level": "info"}`.
`level` is `info`, `warn` or `error`.

### pong

`{"type": "pong", "id": 17, "t": 8812.331}`

### Video frames (kind 2)

- `head` at the control rate (30 frames a second), 640x480.
- `left_wrist` and `right_wrist` at half that rate, 320x240.
- The Mac drops frames rather than queue them when the connection is slow,
  so the delay never builds up.

## 3D view

With `view` set to `"3d"`, the app draws the simulated scene in 3D around
the user instead of showing the camera screens. The scene is drawn `size`
times larger than real, and placed so the robot's shoulders sit on the
user's shoulders, facing where the user faced. Each gripper's grasp point
goes to the point between the thumb tip and index fingertip, and its jaws
close along the thumb-to-index line (mapping `"overlay"`), as in MIT's
VisionProTeleop and Open-TeleVision, so the user reaches out and grabs
objects where they see them. The app hides the user's own hands in this
view, and sends hand poses predicted about 40 ms ahead (ARKit's
`handAnchors(at:)`) to hide the delay.

### scene (Mac to app, JSON)

Sent when the 3D view starts, and with `"active": false` when it ends.

```json
{
  "type": "scene", "active": true,
  "geoms": [
    {"body": 14, "kind": "mesh", "mesh": 3, "size": [0, 0, 0], "pos": [0, 0, 0], "quat": [1, 0, 0, 0], "rgba": [0.2, 0.2, 0.2, 1]},
    {"body": 0, "kind": "box", "mesh": null, "size": [0.45, 0.2, 0.02], "pos": [0, 0.4, 0.72], "quat": [1, 0, 0, 0], "rgba": [0.5, 0.36, 0.24, 1]}
  ],
  "meshes": [{"id": 3, "nvert": 1203, "nface": 2398}],
  "flex": {"nvert": 100, "faces": [0, 1, 10, ...], "rgba": [0.95, 0.55, 0.45, 1]}
}
```

- Coordinates are MuJoCo's: meters, z up. Each geom sits in its body's
  frame at `pos` and `quat` (w, x, y, z). Body 0 is the world and never moves.
- `kind` is `box`, `sphere`, `cylinder`, `capsule`, `plane` or `mesh`.
  `size` uses MuJoCo's meaning: half sizes for a box; radius for a
  sphere; radius and half length (along z) for a cylinder or capsule; half
  sizes in x and y for a plane (0 means very large).
- `flex` is the cloth in the towel scene, or null: its vertex count and its
  triangles as vertex index triples. Its vertices come with each pose.
- Geoms on bodies numbered 10000 and up are ghost grippers: see-through
  copies of each gripper (body = 10000 + the gripper body), posed where the
  gripper is commanded to be. The app draws them like any other body.

### Mesh data (Mac to app, kind 3)

Each mesh in `meshes` follows right after the scene message, once:

| Bytes | Content |
| --- | --- |
| 2 | Header length H (uint16, big-endian) |
| H | JSON header: `{"mesh": 3, "nvert": 1203, "nface": 2398}` |
| 12 × nvert | Vertex positions, float32 x, y, z, little-endian |
| 12 × nvert | Vertex normals, float32, little-endian |
| 12 × nface | Triangles, uint32 vertex indices, little-endian |

### scene_pose (Mac to app, JSON)

Sent every control step while the 3D view is on.

```json
{
  "type": "scene_pose",
  "root": [16 numbers],
  "bodies": {"14": [0.1, 0.2, 0.9, 1, 0, 0, 0]},
  "flex": [x0, y0, z0, x1, ...]
}
```

- `root`: column-major 4x4 that turns MuJoCo coordinates into ARKit world
  coordinates. It includes the scale and the turn from z-up to y-up.
- `bodies`: position and quaternion (w, x, y, z) of each moving body, in
  MuJoCo world coordinates.
- `flex`: the cloth's vertex positions, or absent.

## Gestures (detected on the Mac)

- **Engage toggle:** touch your thumb to your middle fingertip and hold for
  0.4 seconds. That arm engages, or disengages. Let go before the next toggle.
- **Gripper, pinch mode:** the thumb-to-index fingertip distance sets the
  gripper. 1.5 cm or less is closed, 8 cm or more is fully open.
- **Gripper, grab mode:** how closed the whole hand is sets the gripper.
  Middle-finger toggling is off in this mode; use the buttons.
- **Lost tracking:** an engaged arm holds still while ARKit can't see that
  hand. When the hand comes back, the arm continues from where it stopped.

## Teleop mapping (on the Mac)

Body mapping (after the range-of-motion scan):

- The scan measures each hand's farthest reach in 8 directions in front of
  the user, from an estimate of the shoulder, and how close in it comes.
  (The headset can't see hands hanging at the user's sides, so the scan
  stays in front.)
- The direction of the hand from the user's shoulder sets the direction of
  the gripper from the robot arm's shoulder. How far out the hand is, as a
  fraction of the user's reach that way, sets how far out the gripper is:
  hands pulled in close fold the robot arms, full reach extends them.
- The neck position and the user's facing direction are taken at engage,
  so turning or nodding the head doesn't move the arms.
- The hand's orientation sets the gripper's, lined up in the forward pose.
- On engage the arm moves to match the hand, slowly for the first 1.5 s.

Relative mapping:

- Movement is relative. On engage, the Mac records the hand pose and the
  gripper pose. After that, the gripper moves by the hand's movement times
  `scale`.
- Directions follow the user's view: hand to the right moves the gripper to
  the robot's right, forward moves it away from the robot, up moves it up.
  "Forward" is where the user faced when they engaged.
- Position comes first: the inverse kinematics puts the gripper where the
  hand is, and tilts it toward the hand's tilt only with the freedom left
  over. Near full reach, tilt gives way. With `rotation` off, the gripper
  keeps the tilt it had at engage, as far as the position allows.
- With `rotation` on, the gripper's tilt and roll follow the hand's. The arm
  has five joints, so it can't follow a sideways turn of the hand.
- Joint speeds are limited, and targets are kept inside the arm's reach and
  above the table or floor.

## App design

- **Launch window:** the list of Macs found with Bonjour, a host and port
  field, the connection state, and a Start button that opens the immersive
  space. A toggle for simulated hands.
- **Immersive space** (progressive immersion, so the Digital Crown blends in
  the room):
  - A large screen with the head camera, about 1.8 m wide, 2 m away, at eye
    height.
  - The two wrist cameras on smaller screens below it.
  - A status bar: connection, round-trip time, frame rate, a pill per arm
    (gray disengaged, green engaged, orange hand not tracked) with the
    gripper value, and the recording state.
  - A control panel below and in front, tilted toward the user: engage left,
    engage right, stop, home, reset scene, record, save, discard, a scale
    slider, toggles for rotation and head tracking, a gripper-mode picker, a
    drive joystick, recenter, and exit.
  - Recenter places the screens in front of the user's current head pose.
- **Simulated hands** (automatic in the visionOS simulator, which has no hand
  tracking; also a toggle):
  - *Scripted*: hands near the user's lap that engage, trace circles, pinch,
    and roll the wrist, in a loop.
  - *Manual*: two spheres the user can drag in the immersive space, one per
    hand, plus a pinch slider per hand.
- **Launch arguments** for automated tests (read with `UserDefaults`):
  `-XLHost 127.0.0.1 -XLPort 8765 -XLAutoStart YES -XLSimHands scripted`.
  With `XLAutoStart`, the app connects and opens the immersive space without
  any taps.
