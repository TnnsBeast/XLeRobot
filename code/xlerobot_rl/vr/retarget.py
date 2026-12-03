"""Turn hand and head tracking into joint targets for both arms and the head.

The controller works in the robot's own frame, on a private copy of the
MuJoCo model with the base at the origin: forward is +y, right is +x and up
is +z. It works the same for the real robot and the simulator, because it
only needs the joint angles.

There are two mappings (see code/vr/PROTOCOL.md):

- "body", after the range-of-motion scan (calibration.py): the direction
  of the hand from the user's shoulder sets the direction of the gripper
  from the robot's shoulder, and how far out the hand is, as a fraction of
  the user's reach in that direction, sets how far out the gripper is.
  Hands pulled in to the shoulders fold the robot arms; full reach extends
  them. The hand's orientation sets the gripper's.
- "relative", described below: the gripper moves by the hand's movement
  since engage.
- "overlay", in the app's 3D view: the app draws the scene `size` times
  larger than real with the robot's shoulders on the user's shoulders, and
  each gripper's grasp point sits just in front of the palm and turns with
  the hand, so the robot's arms move one to one with the user's.

How an arm follows a hand in relative mapping:

- Engage stores the hand's pose and the gripper's pose. From then on the
  gripper moves by the hand's movement times `scale`, in the directions the
  user sees: right, forward (away from the user) and up.
- With `rotation` on, the gripper turns the way the hand turns since
  engage, measured in the hand's own frame: rolling the hand rolls the
  gripper about its own axis, and tilting the fingers down tilts the gripper
  down, whatever angle the gripper points at. The arm has five joints, so a
  sideways turn is lost.
- Joint speeds are limited, and targets stay inside the arm's reach and
  above the table or floor.
- If ARKit loses an engaged hand, the arm holds still. When the hand comes
  back, the arm continues from where it stopped.

Gestures:

- Thumb to middle fingertip, held for 0.4 s, toggles engage for that hand
  (pinch gripper mode only).
- Pinch mode: thumb-to-index distance sets the gripper.
- Grab mode: how closed the whole hand is sets the gripper.

All joint values here are sim angles in radians, in the order of
lerobot_format.SIM_JOINTS: left arm (5), left jaw, right arm (5), right jaw,
head pan, head tilt.
"""

import math
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from xlerobot_rl.ik import CLOSE_AXIS, POINT_AXIS
from xlerobot_rl.lerobot_format import SIM_JOINTS
from xlerobot_rl.model import ARMS, HEAD_JOINTS, JAW_RANGE, build_model
from xlerobot_rl.vr.calibration import CALIBRATION_FILE, RangeScan, load_calibration, save_calibration
from xlerobot_rl.vr.filters import OneEuroFilter, RotationFilter
from xlerobot_rl.vr.hands import Hand, HandsFrame, head_yaw_pitch, neck_pivot, user_frame
from xlerobot_rl.vr.teleop_ik import AnalyticArmIK, TeleopArmIK

SIDES = ("left", "right")

# The robot's right, up and back directions in the controller's model, as
# the columns of a rotation matrix. The robot faces +y.
ROBOT_FRAME = np.column_stack([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

# Gripper mapping. Pinch mode: thumb-to-index distance in meters. Grab mode:
# Hand.openness (below 1.0 for a fist and about 1.8 for a flat hand). The
# grab values are estimates from hand proportions; check them on the device.
PINCH_CLOSED, PINCH_OPEN = 0.015, 0.08
GRAB_CLOSED, GRAB_OPEN = 1.1, 1.6
# In the 3D view the drawn jaw tips open as far apart as your thumb and
# index fingertips, so they sit on your fingertips. The jaw tips' gap at each
# jaw angle (rad, m), measured on the model's jaw meshes; past 1.2 rad the
# tips swing past each other. ARKit's thumb and index tip joints read about
# 1.2 cm apart when the fingertips touch (0.6 to 1.5 cm in the logs); before,
# a 4 cm reading opened the drawn jaws about 7.5 cm, 2.7 times the fingers.
JAW_TIP_GAP = ((-0.2, 0.0), (0.0, 0.002), (0.1, 0.009), (0.2, 0.017), (0.3, 0.024), (0.4, 0.031),
               (0.5, 0.038), (0.6, 0.045), (0.7, 0.051), (0.8, 0.057), (0.9, 0.063), (1.0, 0.069),
               (1.1, 0.075), (1.2, 0.077))
FINGERTIPS_TOUCH = 0.012  # m between the thumb and index tip joints

# Engage toggle: thumb to middle fingertip closer than this, with the index
# finger away from the thumb, held for TOGGLE_HOLD seconds. The fingers must
# then part past TOGGLE_RELEASE before the next toggle.
TOGGLE_TOUCH = 0.02
TOGGLE_INDEX_AWAY = 0.03
TOGGLE_RELEASE = 0.035
TOGGLE_HOLD = 0.4

# Safety limits.
MAX_JOINT_SPEED = 3.0  # rad/s for arm joints
MAX_HEAD_SPEED = 3.0  # rad/s
MAX_GRIPPER_SPEED = 400.0  # gripper units (0 to 100) per second
REACH = 0.39  # m from the shoulder pitch joint; the straight arm reaches about 0.40 m
MIN_REACH = 0.12  # m, keeps the gripper away from the robot's own body
FLOOR_CLEARANCE = 0.03  # m

# Lead: a position motor trails a moving target by about its damping over
# its stiffness (kv / kp), 40 ms for the simulated arm motors. Sending each
# arm joint ahead by that time at its current speed removes most of that
# delay. The speed is smoothed, and the lead is capped, because during a fast
# swing the arm can't keep up anyway and a large lead made it overshoot by
# up to 20 cm in a replayed session. Smoothing at 10 Hz rather than 5 Hz lets
# the lead fade sooner when the hand stops, which halved the overshoot at stops.
LEAD_SPEED_CUTOFF = 10.0  # Hz
MAX_LEAD = 0.04  # rad
ARM_JOINT_INDEXES = np.array([0, 1, 2, 3, 4, 6, 7, 8, 9, 10])  # in the 14 joint targets

# Body mapping: the gripper's orientation in the user's forward reach is
# the one it has pointing straight ahead at this offset from its shoulder.
BODY_FORWARD_OFFSET = np.array([0.0, 0.37, 0.0])
# How much larger than real the 3D view draws the scene by default: a
# typical arm reaches about 0.62 m, the robot's 0.39 m.
DEFAULT_SIZE = 1.6
# Fit size: how long the user holds both arms straight forward, and the part
# at the end that is measured.
FIT_SECONDS = 3.5
FIT_MEASURE = 1.5
# Where the drawn robot's shoulders go: 15 cm below the neck estimate, about
# 10 cm below the user's own shoulders. The real robot's arms sit only 18 cm
# above its table, so at full size the table came out at chest height, and
# in a live session a quarter of the reaches went below it. Lower shoulders
# put the table nearer a natural working height.
SHOULDER_DROP = 0.15
# Keep the gripper above the cart's top: x and y extent in the robot frame,
# and the lowest allowed grasp point there (the cart top is at 0.855 m).
CART_KEEPOUT = ((-0.25, 0.25), (-0.30, 0.22), 0.90)

# On engage in body mapping, the arm may have far to go to match the user's
# arm, so it moves slowly at first.
SOFT_START_SECONDS = 1.5
SOFT_START_SPEED = 1.0  # rad/s

# Mac control (keyboard or game controller, through XLeRobot Control): the
# speeds at full key press or stick deflection.
MANUAL_SPEED = 0.15  # m/s for the grasp point
MANUAL_TURN_SPEED = 1.5  # rad/s for the gripper's tilt and the wrist roll
MANUAL_GRIP_SPEED = 120.0  # gripper units (0 to 100) per second
MANUAL_HEAD_SPEED = 1.0  # rad/s
MANUAL_TILT_RANGE = (-1.75, 1.2)  # rad: from pointing a little past straight down to well up

# Base speeds for the joystick at full deflection.
MAX_BASE_SPEED = 0.2  # m/s
MAX_TURN_SPEED = 45.0  # degrees per second

# Where "home" puts each gripper, in the robot frame: in front of the robot,
# above the table, pointing forward and down.
HOME_TARGETS = {"left": (-0.13, 0.40, 0.87), "right": (0.13, 0.40, 0.87)}
HOME_POINT_DIR = np.array([0.0, 0.5, -0.866])
HOME_GRIPPER = 60.0


@dataclass
class TeleopOptions:
    scale: float = 0.8
    rotation: bool = True
    gripper_mode: str = "pinch"  # or "grab"
    head_tracking: bool = False
    mapping: str = "relative"  # or "body", after the range scan; "overlay" in the 3D view
    view: str = "camera"  # or "3d"
    size: float = DEFAULT_SIZE  # 3D view: how many times larger than real

    def set(self, key: str, value) -> str | None:
        """Change one option. Returns an error message, or None."""
        if key == "scale":
            self.scale = float(np.clip(float(value), 0.3, 1.5))
        elif key in ("rotation", "head_tracking"):
            setattr(self, key, bool(value))
        elif key == "gripper_mode":
            if value not in ("pinch", "grab"):
                return f"Unknown gripper mode {value!r}"
            self.gripper_mode = value
        elif key == "mapping":
            if value not in ("body", "relative"):
                return f"Unknown mapping {value!r}"
            self.mapping = value
        elif key == "view":
            if value not in ("camera", "3d"):
                return f"Unknown view {value!r}"
            self.view = value
        elif key == "size":
            self.size = float(np.clip(float(value), 1.0, 2.5))
        else:
            return f"Unknown option {key!r}"
        return None


def gripper_frame(jaw_rotation: np.ndarray) -> np.ndarray:
    """The gripper's right, up and back directions as the user sees them.

    Forward (the reverse of back) is the way the gripper points. Right is the
    robot's right, made square to forward. Up completes the frame, the same
    way Hand.frame does.
    """
    forward = jaw_rotation @ POINT_AXIS
    right = ROBOT_FRAME[:, 0] - np.dot(ROBOT_FRAME[:, 0], forward) * forward
    if np.linalg.norm(right) < 0.1:  # pointing sideways; use up to fix the frame instead
        up = ROBOT_FRAME[:, 1] - np.dot(ROBOT_FRAME[:, 1], forward) * forward
        up /= np.linalg.norm(up)
        right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    return np.column_stack([right, np.cross(right, forward), -forward])


def jaw_rotation(pointing: np.ndarray, closing: np.ndarray) -> np.ndarray:
    """The fixed jaw's rotation that points the gripper along `pointing`, with
    the jaws closing along `closing` (toward the fixed jaw). Both in the robot frame."""
    x = closing / np.linalg.norm(closing)  # CLOSE_AXIS is the jaw frame's +x
    y = -pointing / np.linalg.norm(pointing)  # POINT_AXIS is its -y
    x = x - np.dot(x, y) * y
    x /= np.linalg.norm(x)
    return np.column_stack([x, y, np.cross(x, y)])


def gripper_from_hand(hand: Hand, mode: str) -> float:
    if mode == "grab":
        value = (hand.openness - GRAB_CLOSED) / (GRAB_OPEN - GRAB_CLOSED)
    else:
        value = (hand.pinch - PINCH_CLOSED) / (PINCH_OPEN - PINCH_CLOSED)
    return float(np.clip(value, 0.0, 1.0) * 100.0)


def gripper_for_fingertips(hand: Hand, size: float) -> float:
    """The gripper value (0 to 100) that opens the drawn jaw tips, at the 3D
    view's size, as far apart as the thumb and index fingertips."""
    gap = max(hand.pinch - FINGERTIPS_TOUCH, 0.0) / size  # robot meters
    angles, gaps = zip(*JAW_TIP_GAP)
    return jaw_to_gripper(float(np.interp(gap, gaps, angles)))


def gripper_to_jaw(value: float) -> float:
    return JAW_RANGE[0] + value / 100.0 * (JAW_RANGE[1] - JAW_RANGE[0])


def jaw_to_gripper(angle: float) -> float:
    return float(np.clip((angle - JAW_RANGE[0]) / (JAW_RANGE[1] - JAW_RANGE[0]) * 100.0, 0.0, 100.0))


class ToggleGesture:
    """Detects the thumb-to-middle-finger hold that toggles engage."""

    def __init__(self):
        self.held_since = None
        self.latched = False

    def update(self, hand: Hand | None, t: float) -> bool:
        """Return True once when the gesture completes."""
        if hand is None or not hand.tracked:
            self.held_since = None
            return False
        touching = hand.middle_pinch < TOGGLE_TOUCH and hand.pinch > TOGGLE_INDEX_AWAY
        if self.latched:
            if hand.middle_pinch > TOGGLE_RELEASE:
                self.latched = False
            return False
        if not touching:
            self.held_since = None
            return False
        if self.held_since is None:
            self.held_since = t
        if t - self.held_since >= TOGGLE_HOLD:
            self.latched = True
            self.held_since = None
            return True
        return False


@dataclass
class ReachMap:
    """One arm's body mapping, from the range-of-motion scan.

    User positions are relative to the neck at engage, in robot-aligned axes
    (x: the user's right, y: forward, z: up), in meters. The robot positions
    are in the robot frame.
    """

    shoulder: np.ndarray  # the user's shoulder
    directions: np.ndarray  # (n, 3) unit directions the scan measured
    reach: np.ndarray  # (n,) farthest reach in each direction
    min_radius: float  # how close to the shoulder the hand came
    robot_shoulder: np.ndarray  # the robot arm's shoulder pitch joint
    alignment: np.ndarray  # turns the hand's frame into the gripper's rotation

    FIELDS = ("shoulder", "directions", "reach", "min_radius", "robot_shoulder", "alignment")

    def user_reach(self, direction: np.ndarray) -> float:
        """The user's reach in a direction, blended from the nearest measured ones."""
        cosines = self.directions @ direction
        weights = np.clip(cosines, 0.0, None) ** 8
        if weights.sum() < 1e-3:  # far from every measured direction, such as behind
            return float(self.reach[np.argmax(cosines)])
        return float(weights @ self.reach / weights.sum())

    def target(self, hand: np.ndarray) -> np.ndarray:
        offset = hand - self.shoulder
        radius = float(np.linalg.norm(offset))
        direction = offset / radius if radius > 1e-6 else np.array([0.0, 1.0, 0.0])
        reach = self.user_reach(direction)
        fraction = np.clip((radius - self.min_radius) / max(reach - self.min_radius, 0.05), 0.0, 1.05)
        return self.robot_shoulder + direction * (MIN_REACH + fraction * (REACH - MIN_REACH))

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.FIELDS}

    @classmethod
    def from_dict(cls, data: dict) -> "ReachMap":
        values = {k: np.array(data[k], dtype=np.float64) for k in cls.FIELDS}
        values["min_radius"] = float(values["min_radius"])
        return cls(**values)


class ArmController:
    def __init__(self, side: str, ik: TeleopArmIK, options: TeleopOptions, min_height):
        self.side = side
        self.ik = ik  # forward kinematics, and the home pose solve
        # The closed-form solver used every step (see teleop_ik.AnalyticArmIK).
        self.solver = AnalyticArmIK(ik.model, ARMS[side], ik.low, ik.high)
        self.options = options
        self.min_height = min_height  # function of (x, y) in the robot frame
        self.q = np.zeros(5)  # commanded arm angles
        self.gripper = 100.0  # commanded gripper, 0 closed to 100 open
        self.engaged = False
        self.tracked = False  # whether ARKit sees this hand now
        self.homing = False
        self.error = 0.0  # m, from where the hand asks the gripper to be
        self.limited = False
        self._position_filter = OneEuroFilter(min_cutoff=1.0, beta=6.0)
        self._rotation_filter = RotationFilter(min_cutoff=1.0, beta=1.0)
        self._gripper_filter = OneEuroFilter(min_cutoff=2.0, beta=0.05)
        # Lighter than the palm filter: replayed sessions put its delay at 17
        # ms, against 33 ms at (1.0, 6.0), for about 1 mm more shake.
        self._pinch_filter = OneEuroFilter(min_cutoff=2.0, beta=20.0)
        self._direction_filter = OneEuroFilter(min_cutoff=1.5, beta=2.0)
        # Which jaw the thumb drives (+1: the moving jaw), chosen at engage.
        self._thumb_sign = None
        self._needs_anchor = True
        self.reach_map: ReachMap | None = None
        self._soft_until = 0.0
        self.max_speed = MAX_JOINT_SPEED  # rad/s
        # Overlay mapping: the 3D view's placement (set by the controller)
        # and the gripper's rotation pointing straight ahead.
        self.placement: np.ndarray | None = None  # 4x4, robot frame to ARKit world, with scale
        self.forward_rotation: np.ndarray | None = None
        # Mac control: the grasp point target and tilt it moves, or None until
        # the Mac first moves this arm (then it starts from where the gripper is).
        self.manual: dict | None = None
        self.manual_active = False  # the Mac moved this arm on the last step

    def engage(self):
        self.engaged = True
        self.homing = False
        self._needs_anchor = True

    def disengage(self):
        self.engaged = False
        self.error = 0.0
        self.limited = False

    def _anchor(self, hand: Hand, head: np.ndarray, qpos: np.ndarray, t: float):
        """Take the hand's pose now and the gripper's pose now as the reference."""
        self._position_filter.reset()
        self._rotation_filter.reset()
        self._gripper_filter.reset()
        self._pinch_filter.reset()
        self._direction_filter.reset()
        self._thumb_sign = None
        self.hand_position0 = self._position_filter(hand.palm, t)
        self.hand_rotation0 = self._rotation_filter(hand.frame(self.side), t)
        self.grip_position0, self.grip_rotation0 = self.ik.forward(qpos, self.q)
        # Maps a direction in the app's world frame to the robot frame, for
        # positions: the user's right, up and forward become the robot's.
        self.to_robot = ROBOT_FRAME @ user_frame(head).T
        # For rotations: maps the hand's frame at engage onto the gripper's
        # frame at engage, so the hand's own axes line up with the gripper's.
        self.hand_to_gripper = gripper_frame(self.grip_rotation0) @ self.hand_rotation0.T
        # Body mapping measures hands from the neck, fixed at engage, so the
        # arms don't move when you nod or turn your head.
        self.neck = neck_pivot(head)
        self._soft_until = t + SOFT_START_SECONDS
        self._needs_anchor = False

    @property
    def body_mode(self) -> bool:
        return self.options.mapping == "body" and self.reach_map is not None

    @property
    def overlay_mode(self) -> bool:
        return self.options.mapping == "overlay" and self.placement is not None

    def _pick_thumb_jaw(self, qpos, pointing, across) -> float:
        """Choose which jaw the thumb drives, so the wrist roll starts near
        the middle of its range. The jaws look alike, and either choice
        grasps the same way; the wrong one put a palm-down hand 30 degrees
        from the roll joint's stop, so turning the palm hit it at once."""
        _, rotation = self.ik.forward(qpos, self.q)
        axis, current = rotation @ POINT_AXIS, rotation @ CLOSE_AXIS

        def roll_needed(sign):
            wanted = sign * across - np.dot(sign * across, axis) * axis
            angle = np.arctan2(np.dot(np.cross(current, wanted), axis), np.dot(current, wanted))
            return abs(self.q[4] + angle)

        return 1.0 if roll_needed(1.0) <= roll_needed(-1.0) else -1.0

    def restart_soft(self, t: float):
        """Move slowly for a moment, after the target jumps (a new placement)."""
        self._soft_until = t + SOFT_START_SECONDS

    def update(self, hand: Hand | None, head: np.ndarray, qpos: np.ndarray, t: float, dt: float):
        self.tracked = hand is not None and hand.tracked
        if self.homing:
            self._step_toward(self.home_q, dt)
            self.gripper = _approach(self.gripper, HOME_GRIPPER, MAX_GRIPPER_SPEED * dt)
            if np.allclose(self.q, self.home_q, atol=1e-3):
                self.homing = False
            return
        if not self.engaged:
            return
        if not self.tracked:
            # Hold still. When the hand comes back, start from where it is then.
            self._needs_anchor = True
            return
        if self._needs_anchor:
            self._anchor(hand, head, qpos, t)

        palm = self._position_filter(hand.palm, t)
        rotation = self._rotation_filter(hand.frame(self.side), t)
        speed = self.max_speed
        if self.overlay_mode:
            # The gripper's grasp point goes to the pinch point, and its jaws
            # close along the thumb-to-index line (the thumb is the moving jaw).
            robot_from_world = np.linalg.inv(self.placement)
            point, pointing, across = hand.pinch_pose()
            point = self._pinch_filter(point, t)
            # Point the gripper between the pinching fingers' direction and the
            # hand's own (wrist to middle knuckle): fingertip positions jitter,
            # and on their own they made the wrist swing.
            pointing = pointing - hand.frame(self.side)[:, 2]  # the frame's third column points back
            directions = self._direction_filter(np.concatenate([pointing / np.linalg.norm(pointing), across]), t)
            pointing, across = directions[:3], directions[3:]
            target = (robot_from_world @ np.append(point, 1.0))[:3]
            if self.options.rotation:
                world_from_robot = self.placement[:3, :3] / np.linalg.norm(self.placement[:3, 0])
                pointing_r, across_r = world_from_robot.T @ pointing, world_from_robot.T @ across
                if self._thumb_sign is None:
                    self._thumb_sign = self._pick_thumb_jaw(qpos, pointing_r, across_r)
                wanted_rotation = jaw_rotation(pointing_r, self._thumb_sign * across_r)
            else:
                wanted_rotation = None
            if t < self._soft_until:
                speed = SOFT_START_SPEED
        elif self.body_mode:
            target = self.reach_map.target(self.to_robot @ (palm - self.neck))
            wanted_rotation = (self.to_robot @ rotation) @ self.reach_map.alignment if self.options.rotation else None
            if t < self._soft_until:
                speed = SOFT_START_SPEED
        else:
            target = self.grip_position0 + self.options.scale * (self.to_robot @ (palm - self.hand_position0))
            if self.options.rotation:
                k = self.hand_to_gripper
                turn = k @ (rotation @ self.hand_rotation0.T) @ k.T
                wanted_rotation = turn @ self.grip_rotation0
            else:
                wanted_rotation = self.grip_rotation0
        target, clamped = self._keep_in_reach(target, qpos)
        point_dir = None if wanted_rotation is None else wanted_rotation @ POINT_AXIS
        close_dir = None if wanted_rotation is None else wanted_rotation @ CLOSE_AXIS
        floor = self.min_height(target[0], target[1])
        q_ik, out_of_reach = self.solver.solve(target, point_dir, close_dir, self.q,
                                               min_z=floor if floor > FLOOR_CLEARANCE else None)
        self.error = float(np.linalg.norm(self.ik.forward(qpos, q_ik)[0] - target))
        self.limited = clamped or out_of_reach or self.error > 0.01
        self._step_toward(q_ik, dt, speed)

        if self.overlay_mode and self.options.gripper_mode == "pinch":
            raw_gripper = gripper_for_fingertips(hand, self.options.size)
        else:
            raw_gripper = gripper_from_hand(hand, self.options.gripper_mode)
        wanted_gripper = self._gripper_filter(np.array([raw_gripper]), t)[0]
        self.gripper = _approach(self.gripper, wanted_gripper, MAX_GRIPPER_SPEED * dt)

    def _step_toward(self, q_target: np.ndarray, dt: float, speed: float | None = None):
        speed = min(speed or self.max_speed, self.max_speed)
        step = np.clip(q_target - self.q, -speed * dt, speed * dt)
        self.q = np.clip(self.q + step, self.ik.low, self.ik.high)

    def _keep_in_reach(self, target: np.ndarray, qpos: np.ndarray) -> tuple[np.ndarray, bool]:
        shoulder = self.ik.shoulder_position(qpos)
        clamped = False
        offset = target - shoulder
        distance = np.linalg.norm(offset)
        if distance > REACH:
            target = shoulder + offset * (REACH / distance)
            clamped = True
        elif distance < MIN_REACH:
            target = shoulder + offset * (MIN_REACH / max(distance, 1e-6))
            clamped = True
        floor = self.min_height(target[0], target[1])
        if target[2] < floor:
            target = np.array([target[0], target[1], floor])
            clamped = True
        return target, clamped


class HeadController:
    """Turns the robot's head to follow the user's head, while head tracking is on."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        ids = [model.joint(name).id for name in HEAD_JOINTS]
        self.low = model.jnt_range[ids, 0]
        self.high = model.jnt_range[ids, 1]
        self.q = np.zeros(2)
        self._reference = None
        # Find which way each joint turns the head camera, so turning your
        # head left turns the robot's head left, and looking up tilts it up.
        self.signs = self._joint_signs(model, data, ids)

    @staticmethod
    def _joint_signs(model, data, ids):
        camera = model.camera("head").id
        qpos_idx = [model.jnt_qposadr[i] for i in ids]

        def camera_forward(pan, tilt):
            data.qpos[:] = model.qpos0
            data.qpos[qpos_idx] = (pan, tilt)
            mujoco.mj_kinematics(model, data)
            mujoco.mj_camlight(model, data)
            return -data.cam_xmat[camera].reshape(3, 3)[:, 2]  # cameras look along -z

        # Robot frame: forward +y, left -x, up +z.
        left_turn = np.arctan2(-camera_forward(0.1, 0)[0], camera_forward(0.1, 0)[1])
        up_tilt = camera_forward(0, 0.1)[2] - camera_forward(0, 0)[2]
        return np.array([1.0 if left_turn > 0 else -1.0, 1.0 if up_tilt > 0 else -1.0])

    def nudge(self, rates: np.ndarray, dt: float):
        """Turn the head from the Mac: rates (-1 to 1) pan left and tilt up."""
        self._reference = None
        step = self.signs * np.clip(rates, -1.0, 1.0) * MANUAL_HEAD_SPEED * dt
        self.q = np.clip(self.q + step, self.low, self.high)

    def update(self, head: np.ndarray | None, enabled: bool, dt: float):
        if not enabled or head is None:
            self._reference = None
            return
        yaw, pitch = head_yaw_pitch(head)
        if self._reference is None:
            self._reference = (yaw, pitch, self.q.copy())
        yaw0, pitch0, q0 = self._reference
        dyaw = (yaw - yaw0 + np.pi) % (2 * np.pi) - np.pi
        target = q0 + self.signs * np.array([dyaw, pitch - pitch0])
        target = np.clip(target, self.low, self.high)
        self.q = self.q + np.clip(target - self.q, -MAX_HEAD_SPEED * dt, MAX_HEAD_SPEED * dt)


class TeleopController:
    def __init__(self, options: TeleopOptions | None = None, min_height=None,
                 calibration: dict | None = None, calibration_file=CALIBRATION_FILE,
                 max_joint_speed: float = MAX_JOINT_SPEED, lead: float = 0.0):
        """min_height(x, y) gives the lowest allowed gripper height at a point
        in the robot frame. By default it keeps the gripper off the floor.
        calibration is a saved range-of-motion scan (calibration.py); new
        scans are saved to calibration_file. lead (s) sends the arm joints
        ahead by their speed, to make up for the motors' delay (see LEAD_SPEED_CUTOFF)."""
        self.options = options or TeleopOptions()
        self.calibration_file = calibration_file
        self.lead = lead
        self._lead_speed = np.zeros(14)
        self._last_targets: np.ndarray | None = None
        self.calibration: RangeScan | None = None
        # The scan's targets and reach edge, for the app, while a scan runs.
        self.calibration_view: dict | None = None
        # The calibration step to show the user, or None.
        self.calibration_text: str | None = None
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self.qpos = self.model.qpos0.copy()  # the robot pose the IK works on
        self._qpos_idx = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in SIM_JOINTS])
        base_floor = min_height or (lambda x, y: FLOOR_CLEARANCE)
        (cx0, cx1), (cy0, cy1), cart_z = CART_KEEPOUT

        def floor(x, y):
            low = base_floor(x, y)
            return max(low, cart_z) if cx0 <= x <= cx1 and cy0 <= y <= cy1 else low
        self.arms = {
            side: ArmController(side, TeleopArmIK(self.model, ARMS[side]), self.options, floor) for side in SIDES
        }
        self.head = HeadController(self.model, self.data)
        self.toggles = {side: ToggleGesture() for side in SIDES}
        self.toasts: list[tuple[str, str]] = []  # (text, level), for the app
        self.base = (0.0, 0.0)  # x.vel (m/s), theta.vel (deg/s)
        self.min_height = floor
        self._compute_home()
        if calibration and "reach_map" in calibration:
            for side, data in calibration["reach_map"].items():
                self.arms[side].reach_map = ReachMap.from_dict(data)
            # Draw the 3D view at the size that makes the robot's reach match the user's.
            forward = np.array([0.0, 1.0, 0.0])
            user_reach = np.mean([arm.reach_map.user_reach(forward) for arm in self.arms.values()])
            self.options.size = float(np.clip(user_reach / REACH, 1.0, 2.5))
        for side, arm in self.arms.items():
            arm.forward_rotation = self.forward_rotation(side)
            arm.max_speed = max_joint_speed
        # The 3D view's placement: robot frame to ARKit world, with scale.
        self.placement: np.ndarray | None = None
        self._place_requested = False
        self._last_place = -math.inf
        self._now = 0.0  # the time of the last update; replays use the log's time, not the clock
        self._mapping_before_3d = self.options.mapping
        if calibration and "size" in calibration:
            self.options.size = float(np.clip(calibration["size"], 1.0, 2.5))
        self._fit = None  # {"started": t, "points": {side: [...]}, "head": head} while fitting size
        if self.options.view == "3d":
            self._enter_3d()

    def _compute_home(self):
        for side, arm in self.arms.items():
            q, _ = arm.ik.solve(
                self.qpos, np.array(HOME_TARGETS[side]), point_dir=HOME_POINT_DIR / np.linalg.norm(HOME_POINT_DIR),
                close_dir=np.array([1.0, 0.0, 0.0]), restarts=10, rng=np.random.default_rng(0),
            )
            # Turning the wrist half a turn keeps the jaws closing along the
            # same line. Pick the roll nearest the middle of its range, so
            # the hand can roll the gripper far both ways.
            rolls = [q[4] + k * np.pi for k in (-1, 0, 1) if arm.ik.low[4] <= q[4] + k * np.pi <= arm.ik.high[4]]
            q[4] = min(rolls, key=abs)
            arm.home_q = q
            # Restart poses for a stuck solver: home, reaching forward, reaching low.
            arm.ik.seeds = [q.copy(), np.array([0.0, 0.6, 0.6, 0.3, q[4]]), np.array([0.0, 1.2, 1.9, 0.8, q[4]])]

    def home_targets(self) -> np.ndarray:
        """The 14 joint targets of the home pose: arms in front, grippers part open, head level."""
        jaw = gripper_to_jaw(HOME_GRIPPER)
        return np.concatenate([self.arms["left"].home_q, [jaw], self.arms["right"].home_q, [jaw], [0.0, 0.0]])

    # State

    def sync(self, joints: np.ndarray):
        """Start from the robot's current 14 joint angles (sim radians)."""
        joints = np.asarray(joints, dtype=np.float64)
        for i, side in enumerate(SIDES):
            arm = self.arms[side]
            arm.q = joints[6 * i : 6 * i + 5].copy()
            arm.gripper = jaw_to_gripper(joints[6 * i + 5])
            arm.disengage()
        self.head.q = joints[12:14].copy()
        self._update_qpos()
        self._last_targets = None
        self._lead_speed[:] = 0.0

    def targets(self) -> np.ndarray:
        """The 14 joint targets to send to the robot now."""
        left, right = self.arms["left"], self.arms["right"]
        return np.concatenate([
            left.q, [gripper_to_jaw(left.gripper)], right.q, [gripper_to_jaw(right.gripper)], self.head.q,
        ])

    def _update_qpos(self):
        self.qpos[self._qpos_idx] = self.targets()

    # Commands from the app

    def handle_command(self, command: dict, hands: HandsFrame | None) -> str | None:
        """Apply an arm, option or base command. Returns the action name if the
        caller must handle it (reset_scene and the record_* actions)."""
        action = command.get("action")
        sides = SIDES if command.get("arm", "both") == "both" else (command.get("arm"),)
        if any(side not in SIDES for side in sides):
            self.toast(f"Unknown arm {command.get('arm')!r}", "warn")
            return None
        if action == "engage":
            for side in sides:
                self._engage(side, hands)
        elif action == "disengage":
            for side in sides:
                self.arms[side].disengage()
        elif action == "toggle_engage":
            for side in sides:
                if self.arms[side].engaged:
                    self.arms[side].disengage()
                else:
                    self._engage(side, hands)
        elif action == "stop":
            for arm in self.arms.values():
                arm.disengage()
                arm.homing = False
            self.base = (0.0, 0.0)
            if self.calibration is not None:
                self.calibration = self.calibration_text = self.calibration_view = None
                self.toast("Calibration stopped.")
        elif action == "calibrate":
            for arm in self.arms.values():
                arm.disengage()
            self.calibration = RangeScan()
        elif action == "home":
            engaged = [side for side, arm in self.arms.items() if arm.engaged]
            if engaged:
                self.toast("Disengage the arms before going home.", "warn")
            else:
                for arm in self.arms.values():
                    arm.homing = True
                self.head.q[:] = 0.0
        elif action == "place":
            # Holding the Digital Crown sent bursts of up to 9 at once; one is enough.
            if self._now - self._last_place > 1.0:
                self._place_requested = True
                self._last_place = self._now
        elif action == "fit_size":
            if self.options.view != "3d":
                self.toast("Fit size works in the 3D view.", "warn")
            else:
                for arm in self.arms.values():
                    arm.disengage()
                self._fit = {"started": None, "points": {side: [] for side in SIDES}, "head": None}
        elif action == "set" and command.get("key") == "view":
            value = command.get("value")
            if value == "3d" and self.options.view != "3d":
                self.options.view = "3d"
                self._enter_3d()
            elif value == "camera" and self.options.view != "camera":
                self.options.view = "camera"
                self.options.mapping = self._mapping_before_3d
                self.placement = None
                for arm in self.arms.values():
                    arm.disengage()
                    arm.placement = None
            elif value not in ("3d", "camera"):
                self.toast(f"Unknown view {value!r}", "warn")
        elif action == "set" and command.get("key") == "size":
            self.options.set("size", command.get("value"))
            self._place_requested = True
        elif action == "set":
            if command.get("key") == "mapping" and self.options.view == "3d":
                self.toast("The 3D view always uses overlay mapping. Switch to the camera view first.", "warn")
                return None
            if command.get("key") == "mapping" and command.get("value") == "body" \
                    and any(arm.reach_map is None for arm in self.arms.values()):
                self.toast("Body mapping needs the range scan first. Press Calibrate.", "warn")
                return None
            error = self.options.set(command.get("key"), command.get("value"))
            if error:
                self.toast(error, "warn")
            elif command.get("key") == "mapping":
                # The arms use the new mapping from their next engage.
                for arm in self.arms.values():
                    arm.disengage()
        else:
            return action
        return None

    def _engage(self, side: str, hands: HandsFrame | None):
        hand = hands.hand(side) if hands is not None else None
        if hand is None or not hand.tracked:
            self.toast(f"Can't see your {side} hand.", "warn")
            return
        self.arms[side].engage()

    def toast(self, text: str, level: str = "info"):
        self.toasts.append((text, level))

    # The control step

    def update(self, hands: HandsFrame | None, drive: tuple[float, float], t: float, dt: float,
               jog: dict | None = None) -> np.ndarray:
        """Advance one control step and return the 14 joint targets.

        jog is the Mac's keyboard or game controller input, if any (see
        _manual_arm): it moves the arm it names, unless that arm is engaged
        from the headset, and it can drive the base and turn the head."""
        self._now = t
        head = hands.head if hands is not None else None
        if self.options.view == "3d" and self._place_requested and head is not None \
                and not np.allclose(head, np.eye(4)):
            self.place(head, t)
        if self._fit is not None:
            self._update_fit(hands, t)
        if self.calibration is not None:
            self.calibration.update(hands, t)
            if self.calibration.done:
                self._finish_calibration()
            else:
                self.calibration_text = self.calibration.instruction()
                self.calibration_view = self.calibration.view()
        if hands is not None and self.options.gripper_mode == "pinch" and self.calibration is None:
            for side in SIDES:
                if self.toggles[side].update(hands.hand(side), t):
                    arm = self.arms[side]
                    if arm.engaged:
                        arm.disengage()
                        self.toast(f"{side.capitalize()} arm released.")
                    else:
                        arm.engage()
                        self.toast(f"{side.capitalize()} arm engaged.")
        for side, arm in self.arms.items():
            self._update_qpos()
            hand = hands.hand(side) if hands is not None else None
            arm.manual_active = False
            if jog is not None and jog.get("arm") == side and not arm.engaged and not arm.homing:
                self._manual_arm(arm, jog, dt)
            else:
                if arm.engaged or arm.homing:
                    arm.manual = None  # the headset or Home moved it; start again from where it ends up
                arm.update(hand, head if head is not None else np.eye(4), self.qpos, t, dt)
        self.head.update(head, self.options.head_tracking, dt)
        if jog is not None and any(jog.get("head", (0.0, 0.0))) and not self.options.head_tracking:
            self.head.nudge(np.asarray(jog["head"], dtype=float), dt)
        if jog is not None and any(jog.get("drive", (0.0, 0.0))):
            drive = tuple(float(np.clip(v, -1.0, 1.0)) for v in jog["drive"][:2])
        self.base = (drive[0] * MAX_BASE_SPEED, drive[1] * MAX_TURN_SPEED)
        self._update_qpos()
        return self._with_lead(self.targets(), dt)

    def _manual_arm(self, arm: ArmController, jog: dict, dt: float):
        """Move an arm from the Mac's keyboard or game controller.

        jog values run from -1 to 1: "move" moves the grasp point along the
        robot's right, forward and up; "pitch" tilts the gripper up; "roll"
        turns the wrist; "grip" opens the gripper (negative closes it). The
        same solver and limits as headset control apply: reach, the table,
        the arm's own body, joint speeds.
        """
        move = np.clip(np.asarray(jog.get("move", (0.0, 0.0, 0.0)), dtype=float)[:3], -1.0, 1.0)
        pitch, roll, grip = (float(np.clip(jog.get(key, 0.0), -1.0, 1.0)) for key in ("pitch", "roll", "grip"))
        if arm.manual is None:  # start from where the gripper is
            position, _ = arm.ik.forward(self.qpos, arm.q)
            arm.manual = {"target": position, "tilt": arm.solver.tilt_of(arm.q)}
        manual = arm.manual
        target, clamped = arm._keep_in_reach(manual["target"] + move * MANUAL_SPEED * dt, self.qpos)
        tilt = float(np.clip(manual["tilt"] + pitch * MANUAL_TURN_SPEED * dt, *MANUAL_TILT_RANGE))
        start = arm.q.copy()
        start[4] = np.clip(arm.q[4] + roll * MANUAL_TURN_SPEED * dt, arm.ik.low[4], arm.ik.high[4])
        offset = target[:2] - arm.solver.base
        heading = offset / np.linalg.norm(offset) if np.linalg.norm(offset) > 1e-6 else np.array([0.0, 1.0])
        point_dir = np.array([np.cos(tilt) * heading[0], np.cos(tilt) * heading[1], np.sin(tilt)])
        floor = self.min_height(target[0], target[1])
        q, out_of_reach = arm.solver.solve(target, point_dir, None, start,
                                           min_z=floor if floor > FLOOR_CLEARANCE else None)
        reached, _ = arm.ik.forward(self.qpos, q)
        arm.error = float(np.linalg.norm(reached - target))
        arm.limited = clamped or out_of_reach or arm.error > 0.01
        # Keep the target where the arm can be, so holding a key against an
        # edge doesn't wind the target up past it.
        manual["target"] = reached if arm.limited else target
        manual["tilt"] = arm.solver.tilt_of(q)
        arm._step_toward(q, dt)
        arm.gripper = float(np.clip(arm.gripper + grip * MANUAL_GRIP_SPEED * dt, 0.0, 100.0))
        arm.manual_active = True

    def _with_lead(self, targets: np.ndarray, dt: float) -> np.ndarray:
        """The targets to send: the arm joints moved ahead by lead times their
        smoothed speed, capped at MAX_LEAD. The 3D view's ghost shows the
        targets without it."""
        if self.lead <= 0.0 or dt <= 0.0:
            return targets
        if self._last_targets is not None:
            speed = (targets - self._last_targets) / dt
            a = dt / (dt + 1.0 / (2 * math.pi * LEAD_SPEED_CUTOFF))
            self._lead_speed += a * (speed - self._lead_speed)
        self._last_targets = targets.copy()
        sent = targets.copy()
        sent[ARM_JOINT_INDEXES] += np.clip(self.lead * self._lead_speed[ARM_JOINT_INDEXES], -MAX_LEAD, MAX_LEAD)
        return sent

    def _enter_3d(self):
        if self.options.mapping != "overlay":
            self._mapping_before_3d = self.options.mapping
        self.options.mapping = "overlay"
        self.placement = None
        self._place_requested = True
        for arm in self.arms.values():
            arm.disengage()

    def place(self, head: np.ndarray, t: float):
        """Put the robot's shoulders on the user's shoulders, facing where the user faces.

        Sets the placement: robot frame to ARKit world, scaled by options.size.
        """
        up = np.array([0.0, 1.0, 0.0])
        anchor = neck_pivot(head) - SHOULDER_DROP * up
        robot_shoulders = np.mean([arm.ik.shoulder_position(self.qpos) for arm in self.arms.values()], axis=0)
        rotation = user_frame(head) @ ROBOT_FRAME.T  # robot directions to ARKit directions
        placement = np.eye(4)
        placement[:3, :3] = self.options.size * rotation
        placement[:3, 3] = anchor - self.options.size * rotation @ robot_shoulders
        self.placement = placement
        for arm in self.arms.values():
            arm.placement = placement
            arm.restart_soft(t)
        self._place_requested = False

    def _update_fit(self, hands: HandsFrame | None, t: float):
        """Fit size: measure how far the hands reach, and size the drawn robot to match."""
        fit = self._fit
        if hands is None or np.allclose(hands.head, np.eye(4)):
            return
        if fit["started"] is None:
            fit["started"], fit["head"] = t, hands.head.copy()
            self.toast(f"Fit size: stretch both arms straight forward, toward the spheres, and hold for "
                       f"{FIT_SECONDS:.0f} seconds.")
        elapsed = t - fit["started"]
        if elapsed >= FIT_SECONDS - FIT_MEASURE:
            for side in SIDES:
                hand = hands.hand(side)
                if hand is not None and hand.tracked:
                    fit["points"][side].append(hand.pinch_pose()[0])
        # Spheres far ahead of each shoulder show where to reach.
        head = fit["head"]
        to_world = user_frame(head) @ ROBOT_FRAME.T
        anchor = neck_pivot(head) - SHOULDER_DROP * np.array([0.0, 1.0, 0.0])
        self.calibration_view = {
            "type": "calibration", "active": True, "text": "Stretch both arms straight forward.",
            "progress": round(min(1.0, elapsed / FIT_SECONDS), 3),
            "targets": {side: [round(float(v), 4) for v in anchor + to_world @ np.array([sign * 0.2, 0.9, 0.0])]
                        for side, sign in (("left", -1), ("right", 1))},
            "points": {side: [[round(float(v), 4) for v in p] for p in fit["points"][side][-30:]] for side in SIDES},
        }
        if elapsed < FIT_SECONDS:
            return
        self._fit = None
        self.calibration_view = None
        sizes = []
        for side in SIDES:
            if len(fit["points"][side]) >= 5:
                sizes.append(self._size_for_reach(head, side, np.median(fit["points"][side], axis=0)))
        if not sizes:
            self.toast("Fit size couldn't see your hands. Hold them out in front of you and try again.", "warn")
            return
        self.options.size = float(np.clip(np.mean(sizes), 1.0, 2.5))
        self._place_requested = True
        if self.calibration_file:
            save_calibration({**(load_calibration(self.calibration_file) or {}), "size": self.options.size},
                             self.calibration_file)
        self.toast(f"Robot size set to {self.options.size:.2f} times real, to match your reach.")

    def _size_for_reach(self, head: np.ndarray, side: str, pinch: np.ndarray) -> float:
        """The size at which the drawn arm, placed on the user, reaches exactly to `pinch` when straight.

        The drawn shoulder moves out with size (the robot's shoulders are 30
        cm apart), so solve |pinch - shoulder(size)| = size * reach by iterating.
        """
        to_world = user_frame(head) @ ROBOT_FRAME.T
        anchor = neck_pivot(head) - SHOULDER_DROP * np.array([0.0, 1.0, 0.0])
        arm = self.arms[side]
        middle = np.mean([a.ik.shoulder_position(self.qpos) for a in self.arms.values()], axis=0)
        offset = to_world @ (arm.ik.shoulder_position(self.qpos) - middle)
        size = DEFAULT_SIZE
        for _ in range(20):
            size = float(np.linalg.norm(pinch - anchor - size * offset)) / REACH
        return size

    def forward_rotation(self, side: str) -> np.ndarray:
        """The fixed jaw's rotation with the gripper pointing straight ahead at
        BODY_FORWARD_OFFSET from the shoulder, jaws closing side to side."""
        arm = self.arms[side]
        target = arm.ik.shoulder_position(self.qpos) + BODY_FORWARD_OFFSET
        q, _ = arm.ik.solve(self.qpos, target, point_dir=np.array([0.0, 1.0, 0.0]),
                            close_dir=np.array([1.0, 0.0, 0.0]), restarts=10, rng=np.random.default_rng(0))
        return arm.ik.forward(self.qpos, q)[1]

    def _finish_calibration(self):
        result = self.calibration.result()
        self.calibration = self.calibration_text = self.calibration_view = None
        if result is None:
            self.toast("The scan didn't measure enough directions. Keep your hands in view of the headset "
                       "and try again.", "warn")
            return
        maps = {}
        for side, scan in result.items():
            maps[side] = ReachMap(
                shoulder=scan["shoulder"], directions=scan["directions"], reach=scan["reach"],
                min_radius=scan["min_radius"],
                robot_shoulder=self.arms[side].ik.shoulder_position(self.qpos),
                alignment=scan["forward_frame"].T @ self.forward_rotation(side),
            )
            self.arms[side].reach_map = maps[side]
        forward = np.array([0.0, 1.0, 0.0])
        user_forward = np.mean([m.user_reach(forward) - m.min_radius for m in maps.values()])
        self.options.mapping = "body"
        self.options.scale = float(np.clip((REACH - MIN_REACH) / user_forward, 0.3, 1.5))
        if self.calibration_file:
            save_calibration({**(load_calibration(self.calibration_file) or {}), "scale": self.options.scale,
                              "reach_map": {s: m.to_dict() for s, m in maps.items()}}, self.calibration_file)
        reaches = ", ".join(f"{side} {m.user_reach(forward) * 100:.0f} cm" for side, m in maps.items())
        self.toast(f"Calibrated. Your forward reach: {reaches}. Body mapping is on: hands close to your "
                   f"shoulders fold the robot's arms, full reach extends them. Engage to start.")

    def status(self) -> dict:
        return {
            "arms": {
                side: {
                    "engaged": arm.engaged,
                    "tracked": arm.tracked,
                    "gripper": round(arm.gripper, 1),
                    "error_mm": round(arm.error * 1000, 1),
                    "limited": arm.limited,
                    "manual": arm.manual_active,
                }
                for side, arm in self.arms.items()
            },
            "options": asdict(self.options),
        }


def _approach(value: float, target: float, max_step: float) -> float:
    return value + float(np.clip(target - value, -max_step, max_step))
