"""Range-of-motion scan: measure how far the user can reach in every direction.

The Vision Pro only tracks hands it can see, roughly in front of the user,
so the scan works there. Each hand gets a target sphere to reach for, one
direction after another (forward, up, down, out to the side, across the
body, and close in). Each target sits about 10 cm beyond the farthest the
hand has reached that way, so the user keeps reaching until they can't. A
direction is done when the reach stops growing. The app draws the targets
and the outer edge of the reach as it grows.

The result, per arm, is a table of the farthest reach in each direction,
measured from an estimate of the shoulder, plus how close the hand comes in.
retarget.ReachMap turns that into the body mapping: the direction of the
hand from the shoulder sets the direction of the gripper from the robot's
shoulder, and how far out the hand is, as a fraction of the reach that way,
sets how far out the gripper is. Hands pulled in to the shoulders fold the
robot arms; full reach extends them.

Positions here are relative to the user's neck when the scan started, in
robot-aligned axes: x to the user's right, y forward, z up, in meters.
"""

import json
import math
import time
from pathlib import Path

import numpy as np

from xlerobot_rl.model import WORKSPACE
from xlerobot_rl.vr.hands import HandsFrame, neck_pivot, user_frame

CALIBRATION_FILE = WORKSPACE / "vr_calibration.json"
SIDES = ("left", "right")

# The shoulder, estimated from the neck: about 18 cm to the side and 5 cm
# down. The reach table is measured from this same point, so an error here
# mostly cancels out.
SHOULDER_OFFSET = {"left": np.array([-0.18, 0.0, -0.05]), "right": np.array([0.18, 0.0, -0.05])}

# Directions to reach, for the right arm (x right, y forward, z up). The
# left arm uses the mirror image. All lie in front, where the headset sees hands.
REACH_DIRECTIONS = (
    ("forward", (0.0, 1.0, 0.0)),
    ("forward and up", (0.0, 0.71, 0.71)),
    ("forward and down", (0.0, 0.71, -0.71)),
    ("forward and out", (0.71, 0.71, 0.0)),
    ("across your body", (-0.45, 0.89, 0.0)),
    ("out and up", (0.5, 0.5, 0.71)),
    ("out and down", (0.5, 0.5, -0.71)),
    ("out to the side", (0.94, 0.34, 0.0)),
)
CLOSE_TARGET = np.array([0.0, 0.18, -0.03])  # from the shoulder: hand pulled in close

TARGET_AHEAD = 0.10  # m beyond the farthest reach so far
FIRST_TARGET = 0.45  # m from the shoulder, before any reach is measured
CONE = math.radians(30)  # the hand counts toward a direction within this angle
SETTLE = 1.5  # s without 1 cm of progress ends a direction
MIN_REACH_TO_SETTLE = 0.25  # m; don't end a direction before the hand gets this far
TIMEOUT = 8.0  # s per direction, for directions the user can't reach or the headset can't see
CLOSE_DISTANCE = 0.07  # m from the close target counts as there
CLOSE_HOLD = 0.6  # s
MAX_POINTS = 120  # edge points per hand sent to the app


def directions_for(side: str) -> list[tuple[str, np.ndarray]]:
    mirror = np.array([-1.0, 1.0, 1.0]) if side == "left" else np.ones(3)
    return [(name, np.array(d) / np.linalg.norm(d) * mirror) for name, d in REACH_DIRECTIONS]


class ArmScan:
    """One arm's progress through the scan."""

    def __init__(self, side: str):
        self.side = side
        self.shoulder = SHOULDER_OFFSET[side]
        self.directions = directions_for(side)
        self.index = 0  # into directions; len(directions) means the close step
        self.best = 0.0
        self.best_time = None
        self.started = None
        self.close_since = None
        self.reach = []  # (unit direction, farthest reach) per finished direction
        self.edge = []  # all points that set a new farthest reach
        self.min_radius = None
        self.forward_frame = None  # hand frame at the farthest forward reach
        self.done = False

    @property
    def step_name(self) -> str:
        if self.done:
            return "done"
        if self.index < len(self.directions):
            return self.directions[self.index][0]
        return "close"

    def target(self) -> np.ndarray | None:
        if self.done:
            return None
        if self.index < len(self.directions):
            direction = self.directions[self.index][1]
            return self.shoulder + direction * max(FIRST_TARGET, self.best + TARGET_AHEAD)
        return self.shoulder + CLOSE_TARGET * np.array([-1.0 if self.side == "left" else 1.0, 1.0, 1.0])

    def update(self, hand: np.ndarray | None, frame: np.ndarray | None, t: float):
        """hand: the palm, relative to the neck in robot-aligned axes (or None)."""
        if self.done:
            return
        if self.started is None:
            self.started = self.best_time = t
        if hand is not None:
            offset = hand - self.shoulder
            radius = float(np.linalg.norm(offset))
            if self.min_radius is None or radius < self.min_radius:
                self.min_radius = radius
        if self.index < len(self.directions):
            direction = self.directions[self.index][1]
            if hand is not None and radius > 0.05:
                angle = math.acos(np.clip(np.dot(offset / radius, direction), -1, 1))
                along = float(np.dot(offset, direction))
                if angle < CONE and along > self.best + 0.01:
                    self.best, self.best_time = along, t
                    self.edge.append(hand.copy())
                    if self.index == 0 and frame is not None:
                        self.forward_frame = frame
            settled = self.best >= MIN_REACH_TO_SETTLE and t - self.best_time > SETTLE
            if settled or t - self.started > TIMEOUT:
                if self.best >= MIN_REACH_TO_SETTLE:
                    self.reach.append((direction, self.best))
                self.index += 1
                self.best, self.started, self.best_time = 0.0, t, t
        else:
            near = hand is not None and np.linalg.norm(hand - self.target()) < CLOSE_DISTANCE
            if near:
                self.close_since = self.close_since or t
            else:
                self.close_since = None
            if (self.close_since is not None and t - self.close_since > CLOSE_HOLD) or t - self.started > TIMEOUT:
                self.done = True

    @property
    def progress(self) -> float:
        return 1.0 if self.done else self.index / (len(self.directions) + 1)


class RangeScan:
    def __init__(self):
        self.head = None  # the head pose when the scan started
        self.neck = None
        self.to_robot = None  # ARKit world directions to robot-aligned axes
        self.arms = {side: ArmScan(side) for side in SIDES}

    @property
    def done(self) -> bool:
        return all(arm.done for arm in self.arms.values())

    def update(self, hands: HandsFrame | None, t: float):
        if hands is None:
            return
        if self.head is None:
            if np.allclose(hands.head, np.eye(4)):
                return  # wait for a real head pose
            from xlerobot_rl.vr.retarget import ROBOT_FRAME  # here, to avoid an import loop

            self.head = hands.head.copy()
            self.neck = neck_pivot(self.head)
            self.to_robot = ROBOT_FRAME @ user_frame(self.head).T
        for side, arm in self.arms.items():
            hand = hands.hand(side)
            if hand is not None and hand.tracked:
                arm.update(self.to_robot @ (hand.palm - self.neck), self.to_robot @ hand.frame(side), t)
            else:
                arm.update(None, None, t)

    def to_world(self, point: np.ndarray) -> list[float]:
        """A robot-aligned, neck-relative point back in ARKit world coordinates, for the app."""
        return [round(float(v), 4) for v in self.neck + self.to_robot.T @ point]

    def instruction(self) -> str:
        if self.head is None:
            return "Calibrating: hold your hands in front of you so the headset can see them."
        steps = {arm.step_name for arm in self.arms.values() if not arm.done}
        if not steps:
            return "Calibration done."
        if steps == {"close"}:
            return "Range scan: pull both hands in close to your shoulders and touch the spheres."
        names = " / ".join(sorted(steps - {"close"}))
        done = min(arm.index for arm in self.arms.values()) + 1
        return f"Range scan ({done} of {len(REACH_DIRECTIONS) + 1}): reach each hand {names}, as far as you can, toward its sphere."

    def view(self) -> dict:
        """The calibration message for the app: targets and reach edge, in world coordinates."""
        message = {"type": "calibration", "active": True, "text": self.instruction(),
                   "progress": round(min(arm.progress for arm in self.arms.values()), 3),
                   "targets": {}, "points": {}}
        if self.head is None:
            return message
        for side, arm in self.arms.items():
            target = arm.target()
            message["targets"][side] = None if target is None else self.to_world(target)
            edge = arm.edge[-MAX_POINTS:]
            message["points"][side] = [self.to_world(p) for p in edge]
        return message

    def result(self) -> dict | None:
        """Per arm: shoulder, reach table, closest radius and forward hand frame. None if unusable."""
        result = {}
        for side, arm in self.arms.items():
            if len(arm.reach) < 3 or arm.forward_frame is None:
                return None
            result[side] = {
                "shoulder": arm.shoulder,
                "directions": np.array([d for d, _ in arm.reach]),
                "reach": np.array([r for _, r in arm.reach]),
                "min_radius": float(min(arm.min_radius or 0.15, 0.6 * min(r for _, r in arm.reach))),
                "forward_frame": arm.forward_frame,
            }
        return result


def save_calibration(data: dict, path: Path = CALIBRATION_FILE):
    def plain(value):
        if isinstance(value, np.ndarray):
            return np.round(value, 5).tolist()
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        if isinstance(value, float):
            return round(value, 5)
        return value

    path.write_text(json.dumps({**plain(data), "date": time.strftime("%Y-%m-%d %H:%M")}, indent=2))


def load_calibration(path: Path | None = CALIBRATION_FILE) -> dict | None:
    if path is None:
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None
