"""Make hands messages from simple hand poses, for tests and the fake headset.

The skeleton is a simplified hand: finger lengths, a thumb that moves toward
the index fingertip to pinch, and fingers that curl toward the palm to make
a fist. It is good enough to drive every gesture the bridge detects.
"""

import numpy as np

from xlerobot_rl.vr.protocol import JOINT, matrix_to_list

# A hand at rest, palm down and fingers forward, in the hand's own frame:
# x along the fingers, y toward the thumb, z out of the back of the hand.
_KNUCKLES = {
    "index": (0.090, 0.025, 0.0),
    "middle": (0.095, 0.005, 0.0),
    "ring": (0.090, -0.015, 0.0),
    "little": (0.080, -0.033, 0.0),
}
_METACARPAL_FRACTION = 0.3  # how far along wrist-to-knuckle the metacarpal joint sits
_FINGER_LENGTH = {"index": 0.075, "middle": 0.082, "ring": 0.077, "little": 0.062}
_THUMB_KNUCKLE = np.array([0.030, 0.035, -0.010])
_THUMB_OPEN_TIP = np.array([0.080, 0.075, -0.020])
_CURL_FIST = 2.9  # radians the fingertips turn in a fist

# A right hand, palm down, fingers pointing forward (-z in ARKit), thumb to
# the left (-x). The columns are the hand frame's axes in ARKit coordinates.
PALM_DOWN = np.column_stack([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def hand_joints(pinch: float = 0.09, closure: float = 0.0, middle_touch: bool = False,
                side: str = "right") -> np.ndarray:
    """The 27 joint positions in the hand's own frame.

    pinch: thumb tip to index fingertip (m). closure: 0 for an open hand, 1
    for a fist. middle_touch: the middle fingertip touches the thumb tip (the
    engage toggle gesture). A left hand is the mirror image of a right hand.
    """
    joints = np.zeros((27, 3))
    curl = closure * _CURL_FIST
    for finger, knuckle in _KNUCKLES.items():
        knuckle = np.array(knuckle)
        length = _FINGER_LENGTH[finger]
        bend = np.array([np.cos(curl), 0.0, -np.sin(curl)])
        mid_bend = np.array([np.cos(curl / 2), 0.0, -np.sin(curl / 2)])
        prefix = f"{finger}Finger"
        joints[JOINT[f"{prefix}Metacarpal"]] = _METACARPAL_FRACTION * knuckle
        joints[JOINT[f"{prefix}Knuckle"]] = knuckle
        joints[JOINT[f"{prefix}IntermediateBase"]] = knuckle + 0.45 * length * mid_bend
        joints[JOINT[f"{prefix}IntermediateTip"]] = knuckle + 0.45 * length * mid_bend + 0.3 * length * bend
        joints[JOINT[f"{prefix}Tip"]] = knuckle + 0.45 * length * mid_bend + 0.55 * length * bend

    index_tip = joints[JOINT["indexFingerTip"]]
    toward_thumb = _THUMB_OPEN_TIP - index_tip
    toward_thumb /= np.linalg.norm(toward_thumb)
    thumb_tip = index_tip + pinch * toward_thumb
    joints[JOINT["thumbKnuckle"]] = _THUMB_KNUCKLE
    joints[JOINT["thumbIntermediateBase"]] = _THUMB_KNUCKLE + 0.35 * (thumb_tip - _THUMB_KNUCKLE)
    joints[JOINT["thumbIntermediateTip"]] = _THUMB_KNUCKLE + 0.7 * (thumb_tip - _THUMB_KNUCKLE)
    joints[JOINT["thumbTip"]] = thumb_tip
    if middle_touch:
        joints[JOINT["middleFingerTip"]] = thumb_tip + np.array([0.004, -0.004, 0.0])
    joints[JOINT["forearmWrist"]] = (-0.02, 0.0, 0.0)
    joints[JOINT["forearmArm"]] = (-0.20, 0.0, 0.0)
    if side == "left":
        joints[:, 1] *= -1
    return joints


def palm_offset(side: str = "right") -> np.ndarray:
    """Where Hand.palm sits in the hand's own frame."""
    joints = hand_joints(side=side)
    knuckles = joints[[JOINT[f"{f}FingerKnuckle"] for f in _KNUCKLES]]
    return 0.5 * (joints[JOINT["wrist"]] + knuckles.mean(axis=0))


def hand_message(palm: np.ndarray, rotation: np.ndarray = PALM_DOWN, side: str = "right",
                 tracked: bool = True, **shape) -> dict:
    """One hand's part of a hands message, with its palm at `palm` (ARKit world)."""
    rotation = np.asarray(rotation, dtype=np.float64)
    wrist_position = np.asarray(palm, dtype=np.float64) - rotation @ palm_offset(side)
    joints = hand_joints(side=side, **shape) @ rotation.T + wrist_position
    wrist = np.eye(4)
    wrist[:3, :3] = rotation
    wrist[:3, 3] = wrist_position
    return {
        "tracked": tracked,
        "wrist": matrix_to_list(wrist),
        "joints": [round(float(v), 4) for v in joints.reshape(-1)],
    }


def head_matrix(position=(0.0, 1.2, 0.0), yaw: float = 0.0, pitch: float = 0.0) -> np.ndarray:
    """A head pose. Positive yaw turns left; positive pitch looks up."""
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    yaw_m = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    pitch_m = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    head = np.eye(4)
    head[:3, :3] = yaw_m @ pitch_m
    head[:3, 3] = position
    return head


def rotation_about(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * k + (1 - c) * (k @ k)


def hands_message(seq: int, t: float, head: np.ndarray, left: dict | None, right: dict | None) -> dict:
    return {"type": "hands", "seq": seq, "t": round(t, 4), "head": matrix_to_list(head), "left": left, "right": right}
