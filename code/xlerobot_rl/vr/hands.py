"""Read the app's hands messages into hand poses and gesture measurements.

Positions are in the app's ARKit world frame: meters, y up, and -z forward
when the immersive space opened.
"""

from dataclasses import dataclass

import numpy as np

from xlerobot_rl.vr.protocol import JOINT, ProtocolError, matrix_from_list

FINGERS = ("index", "middle", "ring", "little")
_TIPS = [JOINT[f"{f}FingerTip"] for f in FINGERS]
_KNUCKLES = [JOINT[f"{f}FingerKnuckle"] for f in FINGERS]


@dataclass
class Hand:
    tracked: bool
    wrist: np.ndarray  # 4x4, origin from wrist joint
    joints: np.ndarray  # (27, 3) world positions

    @property
    def rotation(self) -> np.ndarray:
        return self.wrist[:3, :3]

    @property
    def palm(self) -> np.ndarray:
        """The middle of the palm: halfway between the wrist and the knuckles.

        This point barely moves when the fingers open and close, so pinching
        doesn't move the robot's gripper.
        """
        return 0.5 * (self.joints[JOINT["wrist"]] + self.joints[_KNUCKLES].mean(axis=0))

    def frame(self, side: str) -> np.ndarray:
        """The hand's right, up and back directions, as the columns of a rotation matrix.

        Back is the reverse of forward, which runs from the wrist to the
        middle knuckle. Right points to the user's right when the palm faces
        down, for either hand. Up comes out of the back of the hand. (Right,
        up, back makes a right-handed frame, like ARKit's x, y and z.) Built
        from joint positions, so it doesn't depend on how ARKit orients its
        joint frames.
        """
        j = self.joints
        forward = j[JOINT["middleFingerKnuckle"]] - j[JOINT["wrist"]]
        forward /= np.linalg.norm(forward)
        across = j[JOINT["littleFingerKnuckle"]] - j[JOINT["indexFingerKnuckle"]]
        right = across if side == "right" else -across
        right = right - np.dot(right, forward) * forward
        right /= np.linalg.norm(right)
        return np.column_stack([right, np.cross(right, forward), -forward])

    def pinch_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The pinch point and the pinch's two directions, for a two-jaw gripper.

        Returns the point between the thumb tip and index fingertip, the
        direction the pinching fingers point (from the middle of their bases
        to the middle of their tips), and the direction from the thumb to
        the index finger, square to the first. As in MIT's VisionProTeleop
        and Open-TeleVision, the gripper's jaws then close along the line
        between your thumb and index finger.
        """
        j = self.joints
        tips = 0.5 * (j[JOINT["thumbTip"]] + j[JOINT["indexFingerTip"]])
        bases = 0.5 * (j[JOINT["thumbIntermediateBase"]] + j[JOINT["indexFingerIntermediateBase"]])
        pointing = tips - bases
        pointing /= np.linalg.norm(pointing)
        across = j[JOINT["indexFingerIntermediateBase"]] - j[JOINT["thumbIntermediateBase"]]
        across = across - np.dot(across, pointing) * pointing
        across /= np.linalg.norm(across)
        return tips, pointing, across

    def distance(self, a: str, b: str) -> float:
        return float(np.linalg.norm(self.joints[JOINT[a]] - self.joints[JOINT[b]]))

    @property
    def pinch(self) -> float:
        """Thumb tip to index fingertip, in meters."""
        return self.distance("thumbTip", "indexFingerTip")

    @property
    def middle_pinch(self) -> float:
        """Thumb tip to middle fingertip, in meters."""
        return self.distance("thumbTip", "middleFingerTip")

    @property
    def openness(self) -> float:
        """How far the fingertips reach from the wrist, compared with the knuckles.

        About 1.8 for a flat open hand and below 1.0 for a fist. Dividing by
        the knuckle distance makes it the same for small and large hands.
        """
        wrist = self.joints[JOINT["wrist"]]
        tips = np.linalg.norm(self.joints[_TIPS] - wrist, axis=1).mean()
        knuckles = np.linalg.norm(self.joints[_KNUCKLES] - wrist, axis=1).mean()
        return float(tips / max(knuckles, 1e-6))


@dataclass
class HandsFrame:
    seq: int
    t: float  # the app's clock
    head: np.ndarray  # 4x4, origin from device
    left: Hand | None
    right: Hand | None

    def hand(self, side: str) -> Hand | None:
        return self.left if side == "left" else self.right


def parse_hand(data) -> Hand | None:
    if data is None:
        return None
    joints = np.asarray(data["joints"], dtype=np.float64)
    if joints.shape != (81,):
        raise ProtocolError(f"a hand needs 81 joint numbers, got {joints.shape}")
    return Hand(tracked=bool(data["tracked"]), wrist=matrix_from_list(data["wrist"]), joints=joints.reshape(27, 3))


def parse_hands(message: dict) -> HandsFrame:
    return HandsFrame(
        seq=int(message.get("seq", 0)),
        t=float(message.get("t", 0.0)),
        head=matrix_from_list(message["head"]),
        left=parse_hand(message.get("left")),
        right=parse_hand(message.get("right")),
    )


def head_yaw_pitch(head: np.ndarray) -> tuple[float, float]:
    """The head's yaw (positive = turned left) and pitch (positive = looking up), in radians."""
    forward = -head[:3, 2]
    yaw = float(np.arctan2(-forward[0], -forward[2]))
    pitch = float(np.arcsin(np.clip(forward[1], -1.0, 1.0)))
    return yaw, pitch


def user_frame(head: np.ndarray) -> np.ndarray:
    """The user's right, up and back directions, as the columns of a rotation matrix.

    Forward (the reverse of back) is where the head faces, made level. Up is
    ARKit's +y.
    """
    up = np.array([0.0, 1.0, 0.0])
    forward = -head[:3, 2].copy()
    forward[1] = 0.0
    norm = np.linalg.norm(forward)
    forward = forward / norm if norm > 1e-3 else np.array([0.0, 0.0, -1.0])
    right = np.cross(forward, up)
    return np.column_stack([right, up, -forward])


# Where the neck pivots, in the headset's own frame (x right, y up, z back):
# about 10 cm below and 10 cm behind the headset. Turning or nodding the head
# barely moves this point, unlike the headset itself.
NECK_OFFSET = np.array([0.0, -0.10, 0.10])


def neck_pivot(head: np.ndarray) -> np.ndarray:
    """An estimate of the base of the user's neck, in ARKit world coordinates."""
    return head[:3, 3] + head[:3, :3] @ NECK_OFFSET
