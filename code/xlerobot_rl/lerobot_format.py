"""Convert between the simulator and the real XLeRobot's LeRobot format.

LeRobot's `xlerobot` robot reports observations and takes actions as 17
values, in this order:

    left arm (6): shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
    right arm (6): the same joints
    head (2): head_motor_1, head_motor_2
    base (3): x.vel and y.vel in m/s, theta.vel in degrees per second

With use_degrees=True on the real robot, arm and head joints are in degrees
and each gripper goes from 0 (closed) to 100 (open). Sim datasets use the same
names, order and units.

Joint conventions

The sim and the real robot measure some joints from different zero points.
The "xlerobot" convention converts sim angles to the real robot's, so sim
data and policies match real ones:

    shoulder_lift: real = 90 - sim (degrees)
    elbow_flex:    real = sim - 90
    wrist_flex:    real = sim

These come from XLeRobot's own arm kinematics (xlerobot_model.SO101Robot),
which its real-robot control scripts use. Driving the sim arm with that
kinematics through this conversion puts the wrist within 0.1 mm of the
target. The wrist_flex rule comes from how those scripts keep the gripper
level. Shoulder pan, wrist roll, the head and the grippers use the same zero
and direction as the sim. Every joint was checked against the real XLeRobot
0.4.0 with the mirror tool on 2026-12-03, after calibrating at the pose these
rules imply (upper arm up, forearm forward, wrist straight).

The "sim" convention uses sim angles in degrees with no change. The first
lift dataset (xlerobot_sim_lift_cube) and the policy act_lift_v1 use it.
"""

import json
from pathlib import Path

import numpy as np

from xlerobot_rl.model import ARMS, HEAD_JOINTS, JAW_RANGE

FEATURE_NAMES = [
    *(f"left_arm_{j}.pos" for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")),
    *(f"right_arm_{j}.pos" for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")),
    "head_motor_1.pos",
    "head_motor_2.pos",
    "x.vel",
    "y.vel",
    "theta.vel",
]

# Sim joint names for the first 14 values. The grippers are listed by their
# jaw joints. (The repo model names the robot's left arm "_R".)
SIM_JOINTS = [
    *ARMS["left"].joints, ARMS["left"].gripper,
    *ARMS["right"].joints, ARMS["right"].gripper,
    *HEAD_JOINTS,
]
GRIPPER_INDICES = (5, 11)

# For each convention: a sign and an offset (degrees) per joint, for the 14
# joint values, so that real = sign * degrees(sim) + offset. The grippers
# ignore these and use JAW_RANGE instead.
_ARM_SIGNS = [1, -1, 1, 1, 1, 1]  # pan, lift, elbow, wrist flex, wrist roll, gripper
_ARM_OFFSETS = [0, 90, -90, 0, 0, 0]
CONVENTIONS = {
    "sim": (np.ones(14), np.zeros(14)),
    "xlerobot": (np.array(_ARM_SIGNS * 2 + [1, 1], dtype=float), np.array(_ARM_OFFSETS * 2 + [0, 0], dtype=float)),
}
DEFAULT_CONVENTION = "xlerobot"

# A dataset records its convention in this file in its root folder.
CONVENTION_FILE = "xlerobot_sim.json"


def sim_to_real_units(sim_values: np.ndarray, convention: str = DEFAULT_CONVENTION) -> np.ndarray:
    """Convert 14 sim joint values (radians) to real units (degrees, gripper 0 to 100)."""
    signs, offsets = CONVENTIONS[convention]
    real = signs * np.degrees(sim_values) + offsets
    for i in GRIPPER_INDICES:
        real[i] = 100 * (sim_values[i] - JAW_RANGE[0]) / (JAW_RANGE[1] - JAW_RANGE[0])
    return real


def real_to_sim_units(real_values: np.ndarray, convention: str = DEFAULT_CONVENTION) -> np.ndarray:
    """Convert 14 joint values in real units back to sim radians."""
    signs, offsets = CONVENTIONS[convention]
    sim = np.radians((real_values - offsets) / signs)
    for i in GRIPPER_INDICES:
        sim[i] = JAW_RANGE[0] + real_values[i] / 100 * (JAW_RANGE[1] - JAW_RANGE[0])
    return sim


def save_convention(dataset_root: Path, convention: str) -> None:
    (Path(dataset_root) / CONVENTION_FILE).write_text(json.dumps({"joint_convention": convention}))


def load_convention(dataset_root: Path) -> str:
    """Return a dataset's convention. Datasets without the file use "sim"."""
    path = Path(dataset_root) / CONVENTION_FILE
    return json.loads(path.read_text())["joint_convention"] if path.exists() else "sim"


class LeRobotFormat:
    """Read the sim's state, and build or apply 17-value LeRobot vectors."""

    def __init__(self, model, convention: str = DEFAULT_CONVENTION):
        if convention not in CONVENTIONS:
            raise ValueError(f"convention must be one of {list(CONVENTIONS)}, not {convention!r}")
        self.convention = convention
        self.qpos_idx = np.array([model.jnt_qposadr[model.joint(n).id] for n in SIM_JOINTS])
        self.act_idx = np.array([
            next(a for a in range(model.nu) if model.actuator_trnid[a, 0] == model.joint(n).id)
            for n in SIM_JOINTS
        ])

    def state(self, data) -> np.ndarray:
        """The observation.state vector: joint positions now, and a still base."""
        joints = sim_to_real_units(data.qpos[self.qpos_idx], self.convention)
        return np.concatenate([joints, np.zeros(3)]).astype(np.float32)

    def action(self, data) -> np.ndarray:
        """The action vector: the joint motor targets now, and a still base."""
        joints = sim_to_real_units(data.ctrl[self.act_idx], self.convention)
        return np.concatenate([joints, np.zeros(3)]).astype(np.float32)

    def left_arm_command(self, action: np.ndarray) -> np.ndarray:
        """The left arm's 5 joint targets and jaw target, in sim radians, from an action."""
        return real_to_sim_units(np.asarray(action[:14], dtype=np.float64), self.convention)[:6]

    def set_other_targets(self, data, action: np.ndarray) -> None:
        """Set the right arm's and head's motor targets from an action.

        The tasks only drive the left arm. This writes the other 8 joint
        targets straight to the motors. A reset sets them back to 0.
        """
        targets = real_to_sim_units(np.asarray(action[:14], dtype=np.float64), self.convention)
        data.ctrl[self.act_idx[6:]] = targets[6:]
