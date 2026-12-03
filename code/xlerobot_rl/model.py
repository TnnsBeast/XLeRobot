"""Build the XLeRobot MuJoCo model for RL.

This loads the repo's MuJoCo model (simulation/mujoco/scene.xml) and adds what
RL tasks need. It doesn't change the repo files. It adds:

- A grasp point (a MuJoCo "site") between the jaw tips of each gripper.
- Position motors for the two head joints. The repo model has none, so the
  head falls forward under gravity. The real robot has two head motors.
- A head camera, and a front camera that looks back at the robot.
- A target marker that tasks can move. It is a mocap body with no collision.
- Optionally, a table in front of the cart and a cube.

It also fixes two problems in the repo model's arms:

- The repo defines joint armature and friction in a default class
  ("so_arm100") that the arm joints don't use, so the joints get none.
  Armature is the extra inertia a servo's gearbox adds. Without it, the light
  wrist and jaw links make the simulation unstable when a motor target jumps.
  This module applies the values the repo intended, and the jaw's range.
- The repo lets each arm motor push with 35 Nm. The real STS3215 servo gives
  about 3 Nm, so this module limits the arm motors to ARM_MAX_TORQUE.

A note on names: the repo model names the robot's left arm "_R" and the right
arm "_L". The ARMS table below uses the robot's own left and right.
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


def _workspace() -> Path:
    """The workspace folder: repos, datasets, checkpoints and the Python environments.

    This code lives in ~/Developer/XLeRobot/code (in git) and is linked into the
    workspace as workspace.nosync/code, so the folder comes from the running Python
    environment (workspace.nosync/.venv) rather than from this file's real location.
    XLEROBOT_WORKSPACE overrides both.
    """
    if os.environ.get("XLEROBOT_WORKSPACE"):
        return Path(os.environ["XLEROBOT_WORKSPACE"])
    for candidate in (Path(sys.prefix).parent, Path(__file__).absolute().parents[2]):
        if (candidate / "repos" / "XLeRobot").is_dir():
            return candidate
    return Path(__file__).absolute().parents[2]


WORKSPACE = _workspace()
SCENE_XML = WORKSPACE / "repos" / "XLeRobot" / "simulation" / "mujoco" / "scene.xml"


@dataclass(frozen=True)
class ArmNames:
    joints: tuple[str, ...]  # rotation, pitch, elbow, wrist pitch, wrist roll
    gripper: str  # the jaw joint
    shoulder_body: str  # the first body of the arm
    fixed_jaw_body: str
    moving_jaw_body: str
    grasp_site: str  # added by this module


ARMS = {
    "left": ArmNames(
        joints=("Rotation_R", "Pitch_R", "Elbow_R", "Wrist_Pitch_R", "Wrist_Roll_R"),
        gripper="Jaw_R",
        shoulder_body="Rotation_Pitch_R",
        fixed_jaw_body="Fixed_Jaw_2",
        moving_jaw_body="Moving_Jaw_2",
        grasp_site="left_grasp",
    ),
    "right": ArmNames(
        joints=("Rotation_L", "Pitch_L", "Elbow_L", "Wrist_Pitch_L", "Wrist_Roll_L"),
        gripper="Jaw_L",
        shoulder_body="Rotation_Pitch",
        fixed_jaw_body="Fixed_Jaw",
        moving_jaw_body="Moving_Jaw",
        grasp_site="right_grasp",
    ),
}

CHASSIS_BODY = "chassis"
TARGET_BODY = "target"
CUBE_BODY = "cube"
TABLE_GEOM = "table"
HEAD_JOINTS = ("head_pan_joint", "head_tilt_joint")

# A table in front of the cart, and a cube that tasks can place on it.
TABLE_TOP_Z = 0.74
TABLE_CENTER = (0.0, 0.40, TABLE_TOP_Z - 0.02)
TABLE_HALF_SIZE = (0.45, 0.2, 0.02)
CUBE_HALF_SIZE = 0.015
CUBE_MASS = 0.05

# Arm joint settings from the repo's "so_arm100" default class, which its arm
# joints don't use (see the module docstring).
ARM_ARMATURE = 0.1
ARM_FRICTIONLOSS = 0.1
JAW_RANGE = (-0.2, 2.0)
# The jaw gets less armature than the other joints. With 0.1, the jaw hits an
# object hard, bounces back open, and recovers slowly with its low torque
# limit, so a grasped cube can slip out. Nobody has measured either value on
# the real servo.
JAW_ARMATURE = 0.01
# The most torque an arm motor can apply (Nm). The real STS3215 gives about 3 Nm.
ARM_MAX_TORQUE = 3.5
# The gripper motor's limit is lower. LeRobot also lowers the real SO-101
# gripper's torque limit, so the servo doesn't overheat while it holds
# something. A full-strength squeeze also pushes the jaws deep into a light
# object in simulation.
GRIPPER_MAX_TORQUE = 1.0

# Contact settings for the jaws and the cube. MuJoCo's defaults are soft, so
# the jaws sink into a light cube and squeeze it out sideways. These values
# make the contacts much harder. The repo defines similar settings in a
# "finger_collision" default class that its finger geoms don't use.
GRIP_SOLREF = (0.004, 1.0)
GRIP_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)

# The grasp point in the fixed-jaw body frame (-y points out of the gripper,
# and the jaws close along x). The finger pads overlap about 0.09 m from the
# wrist roll joint, and the fingertips reach 0.106 m. The fixed jaw's inner
# face is at x = +0.008, and the moving jaw opens toward -x. The grasp point
# sits at x = -0.010, so a 3 cm cube centered on it clears the fixed jaw by
# 3 mm as the gripper comes down.
GRASP_OFFSET = (-0.010, -0.09, 0.0)

# Camera positions and the points they look at, in world coordinates with the
# robot at rest. The robot faces +y, and its left is -x.
CAMERAS = {
    # name: (body it is fixed to, eye, look-at point, vertical field of view)
    "head": ("head_tilt_link", (0.0, -0.03, 1.15), (0.0, 0.45, 0.70), 70.0),
    "front": ("chassis", (0.45, 0.95, 1.15), (-0.08, 0.30, 0.80), 55.0),
}

# Wrist cameras, given in the fixed-jaw body frame. Each sits 6 cm below the
# fixed jaw, near the wrist, where common SO-101 wrist camera mounts put it,
# and looks just past the fingertips. A grasped cube sits in the middle of
# the image.
WRIST_CAMERAS = {
    f"{side}_wrist": (arm.fixed_jaw_body, (0.06, -0.01, 0.0), (-0.01, -0.12, 0.0), 75.0)
    for side, arm in ARMS.items()
}


def build_spec(table: bool = False, cube: bool = False) -> mujoco.MjSpec:
    """Load the repo model and add sites, head motors, target and cameras.

    With table=True, add a table in front of the cart. With cube=True, add a
    cube with a free joint, so tasks can place it anywhere.
    """
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))

    for arm in ARMS.values():
        for name in arm.joints + (arm.gripper,):
            joint = spec.joint(name)
            joint.armature = ARM_ARMATURE
            joint.frictionloss = ARM_FRICTIONLOSS
            spec.actuator(name).forcerange = [-ARM_MAX_TORQUE, ARM_MAX_TORQUE]
        spec.joint(arm.gripper).range = JAW_RANGE
        spec.joint(arm.gripper).armature = JAW_ARMATURE
        spec.actuator(arm.gripper).forcerange = [-GRIPPER_MAX_TORQUE, GRIPPER_MAX_TORQUE]
        for body in (arm.fixed_jaw_body, arm.moving_jaw_body):
            for geom in spec.body(body).geoms:
                geom.solref = GRIP_SOLREF
                geom.solimp = GRIP_SOLIMP
    for arm in ARMS.values():
        spec.body(arm.fixed_jaw_body).add_site(
            name=arm.grasp_site,
            pos=GRASP_OFFSET,
            size=[0.006, 0, 0],
            rgba=[1, 0.2, 0.2, 1],
            group=3,  # hidden in renders unless site group 3 is turned on
        )

    for joint in HEAD_JOINTS:
        spec.joint(joint).armature = ARM_ARMATURE
        actuator = spec.add_actuator(
            name=joint.removesuffix("_joint"),
            target=joint,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        actuator.set_to_position(kp=50, dampratio=1)
        actuator.forcerange = [-ARM_MAX_TORQUE, ARM_MAX_TORQUE]
        actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE

    target = spec.worldbody.add_body(name=TARGET_BODY, mocap=True, pos=[0, 0.5, 0.9])
    target.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.015, 0, 0],
        rgba=[0.1, 0.9, 0.2, 0.6],
        contype=0,
        conaffinity=0,
    )

    if table:
        spec.worldbody.add_geom(
            name=TABLE_GEOM,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=TABLE_CENTER,
            size=TABLE_HALF_SIZE,
            rgba=[0.65, 0.5, 0.35, 1],
        )
    if cube:
        body = spec.worldbody.add_body(name=CUBE_BODY, pos=[0, 0.4, TABLE_TOP_Z + CUBE_HALF_SIZE])
        body.add_freejoint(name="cube_joint")
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[CUBE_HALF_SIZE] * 3,
            mass=CUBE_MASS,
            rgba=[0.85, 0.15, 0.15, 1],
            # condim 4 adds friction against twisting, which keeps a pinched
            # cube from spinning out of the gripper.
            condim=4,
            friction=[1.5, 0.02, 0.001],
            solref=GRIP_SOLREF,
            solimp=GRIP_SOLIMP,
        )

    _add_cameras(spec)
    return spec


def use_detailed_jaws(spec: mujoco.MjSpec) -> None:
    """Draw the jaws with the repo's detailed meshes instead of its crude collision shapes.

    The repo model draws each jaw with the simple convex pieces it uses for
    collisions (12 to 24 triangles), which look like flat wedges. Its assets
    also include the detailed jaw meshes (3,000 to 5,000 triangles each),
    in the same frames. This hides the crude pieces (they still collide) and
    adds the detailed meshes, which don't collide.

    The RL tasks don't use this, so camera images match the datasets and
    policies trained before.
    """
    for mesh in ("Fixed_Jaw", "Fixed_Jaw_Motor", "Moving_Jaw"):
        spec.add_mesh(name=f"visual_{mesh}", file=f"{mesh}.stl")
    for arm in ARMS.values():
        for body_name, meshes, rgba in (
            (arm.fixed_jaw_body, ("Fixed_Jaw", "Fixed_Jaw_Motor"), [0.3, 0.3, 0.3, 1]),
            (arm.moving_jaw_body, ("Moving_Jaw",), [0.12, 0.12, 0.12, 1]),
        ):
            body = spec.body(body_name)
            for geom in body.geoms:
                geom.group = 3
                geom.rgba = [geom.rgba[0], geom.rgba[1], geom.rgba[2], 0.0]
            for mesh in meshes:
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"visual_{mesh}", rgba=rgba,
                              contype=0, conaffinity=0, group=0, mass=0)


def build_model(table: bool = False, cube: bool = False) -> mujoco.MjModel:
    return build_spec(table=table, cube=cube).compile()


def _add_cameras(spec: mujoco.MjSpec) -> None:
    # Camera poses are easiest to give in world coordinates. To fix a camera to
    # a body, convert its pose to that body's frame, using the body's pose
    # with the robot at rest.
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)

    cameras = dict(CAMERAS)
    for name, (body_name, eye, look_at, fovy) in WRIST_CAMERAS.items():
        # Convert the wrist cameras from body coordinates to world coordinates.
        body = model.body(body_name).id
        pos, rot = data.xpos[body], data.xmat[body].reshape(3, 3)
        cameras[name] = (body_name, pos + rot @ eye, pos + rot @ look_at, fovy)

    for name, (body_name, eye, look_at, fovy) in cameras.items():
        body = model.body(body_name).id
        body_pos = data.xpos[body]
        body_rot = data.xmat[body].reshape(3, 3)

        cam_rot = _look_at_rotation(np.array(eye), np.array(look_at))
        local_rot = body_rot.T @ cam_rot
        local_quat = np.zeros(4)
        mujoco.mju_mat2Quat(local_quat, local_rot.flatten())

        spec.body(body_name).add_camera(
            name=name,
            pos=body_rot.T @ (np.array(eye) - body_pos),
            quat=local_quat,
            fovy=fovy,
        )


def _look_at_rotation(eye: np.ndarray, look_at: np.ndarray) -> np.ndarray:
    """Return a camera rotation matrix that looks from eye toward look_at.

    A MuJoCo camera looks along its -z axis, with +y up in the image.
    """
    forward = look_at - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return np.column_stack([right, up, -forward])
