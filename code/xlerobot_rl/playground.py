"""A free-play simulated world for teleop: the XLeRobot at a table with things to handle.

Unlike the RL tasks, nothing here ends an episode or scores anything. Both
arms, both grippers and the head follow their motor targets, and the base
drives at the speeds it gets. Scenes:

    tidy   four colored cubes and a can on the table, and a bin to put them in
    towel  a small cloth on the table, to practice folding
    empty  just the table

The cloth uses MuJoCo's flex simulation. Simulated jaws can't pinch a thin
cloth off a table the way real ones do, so the towel scene helps: when a
gripper closes within 2.5 cm of the cloth, the nearest cloth point sticks to
that gripper until it opens again. That's fine for practicing the motions
of folding, but real fabric slides and crumples differently, so don't train
policies on it.

Example:

    world = Playground("tidy")
    world.set_targets(world.home)        # 14 joint targets, sim radians
    world.step()                         # one control step
    image = world.render("head")
"""

import math

import mujoco
import numpy as np

from xlerobot_rl.lerobot_format import SIM_JOINTS
from xlerobot_rl.model import (
    ARMS,
    CUBE_HALF_SIZE,
    CUBE_MASS,
    GRIP_SOLIMP,
    GRIP_SOLREF,
    JAW_RANGE,
    TABLE_CENTER,
    TABLE_HALF_SIZE,
    TABLE_TOP_Z,
    build_spec,
    use_detailed_jaws,
)

SCENES = ("tidy", "towel", "empty")
DEFAULT_CAMERAS = {"head": (640, 480), "left_wrist": (320, 240), "right_wrist": (320, 240)}

# The base actuators in the repo model are velocity motors with kv=10. The
# cart weighs about 136 kg in the model, so they would take seconds to reach
# a speed. This value makes the base respond in about 0.05 s.
BASE_KV = 3000.0
# While stopped, the base's speed command is this gain times how far it has
# moved from where it stopped (1/s), so it springs back instead of drifting.
BASE_HOLD_GAIN = 30.0
# Freeing a stuck arm: when any of its joints is this far from its target
# (rad) for this long (s), it stops colliding until all are within UNSTICK_DONE.
UNSTICK_GAP = 0.6
UNSTICK_AFTER = 0.3
UNSTICK_DONE = 0.15
BASE_JOINTS = ("slide_joint_x", "slide_joint_y", "hinge_joint_z")
BASE_ACTUATORS = ("slider_actuator_x", "slider_actuator_y", "hinge_actuator_z")
WHEEL_JOINTS = (
    "ST3215_Servo_Motor-v1-2_Hub---Servo",
    "ST3215_Servo_Motor-v1-1_Hub-2---Servo",
    "ST3215_Servo_Motor-v1_Revolute-40",
)

CUBE_COLORS = {
    "red": (0.85, 0.15, 0.15, 1),
    "green": (0.2, 0.7, 0.25, 1),
    "blue": (0.15, 0.35, 0.85, 1),
    "yellow": (0.95, 0.8, 0.15, 1),
}
CAN_RADIUS, CAN_HALF_HEIGHT = 0.02, 0.035
BIN_CENTER = (0.0, 0.50)
BIN_HALF_SIZE = (0.08, 0.06)  # inside, x and y
BIN_WALL = (0.004, 0.025)  # half thickness, half height

# Where the tidy scene scatters objects: within both arms' reach on the
# table, away from the bin.
SCATTER_X = (-0.26, 0.26)
SCATTER_Y = (0.27, 0.44)
MIN_GAP = 0.06

# 10 x 10 vertices keeps the cloth at about 8 ms per control step on an
# M5 Max. 13 x 13 took 15 ms, too slow to render three cameras at 30 fps too.
TOWEL_COUNT = 10  # cloth vertices along each side
TOWEL_SPACING = 0.026  # m between vertices, so the cloth is about 23 cm square
TOWEL_CENTER = (0.0, 0.38)
# Cloth grasp help: a gripper that closes past CLOTH_CLOSE (0 to 100) within
# CLOTH_REACH of the cloth holds the nearest cloth point until it opens past
# CLOTH_OPEN.
CLOTH_REACH = 0.025
CLOTH_CLOSE, CLOTH_OPEN = 25.0, 45.0


# Arm motor stiffness. The repo's motors (kp 50) took 0.17 s to cover 63% of
# a step, which made the drawn arm trail the hand in the 3D view; 300 takes
# about 0.06 s, closer to a real STS3215 servo under LeRobot's settings.
MOTOR_KP = 300.0


class Playground:
    def __init__(self, scene: str = "tidy", fps: int = 30, cameras: dict | None = None, seed: int | None = None,
                 motor_kp: float = MOTOR_KP):
        if scene not in SCENES:
            raise ValueError(f"scene must be one of {SCENES}, not {scene!r}")
        self.scene = scene
        self.fps = fps
        self.cameras = dict(cameras or DEFAULT_CAMERAS)
        spec = build_spec(table=True)
        use_detailed_jaws(spec)
        _style(spec)
        # Cancel gravity on the arms, as a real servo's position loop holds a
        # pose without sagging. Without it the arm hung about 7 mm below its
        # target, which the 3D view shows 1.6 times larger.
        for arm in ARMS.values():
            for body in _subtree_bodies(spec.body(arm.shoulder_body)):
                body.gravcomp = 1.0
        self.objects = _add_scene_objects(spec, scene)
        self.model = spec.compile()
        m = self.model

        # Fit a whole number of physics steps into each control step.
        substeps = math.ceil(1.0 / (fps * m.opt.timestep) - 1e-9)
        m.opt.timestep = 1.0 / (fps * substeps)
        self.frame_skip = substeps

        self.data = mujoco.MjData(m)
        self.qpos_idx = np.array([m.jnt_qposadr[m.joint(n).id] for n in SIM_JOINTS])
        self.act_idx = np.array([
            next(a for a in range(m.nu) if m.actuator_trnid[a, 0] == m.joint(n).id) for n in SIM_JOINTS
        ])
        for a in self.act_idx:  # stiffer arm, jaw and head motors, still critically damped
            old_kp, old_kv = m.actuator_gainprm[a, 0], -m.actuator_biasprm[a, 2]
            m.actuator_gainprm[a, 0] = motor_kp
            m.actuator_biasprm[a, 1] = -motor_kp
            m.actuator_biasprm[a, 2] = -old_kv * math.sqrt(motor_kp / old_kp)
        self.base_qpos_idx = np.array([m.jnt_qposadr[m.joint(n).id] for n in BASE_JOINTS])
        self.base_act_idx = np.array([m.actuator(n).id for n in BASE_ACTUATORS])
        m.actuator_gainprm[self.base_act_idx, 0] = BASE_KV
        m.actuator_biasprm[self.base_act_idx, 2] = -BASE_KV
        self.chassis_id = m.body("chassis").id
        # The base slides on joints, so the wheels don't need to touch the
        # floor. Their contacts would only drag against the motion.
        wheel_bodies = {m.jnt_bodyid[m.joint(n).id] for n in WHEEL_JOINTS}
        for g in range(m.ngeom):
            body = m.geom_bodyid[g]
            while body > 0 and body not in wheel_bodies:
                body = m.body_parentid[body]
            if body in wheel_bodies:
                m.geom_contype[g] = m.geom_conaffinity[g] = 0

        self._renderers = {}
        largest = max(self.cameras.values(), key=lambda size: size[0] * size[1])
        for width, height in set(self.cameras.values()):
            renderer = mujoco.Renderer(m, height, width)
            if (width, height) != largest:
                # Shadows and reflections take extra render passes. Skip them
                # on the small wrist views to keep up 30 frames a second.
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            self._renderers[(width, height)] = renderer
        self.rng = np.random.default_rng(seed)
        self._base_hold = None
        # For freeing stuck arms: each arm's joints (not the jaw), motors and geoms.
        self._arm_collision = {}
        for side, arm in ARMS.items():
            joints = [m.joint(n).id for n in arm.joints]
            bodies = {m.body(arm.shoulder_body).id}
            for b in range(m.nbody):
                if m.body_parentid[b] in bodies:
                    bodies.add(b)
            geoms = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies])
            self._arm_collision[side] = {
                "qpos": np.array([m.jnt_qposadr[j] for j in joints]),
                "act": np.array([next(a for a in range(m.nu) if m.actuator_trnid[a, 0] == j) for j in joints]),
                "geoms": geoms, "contype": m.geom_contype[geoms].copy(),
                "conaffinity": m.geom_conaffinity[geoms].copy(), "free": False, "since": None,
            }
        self._cloth = None
        if scene == "towel":
            self._cloth = {
                "bodies": m.flex_vertbodyid.copy(),
                "constraints": {side: m.equality(f"{side}_cloth_grip").id for side in ARMS},
                "sites": {side: m.site(arm.grasp_site).id for side, arm in ARMS.items()},
                "jaws": {side: m.body(arm.fixed_jaw_body).id for side, arm in ARMS.items()},
                "jaw_actuators": {side: m.actuator(arm.gripper).id for side, arm in ARMS.items()},
                "was_open": {side: True for side in ARMS},
            }
        self.home = self._home_pose()
        self.reset()

    # Control

    def reset(self):
        """Put the robot at home and the objects in new random places."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self._base_hold = None
        d.qpos[self.qpos_idx] = self.home
        d.ctrl[self.act_idx] = self.home
        self._place_objects()
        mujoco.mj_forward(m, d)
        for _ in range(round(0.3 / m.opt.timestep)):  # let the objects settle
            self.set_base_speed(0.0, 0.0)
            mujoco.mj_step(m, d)

    def set_targets(self, joints: np.ndarray):
        """Set the 14 joint targets (sim radians, in SIM_JOINTS order)."""
        self.data.ctrl[self.act_idx] = joints

    @property
    def motor_lag(self) -> float:
        """How far the arm motors trail a target moving at a steady speed (s):
        their damping over their stiffness, averaged over the arm joints."""
        m = self.model
        arm = [a for a, name in zip(self.act_idx, SIM_JOINTS) if "Jaw" not in name and "head" not in name]
        return float(np.mean([-m.actuator_biasprm[a, 2] / m.actuator_gainprm[a, 0] for a in arm]))

    def set_base_speed(self, forward: float, turn: float):
        """Drive the base: forward in m/s, turn in rad/s (positive turns left).

        At zero speed the base holds its place: its motors steer back to
        where it stopped. Holding zero speed alone let the arms push the
        cart away whenever a gripper pressed on the table.
        """
        q = self.data.qpos[self.base_qpos_idx]
        if forward == 0.0 and turn == 0.0:
            if self._base_hold is None:
                self._base_hold = q.copy()
            self.data.ctrl[self.base_act_idx] = BASE_HOLD_GAIN * (self._base_hold - q)
            return
        self._base_hold = None
        heading = q[2]
        # The base's slide joints don't turn with it: x is the robot's
        # starting forward direction and y its starting left.
        self.data.ctrl[self.base_act_idx] = (forward * math.cos(heading), forward * math.sin(heading), turn)

    def step(self, frames: int = 1):
        """Advance the simulation by `frames` control steps (1 / fps each)."""
        for _ in range(frames):
            self._step_once()

    def _step_once(self):
        self._unstick_arms()
        if self._base_hold is not None:  # keep holding between speed commands
            self.data.ctrl[self.base_act_idx] = BASE_HOLD_GAIN * (self._base_hold - self.data.qpos[self.base_qpos_idx])
        if self._cloth is not None:
            self._help_cloth_grasp()
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)

    def _unstick_arms(self):
        """Free an arm that is caught on something, such as under the table's edge.

        If an arm's joints stay far from their targets for a moment, it stops
        colliding until it is back near them. In a live session an arm caught
        under the tabletop stayed there for half a minute, far from the hand.
        The real robot can't do this; in the simulator a stuck arm only spoils
        practice.
        """
        d = self.data
        for side, arm in self._arm_collision.items():
            gap = np.abs(d.qpos[arm["qpos"]] - d.ctrl[arm["act"]]).max()
            if arm["free"]:
                if gap < UNSTICK_DONE:
                    self.model.geom_contype[arm["geoms"]] = arm["contype"]
                    self.model.geom_conaffinity[arm["geoms"]] = arm["conaffinity"]
                    arm["free"], arm["since"] = False, None
            elif gap > UNSTICK_GAP:
                arm["since"] = arm["since"] if arm["since"] is not None else d.time
                if d.time - arm["since"] > UNSTICK_AFTER:
                    self.model.geom_contype[arm["geoms"]] = 0
                    self.model.geom_conaffinity[arm["geoms"]] = 0
                    arm["free"] = True
            else:
                arm["since"] = None

    def _help_cloth_grasp(self):
        """Stick the cloth to a gripper that closes on it; let go when it opens."""
        m, d, cloth = self.model, self.data, self._cloth
        for side, eq in cloth["constraints"].items():
            opening = (d.ctrl[cloth["jaw_actuators"][side]] - JAW_RANGE[0]) / (JAW_RANGE[1] - JAW_RANGE[0]) * 100
            if d.eq_active[eq]:
                if opening > CLOTH_OPEN:
                    d.eq_active[eq] = 0
            elif cloth["was_open"][side] and opening < CLOTH_CLOSE:
                site = d.site_xpos[cloth["sites"][side]]
                points = d.xpos[cloth["bodies"]]
                distances = np.linalg.norm(points - site, axis=1)
                nearest = int(np.argmin(distances))
                if distances[nearest] < CLOTH_REACH:
                    jaw = cloth["jaws"][side]
                    m.eq_obj2id[eq] = cloth["bodies"][nearest]
                    # The anchor: the cloth point, in the jaw's frame and in its own.
                    m.eq_data[eq, 0:3] = d.xmat[jaw].reshape(3, 3).T @ (points[nearest] - d.xpos[jaw])
                    m.eq_data[eq, 3:6] = 0.0
                    d.eq_active[eq] = 1
            cloth["was_open"][side] = opening >= CLOTH_CLOSE

    # Reading

    def joint_positions(self) -> np.ndarray:
        return self.data.qpos[self.qpos_idx].copy()

    def joint_targets(self) -> np.ndarray:
        return self.data.ctrl[self.act_idx].copy()

    def render(self, camera: str) -> np.ndarray:
        renderer = self._renderers[self.cameras[camera]]
        renderer.update_scene(self.data, camera=camera)
        return renderer.render()

    def min_height(self, x: float, y: float) -> float:
        """The lowest safe gripper height at a point in the robot's frame.

        The robot frame has the robot at the origin facing +y, which matches
        the world frame until the base moves.
        """
        heading = self.data.qpos[self.base_qpos_idx[2]]
        base = self.data.xpos[self.chassis_id]
        c, s = math.cos(heading), math.sin(heading)
        wx = base[0] + c * x - s * y
        wy = base[1] + s * x + c * y
        cx, cy, _ = TABLE_CENTER
        near_edge, far_edge = cy - TABLE_HALF_SIZE[1], cy + TABLE_HALF_SIZE[1]
        # The table's height applies from the robot to the table's far edge,
        # not just over the table: in the gap in front of its near edge a
        # gripper could dip below table height and then catch under the
        # tabletop when moved forward, as happened in a live session.
        if abs(wx - cx) < TABLE_HALF_SIZE[0] + 0.03 and near_edge - 0.4 < wy < far_edge + 0.03:
            # The fingertips reach 1.6 cm past the grasp point; keep them just off the table.
            return TABLE_TOP_Z + 0.017
        return 0.03

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()

    # Setup

    def _home_pose(self) -> np.ndarray:
        from xlerobot_rl.vr.retarget import TeleopController  # here, to avoid an import loop

        return TeleopController().home_targets()

    def _place_objects(self):
        d = self.data
        if self.scene == "tidy":
            spots = []
            while len(spots) < len(self.objects):
                spot = self.rng.uniform((SCATTER_X[0], SCATTER_Y[0]), (SCATTER_X[1], SCATTER_Y[1]))
                if abs(spot[0]) < 0.05:
                    continue  # keep the middle clear, in front of the bin
                if all(np.linalg.norm(spot - other) > MIN_GAP for other in spots):
                    spots.append(spot)
            for (name, half_height), (x, y) in zip(self.objects, spots):
                adr = self.model.jnt_qposadr[self.model.body(name).jntadr[0]]
                yaw = self.rng.uniform(-np.pi, np.pi)
                d.qpos[adr : adr + 7] = (x, y, TABLE_TOP_Z + half_height + 0.001,
                                         math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))


def _subtree_bodies(body):
    yield body
    for child in body.bodies:
        yield from _subtree_bodies(child)


def _style(spec: mujoco.MjSpec):
    """A warmer room than the repo's dark grid: a wooden floor, soft lights and shadows."""
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
    spec.visual.quality.shadowsize = 2048
    # Room for a larger outside view, such as the demo video's simulator view.
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.geom("table").rgba = [0.5, 0.36, 0.24, 1]
    # The repo draws the cart as a see-through blue box. Draw it as a light
    # gray cart top, like the real IKEA cart.
    for geom in spec.body("chassis").geoms:
        if geom.type == mujoco.mjtGeom.mjGEOM_BOX:
            geom.rgba = [0.32, 0.33, 0.35, 1]
    # Hide the RL tasks' goal marker.
    for geom in spec.body("target").geoms:
        geom.rgba = [0, 0, 0, 0]
    floor_texture = spec.add_texture(
        name="floor_boards", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.55, 0.42, 0.3], rgb2=[0.5, 0.38, 0.27], width=512, height=512,
    )
    spec.add_material(name="floor_boards", texrepeat=[8, 8], reflectance=0.05).textures[
        mujoco.mjtTextureRole.mjTEXROLE_RGB] = floor_texture.name
    spec.geom("floor").material = "floor_boards"
    # The repo's two lights are bright enough to wash light colors out to white.
    for light in spec.lights:
        light.diffuse = [0.4, 0.4, 0.4]
        light.specular = [0.1, 0.1, 0.1]
        light.castshadow = False  # one shadow-casting light is enough, and each costs a render pass
    spec.worldbody.add_light(pos=[0.6, -0.4, 2.2], dir=[-0.3, 0.4, -1], diffuse=[0.25, 0.25, 0.25],
                             specular=[0.05, 0.05, 0.05], castshadow=True)
    # Walls, so the head camera doesn't look into a void.
    wall_color = [0.86, 0.84, 0.8, 1]
    for name, pos, size in (
        ("wall_front", [0, 1.6, 1.2], [3, 0.02, 1.2]),
        ("wall_left", [-1.8, 0.2, 1.2], [0.02, 3, 1.2]),
        ("wall_right", [1.8, 0.2, 1.2], [0.02, 3, 1.2]),
    ):
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=wall_color,
                                contype=0, conaffinity=0)


def _add_scene_objects(spec: mujoco.MjSpec, scene: str) -> list[tuple[str, float]]:
    """Add the scene's objects. Returns (body name, half height) for each loose object."""
    objects = []
    if scene == "tidy":
        for color, rgba in CUBE_COLORS.items():
            body = spec.worldbody.add_body(name=f"cube_{color}", pos=[0, 0.4, 1.0])
            body.add_freejoint()
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF_SIZE] * 3, mass=CUBE_MASS, rgba=rgba,
                          condim=4, friction=[1.5, 0.02, 0.001], solref=GRIP_SOLREF, solimp=GRIP_SOLIMP)
            objects.append((body.name, CUBE_HALF_SIZE))
        can = spec.worldbody.add_body(name="can", pos=[0, 0.4, 1.0])
        can.add_freejoint()
        can.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[CAN_RADIUS, CAN_HALF_HEIGHT, 0], mass=0.04,
                     rgba=[0.75, 0.75, 0.8, 1], condim=4, friction=[1.5, 0.02, 0.001],
                     solref=GRIP_SOLREF, solimp=GRIP_SOLIMP)
        objects.append((can.name, CAN_HALF_HEIGHT))
        _add_bin(spec)
    elif scene == "towel":
        _add_towel(spec)
    return objects


def _add_bin(spec: mujoco.MjSpec):
    """An open box fixed to the table."""
    (cx, cy), (hx, hy), (t, h) = BIN_CENTER, BIN_HALF_SIZE, BIN_WALL
    z = TABLE_TOP_Z + h
    color = [0.3, 0.45, 0.6, 1]
    body = spec.worldbody.add_body(name="bin", pos=[cx, cy, 0])
    for name, pos, size in (
        ("bin_floor", [0, 0, TABLE_TOP_Z + 0.002], [hx + t, hy + t, 0.002]),
        ("bin_front", [0, -hy - t, z], [hx + 2 * t, t, h]),
        ("bin_back", [0, hy + t, z], [hx + 2 * t, t, h]),
        ("bin_left", [-hx - t, 0, z], [t, hy, h]),
        ("bin_right", [hx + t, 0, z], [t, hy, h]),
    ):
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=color)


def _add_towel(spec: mujoco.MjSpec):
    """A square cloth lying flat on the table, made with MuJoCo's flexcomp."""
    n, spacing = TOWEL_COUNT, TOWEL_SPACING
    xml = f"""
    <mujoco>
      <worldbody>
        <flexcomp name="towel" type="grid" count="{n} {n} 1" spacing="{spacing} {spacing} {spacing}"
                  pos="{TOWEL_CENTER[0]} {TOWEL_CENTER[1]} {TABLE_TOP_Z + 0.006}" radius="0.003"
                  rgba="0.95 0.55 0.45 1" dim="2" mass="0.04">
          <contact condim="4" solref="0.004 1" solimp="0.95 0.99 0.001" friction="1.5 0.02 0.001"
                   selfcollide="none"/>
          <edge equality="true" damping="0.002"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    towel = mujoco.MjSpec.from_string(xml)
    spec.attach(towel, prefix="towel_", frame=spec.worldbody.add_frame())
    # One switched-off link per gripper for the grasp help. The playground
    # points it at a cloth point and switches it on when the gripper closes.
    for side, arm in ARMS.items():
        spec.add_equality(
            name=f"{side}_cloth_grip", type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1=arm.fixed_jaw_body, name2="towel_towel_0", active=False,
        )
