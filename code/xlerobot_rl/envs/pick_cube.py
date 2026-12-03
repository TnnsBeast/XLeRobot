"""Pick task: grasp a cube on the table and lift it to a goal point."""

import mujoco
import numpy as np
from gymnasium import spaces

from xlerobot_rl.envs.base import XLeRobotEnv
from xlerobot_rl.ik import CLOSE_AXIS, ArmIK
from xlerobot_rl.model import CUBE_BODY, CUBE_HALF_SIZE, TABLE_TOP_Z

DOWN = np.array([0.0, 0.0, -1.0])
JAWS_CLOSE_ALONG = np.array([1.0, 0.0, 0.0])  # a cube face direction

# Each jaw must push the cube this hard (N) along the closing line to count
# as a grasp. The cube weighs about 0.5 N.
MIN_GRIP_FORCE = 0.5

# With randomize=True, the cube's values are multiplied by a random factor in
# these ranges every episode, on top of the arm randomization in base.py.
CUBE_RANDOMIZATION = {
    "mass": (0.5, 2.0),
    "friction": (0.7, 1.3),
    "size": (0.85, 1.15),
}

# Jaw motor targets (rad) for gripper actions of -1 and +1. A target below 0
# squeezes whatever is between the jaws.
JAW_CLOSED = -0.2
JAW_OPEN = 0.9

# The fingertips reach 1.6 cm past the grasp point. This keeps them 1 mm
# above the table.
MIN_GRASP_HEIGHT = TABLE_TOP_Z + 0.017


class XLeRobotPickCubeEnv(XLeRobotEnv):
    """Grasp a 3 cm cube on the table and lift it to a goal point.

    The base and the other arm stay still. There are two ways to control the
    arm, set with control_mode:

    "ee" (the default, for RL). Each action moves a target for the grasp
    point, and inverse kinematics turns it into joint targets. The gripper
    always points down.
    Action (4 numbers in [-1, 1]):
        x, y, z: the change in the grasp point target. A value of 1 moves the
            target at max_speed.
        gripper: -1 closes (and squeezes), +1 opens.
    With ee_roll=True, a fifth number turns the wrist (1 turns it at
    max_roll_speed). Without it, the wrist keeps the angle that lines the
    jaws up with an unrotated cube.

    "joint" (for LeRobot policies). Each action gives the joint targets
    directly, in radians, the way LeRobot drives the real arm.
    Action (6 numbers): targets for the 5 arm joints, then the jaw.

    Observation (36 numbers). Positions are in the robot's frame, relative to
    the arm's shoulder:
        arm and jaw joint positions (6), arm and jaw joint velocities (6),
        grasp point target (3), grasp point (3), cube position (3),
        cube orientation as a quaternion (4), cube minus grasp point (3),
        goal (3), goal minus cube (3), grasped flag (1), jaw target (1)

    Reward per step, between 0 and 1, like ManiSkill's PickCube:
        reach = 1 - tanh(5 * distance from grasp point to cube)
        grasp = 1 if the jaws squeeze the cube from both sides, else 0
        lift  = 1 - tanh(5 * distance from cube to goal), counted only while grasped
        reward = (reach + grasp + lift) / 3, or 1 while the cube is held at the goal

    Success: at the last step, the cube is held within success_distance of
    the goal.

    There are two kinds of goal, set with goal_mode:

    "point" (the default). The goal is a random point 5 to 15 cm above the
    table, shown as a green marker.

    "lift". The goal is 10 cm straight above where the cube starts, with no
    marker, so the task can be set up the same way on a real table. Success
    means the cube is held at least min_lift above the table. Use this mode
    for policies that see only camera images.

    With randomize=True, the arm's physics values (see base.py) and the
    cube's mass, friction and size change every episode. With cube_yaw above
    0, each cube is turned by a random angle up to cube_yaw radians either
    way, as a cube would land on a real table. The gripper then has to turn
    to match, so use ee_roll=True in "ee" mode.
    """

    def __init__(
        self,
        control_mode: str = "ee",
        goal_mode: str = "point",
        max_speed: float = 0.15,
        success_distance: float = 0.025,
        min_lift: float = 0.07,
        cube_yaw: float = 0.0,
        ee_roll: bool = False,
        max_roll_speed: float = 1.5,
        **kwargs,
    ):
        super().__init__(table=True, cube=True, **kwargs)
        if control_mode not in ("ee", "joint"):
            raise ValueError(f'control_mode must be "ee" or "joint", not {control_mode!r}')
        if goal_mode not in ("point", "lift"):
            raise ValueError(f'goal_mode must be "point" or "lift", not {goal_mode!r}')
        self.control_mode = control_mode
        self.goal_mode = goal_mode
        self.min_lift = min_lift
        self.cube_yaw_range = cube_yaw
        self.ee_roll = ee_roll
        m = self.model
        self.max_delta = max_speed / self.control_hz
        self.max_roll_delta = max_roll_speed / self.control_hz
        self.success_distance = success_distance
        self.ik = ArmIK(m, self.arm)

        cube_body = m.body(CUBE_BODY).id
        self.cube_body = cube_body
        self.cube_qpos_idx = m.jnt_qposadr[m.body_jntadr[cube_body]]
        self.cube_geom = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == cube_body)
        self.fixed_jaw_body = m.body(self.arm.fixed_jaw_body).id
        self.moving_jaw_body = m.body(self.arm.moving_jaw_body).id
        self._force = np.zeros(6)
        self.cube_half_size = CUBE_HALF_SIZE
        self._nominal_cube_mass = m.body_mass[cube_body]
        self._nominal_cube_friction = m.geom_friction[self.cube_geom].copy()

        # Cubes and goals stay in a region the arm can reach with the gripper
        # pointing down: within about 0.27 m of the shoulder, horizontally.
        mujoco.mj_kinematics(m, self.data)
        shoulder = self.data.xpos[self.shoulder_id].copy()
        self.cube_low = np.array([shoulder[0] - 0.08, 0.26])
        self.cube_high = np.array([shoulder[0] + 0.08, 0.36])
        self.target_low = np.array([shoulder[0] - 0.12, 0.22, MIN_GRASP_HEIGHT])
        self.target_high = np.array([shoulder[0] + 0.12, 0.40, TABLE_TOP_Z + 0.25])

        # The pose each episode starts near: gripper pointing down, 12 cm
        # above the table. It is the same every time, so solve it once.
        self.ready_target = np.array([shoulder[0], 0.30, TABLE_TOP_Z + 0.12])
        self.ready_q, err = self.ik.solve(
            self.data.qpos, self.ready_target, DOWN, JAWS_CLOSE_ALONG,
            restarts=50, rng=np.random.default_rng(0),
        )
        if err > 0.002:
            raise RuntimeError(f"Could not solve the ready pose (error {err:.4f}).")

        if control_mode == "ee":
            self.action_space = spaces.Box(-1.0, 1.0, shape=(5 if ee_roll else 4,), dtype=np.float32)
        else:
            self.action_space = spaces.Box(
                np.append(self.joint_low, JAW_CLOSED).astype(np.float32),
                np.append(self.joint_high, JAW_OPEN).astype(np.float32),
            )
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(36,), dtype=np.float32)

        self.ee_target = self.ready_target.copy()
        self.q_cmd = self.ready_q.copy()
        self.jaw_cmd = JAW_OPEN
        self.goal_pos = np.zeros(3)
        self.steps = 0

    # Gymnasium API

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        rng = self.np_random
        if self.randomize:
            self.randomize_physics()
            self._randomize_cube()
            self.update_model_constants()

        # Start near the ready pose.
        self.ee_target = self.ready_target + rng.uniform(-0.02, 0.02, size=3)
        self.q_cmd = self._ik(self.ready_q)
        self.jaw_cmd = JAW_OPEN
        self.data.qpos[self.qpos_idx] = self.q_cmd
        self.data.qpos[self.jaw_qpos_idx] = JAW_OPEN
        self._apply_controls()

        # Put the cube on the table, turned by a random angle if cube_yaw is set,
        # and the goal above it.
        cube_xy = rng.uniform(self.cube_low, self.cube_high)
        yaw = rng.uniform(-self.cube_yaw_range, self.cube_yaw_range) if self.cube_yaw_range else 0.0
        self.data.qpos[self.cube_qpos_idx : self.cube_qpos_idx + 7] = [
            *cube_xy, TABLE_TOP_Z + self.cube_half_size, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2),
        ]
        if self.goal_mode == "lift":
            self.goal_pos = np.array([*cube_xy, TABLE_TOP_Z + self.cube_half_size + 0.10])
            self.data.mocap_pos[self.mocap_id] = [0, 0, -1]  # hide the marker under the floor
        else:
            goal_xy = np.clip(cube_xy + rng.uniform(-0.05, 0.05, size=2), self.cube_low, self.cube_high)
            self.goal_pos = np.array([*goal_xy, TABLE_TOP_Z + self.cube_half_size + rng.uniform(0.05, 0.15)])
            self.data.mocap_pos[self.mocap_id] = self.goal_pos

        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        if self.render_mode == "human":
            self.render()
        info = self._info()
        return self._obs(info["is_grasped"]), info

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if self.control_mode == "ee":
            action = np.clip(action, -1.0, 1.0)
            self.ee_target = np.clip(
                self.ee_target + action[:3] * self.max_delta, self.target_low, self.target_high
            )
            if self.ee_roll:
                self.q_cmd[4] = np.clip(
                    self.q_cmd[4] + action[4] * self.max_roll_delta, self.joint_low[4], self.joint_high[4]
                )
            self.q_cmd = self._ik(self.q_cmd)
            self.jaw_cmd = JAW_CLOSED + (action[3] + 1) / 2 * (JAW_OPEN - JAW_CLOSED)
        else:
            self.q_cmd = np.clip(action[:5], self.joint_low, self.joint_high)
            self.jaw_cmd = float(np.clip(action[5], JAW_CLOSED, JAW_OPEN))
        self._apply_controls()
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self.steps += 1
        if self.control_mode == "joint":
            # Keep the observation's grasp point target meaningful.
            self.ee_target = self.grasp_point()

        info = self._info()
        reach = 1 - np.tanh(5 * info["cube_distance"])
        grasp = float(info["is_grasped"])
        lift = (1 - np.tanh(5 * info["goal_distance"])) * grasp
        reward = 1.0 if info["is_placed"] else (reach + grasp + lift) / 3
        info["is_success"] = info["is_placed"]
        truncated = self.steps >= self.max_steps

        if self.render_mode == "human":
            self.render()
        return self._obs(info["is_grasped"]), reward, False, truncated, info

    # Helpers

    def _randomize_cube(self):
        """Give the cube a random mass, friction and size from CUBE_RANDOMIZATION."""
        m, rng = self.model, self.np_random
        mass = self._nominal_cube_mass * rng.uniform(*CUBE_RANDOMIZATION["mass"])
        self.cube_half_size = CUBE_HALF_SIZE * rng.uniform(*CUBE_RANDOMIZATION["size"])
        side = 2 * self.cube_half_size
        m.geom_size[self.cube_geom] = self.cube_half_size
        # MuJoCo finds possible collisions with each geom's bounding box and
        # sphere, so they must match the new size.
        m.geom_rbound[self.cube_geom] = np.sqrt(3) * self.cube_half_size
        m.geom_aabb[self.cube_geom] = [0, 0, 0, *[self.cube_half_size] * 3]
        m.body_mass[self.cube_body] = mass
        m.body_inertia[self.cube_body] = mass * side**2 / 6  # a solid cube
        m.geom_friction[self.cube_geom] = self._nominal_cube_friction * rng.uniform(
            *CUBE_RANDOMIZATION["friction"]
        )

    def joint_state(self) -> np.ndarray:
        """The 5 arm joint positions and the jaw position, in radians."""
        return np.append(self.data.qpos[self.qpos_idx], self.data.qpos[self.jaw_qpos_idx])

    def joint_command(self) -> np.ndarray:
        """The joint targets applied in the last step: 5 arm joints, then the jaw."""
        return np.append(self.q_cmd, self.jaw_cmd)

    def cube_pos(self) -> np.ndarray:
        return self.data.xpos[self.cube_body].copy()

    def cube_face_direction(self) -> np.ndarray:
        """A horizontal direction along one of the cube's faces, in world coordinates."""
        return self.data.xmat[self.cube_body].reshape(3, 3)[:, 0].copy()

    def is_grasped(self) -> bool:
        """True when the two jaws squeeze the cube from opposite sides.

        Each jaw must push on the cube with at least MIN_GRIP_FORCE along the
        line the jaws close on, like ManiSkill's grasp check. A check on
        distance alone isn't enough: pressing both jaws down on top of the
        cube would count as a grasp.
        """
        m, d = self.model, self.data
        if d.qpos[self.jaw_qpos_idx] < 0.05:  # shut, so it missed the cube
            return False
        close_axis = d.xmat[self.fixed_jaw_body].reshape(3, 3) @ CLOSE_AXIS
        fixed_push = moving_push = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 == self.cube_geom:
                other, sign = c.geom2, -1.0
            elif c.geom2 == self.cube_geom:
                other, sign = c.geom1, 1.0
            else:
                continue
            body = m.geom_bodyid[other]
            if body not in (self.fixed_jaw_body, self.moving_jaw_body):
                continue
            mujoco.mj_contactForce(m, d, i, self._force)
            # The contact normal points from geom1 to geom2, and the normal
            # force pushes geom2 along it. sign turns it into the push on the cube.
            push = sign * self._force[0] * (c.frame[:3] @ close_axis)
            if body == self.fixed_jaw_body:
                fixed_push -= push  # the fixed jaw pushes the cube along -close_axis
            else:
                moving_push += push  # the moving jaw pushes it along +close_axis
        return fixed_push > MIN_GRIP_FORCE and moving_push > MIN_GRIP_FORCE

    def _ik(self, seed_q: np.ndarray) -> np.ndarray:
        # The wrist roll stays as in the ready pose, which already lines the
        # jaws up with the cube faces. The other four joints follow the target.
        q, _ = self.ik.refine(
            self.data.qpos, seed_q, self.ee_target, DOWN, fixed_roll=True, iterations=10
        )
        return q

    def _apply_controls(self):
        self.data.ctrl[self.act_idx] = self.q_cmd
        self.data.ctrl[self.jaw_act_idx] = self.jaw_cmd

    def _info(self) -> dict:
        cube = self.cube_pos()
        grasped = self.is_grasped()
        goal_distance = float(np.linalg.norm(cube - self.goal_pos))
        if self.goal_mode == "lift":
            lifted = cube[2] - (TABLE_TOP_Z + self.cube_half_size) >= self.min_lift
            placed = grasped and lifted
        else:
            placed = grasped and goal_distance < self.success_distance
        return {
            "cube_distance": float(np.linalg.norm(self.grasp_point() - cube)),
            "goal_distance": goal_distance,
            "is_grasped": grasped,
            "is_placed": placed,
        }

    def _obs(self, grasped: bool) -> np.ndarray:
        d = self.data
        grasp = self.to_robot_frame(self.grasp_point())
        cube = self.to_robot_frame(self.cube_pos())
        goal = self.to_robot_frame(self.goal_pos)
        return np.concatenate(
            [
                d.qpos[self.qpos_idx], [d.qpos[self.jaw_qpos_idx]],
                d.qvel[self.qvel_idx], [d.qvel[self.jaw_qvel_idx]],
                self.to_robot_frame(self.ee_target),
                grasp,
                cube,
                d.xquat[self.cube_body],
                cube - grasp,
                goal,
                goal - cube,
                [float(grasped)],
                [self.jaw_cmd],
            ]
        ).astype(np.float32)
