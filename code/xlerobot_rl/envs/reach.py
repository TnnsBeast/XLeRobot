"""Reach task: move one gripper's grasp point to a target and hold it there."""

import mujoco
import numpy as np
from gymnasium import spaces

from xlerobot_rl.envs.base import XLeRobotEnv

# Targets come from random arm poses in these joint ranges (rad), in the
# order rotation, pitch, elbow, wrist pitch, wrist roll. Wrist roll barely
# moves the grasp point, so it stays at 0.
TARGET_POSE_LOW = np.array([-1.0, -0.1, -0.2, -1.5, 0.0])
TARGET_POSE_HIGH = np.array([1.0, 2.0, 2.5, 1.5, 0.0])

# A target must be at least this far in front of the cart (m, world +y), so
# the arm reaches out instead of folding back over the cart.
MIN_TARGET_Y = 0.22


class XLeRobotReachEnv(XLeRobotEnv):
    """Move one gripper's grasp point to a random target and hold it there.

    The base and the other arm stay still. Each action changes the targets of
    the arm's five joint motors. The gripper doesn't move.

    Observation (24 numbers). Positions are in the robot's frame, relative to
    the arm's shoulder:
        joint positions (5), joint velocities (5), joint motor targets (5),
        grasp point (3), target (3), target minus grasp point (3)

    Action (5 numbers in [-1, 1]): the change in each joint target. A value
    of 1 moves the target at max_joint_speed.

    Reward: 1 - tanh(10 * distance), minus a small penalty on large actions.
    It is close to 1 when the grasp point is on the target.

    Success: the grasp point is within success_distance of the target at the
    last step of the episode.
    """

    def __init__(
        self,
        max_joint_speed: float = 1.0,
        success_distance: float = 0.02,
        action_penalty: float = 0.01,
        **kwargs,
    ):
        super().__init__(**kwargs)
        # A second MjData for checking target poses, so the real one is untouched.
        self._scratch = mujoco.MjData(self.model)
        self.max_delta = max_joint_speed / self.control_hz
        self.success_distance = success_distance
        self.action_penalty = action_penalty

        self.action_space = spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(24,), dtype=np.float32)

        self.ctrl_target = np.zeros(5)
        self.target_pos = np.zeros(3)
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        if self.randomize:
            self.randomize_physics()
            self.update_model_constants()

        start = self.np_random.uniform(-0.1, 0.1, size=5)
        start = np.clip(start, self.joint_low, self.joint_high)
        self.data.qpos[self.qpos_idx] = start
        self.ctrl_target = start.copy()
        self.data.ctrl[self.act_idx] = self.ctrl_target

        self.target_pos = self._sample_target()
        self.data.mocap_pos[self.mocap_id] = self.target_pos
        mujoco.mj_forward(self.model, self.data)

        self.steps = 0
        if self.render_mode == "human":
            self.render()
        return self._obs(), {"distance": self._distance()}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.ctrl_target = np.clip(
            self.ctrl_target + action * self.max_delta, self.joint_low, self.joint_high
        )
        self.data.ctrl[self.act_idx] = self.ctrl_target
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self.steps += 1

        distance = self._distance()
        reward = 1.0 - np.tanh(10.0 * distance) - self.action_penalty * float(action @ action)
        truncated = self.steps >= self.max_steps
        info = {"distance": distance, "is_success": distance < self.success_distance}

        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, False, truncated, info

    def _obs(self) -> np.ndarray:
        grasp = self.to_robot_frame(self.grasp_point())
        target = self.to_robot_frame(self.target_pos)
        return np.concatenate(
            [
                self.data.qpos[self.qpos_idx],
                self.data.qvel[self.qvel_idx],
                self.ctrl_target,
                grasp,
                target,
                target - grasp,
            ]
        ).astype(np.float32)

    def _distance(self) -> float:
        return float(np.linalg.norm(self.grasp_point() - self.target_pos))

    def _sample_target(self) -> np.ndarray:
        """Return the grasp point of a random arm pose that hits nothing."""
        s = self._scratch
        for _ in range(1000):
            s.qpos[:] = self.model.qpos0
            s.qpos[self.qpos_idx] = self.np_random.uniform(TARGET_POSE_LOW, TARGET_POSE_HIGH)
            mujoco.mj_forward(self.model, s)
            point = s.site_xpos[self.site_id].copy()
            if point[1] < MIN_TARGET_Y:
                continue
            if any(
                s.contact[i].geom1 in self.arm_geoms or s.contact[i].geom2 in self.arm_geoms
                for i in range(s.ncon)
            ):
                continue
            return point
        raise RuntimeError("Could not find a reachable target. Check TARGET_POSE_LOW/HIGH.")
