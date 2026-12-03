"""The xlerobot_sim robot: XLeRobot's LeRobot interface on top of the MuJoCo pick task.

Each send_action() runs one control step of the simulation. Both arms, both
grippers and the head follow the action's joint values. The base doesn't move.

There is no person to put the cube back between attempts, so the simulator
starts a new attempt every episode_seconds: the arm returns to its start pose
and a cube appears at a new random spot. It prints whether each attempt
succeeded.
"""

import logging
from dataclasses import dataclass, field

import gymnasium as gym
import mujoco
import numpy as np
from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot

import xlerobot_rl  # noqa: F401  (registers the tasks)
from xlerobot_rl.lerobot_format import DEFAULT_CONVENTION, FEATURE_NAMES, LeRobotFormat

logger = logging.getLogger(__name__)


@RobotConfig.register_subclass("xlerobot_sim")
@dataclass
class XLerobotSimConfig(RobotConfig):
    # Camera names must match the policy's image inputs (observation.images.<name>).
    camera_names: list[str] = field(default_factory=lambda: ["head", "left_wrist"])
    camera_width: int = 320
    camera_height: int = 240
    # Control steps per second. Match the dataset the policy was trained on.
    fps: int = 30
    # How long each attempt lasts before the simulator resets the cube and arm.
    episode_seconds: float = 5.0
    # "lift" (no marker) or "point" (a green goal marker); see pick_cube.py.
    goal: str = "lift"
    randomize: bool = False
    # Turn each cube by up to this many degrees either way.
    cube_yaw_deg: float = 0.0
    # Joint zero points and directions: "xlerobot" matches the real robot, and
    # "sim" matches datasets recorded before that (see lerobot_format.py).
    # Match the dataset the policy was trained on.
    joint_convention: str = DEFAULT_CONVENTION
    # Show the simulation in a window while it runs.
    show_viewer: bool = True
    seed: int = 20_000


class XLerobotSim(Robot):
    config_class = XLerobotSimConfig
    name = "xlerobot_sim"

    def __init__(self, config: XLerobotSimConfig):
        super().__init__(config)
        self.config = config
        self.cameras = {name: None for name in config.camera_names}  # LeRobot counts these
        self.env = None
        self.attempt = 0
        self.successes = 0

    @property
    def observation_features(self) -> dict:
        size = (self.config.camera_height, self.config.camera_width, 3)
        return {**dict.fromkeys(FEATURE_NAMES, float), **{name: size for name in self.config.camera_names}}

    @property
    def action_features(self) -> dict:
        return dict.fromkeys(FEATURE_NAMES, float)

    @property
    def is_connected(self) -> bool:
        return self.env is not None

    @property
    def is_calibrated(self) -> bool:
        return True  # the simulator needs no calibration

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def connect(self, calibrate: bool = True) -> None:
        c = self.config
        self.env = gym.make(
            "XLeRobotPickCube-v0",
            control_mode="joint",
            goal_mode=c.goal,
            control_hz=c.fps,
            episode_seconds=c.episode_seconds,
            randomize=c.randomize,
            cube_yaw=np.radians(c.cube_yaw_deg),
            render_mode="human" if c.show_viewer else None,
        )
        self.sim = self.env.unwrapped
        self.format = LeRobotFormat(self.sim.model, c.joint_convention)
        self.renderer = mujoco.Renderer(self.sim.model, c.camera_height, c.camera_width)
        self._new_attempt()

    def get_observation(self) -> dict:
        state = self.format.state(self.sim.data)
        observation = dict(zip(FEATURE_NAMES, state.tolist()))
        for name in self.config.camera_names:
            self.renderer.update_scene(self.sim.data, camera=name)
            observation[name] = self.renderer.render()
        return observation

    def send_action(self, action: dict) -> dict:
        # Like the real robot, accept an action for only some joints. The
        # others keep their current motor targets.
        vector = self.format.action(self.sim.data).astype(np.float64)
        for i, name in enumerate(FEATURE_NAMES):
            if name in action:
                vector[i] = action[name]
        self.format.set_other_targets(self.sim.data, vector)  # right arm and head
        _, _, _, truncated, info = self.env.step(self.format.left_arm_command(vector))
        if truncated:
            self.successes += info["is_success"]
            print(f"attempt {self.attempt}: {'success' if info['is_success'] else 'fail'} "
                  f"({self.successes}/{self.attempt} so far)", flush=True)
            self._new_attempt()
        return action

    def disconnect(self) -> None:
        if self.env is not None:
            self.renderer.close()
            self.env.close()
            self.env = None

    def _new_attempt(self):
        self.attempt += 1
        self.env.reset(seed=self.config.seed + self.attempt)
        self.sim.overlay = f"xlerobot_sim, attempt {self.attempt}\n{self.successes} successes so far"
