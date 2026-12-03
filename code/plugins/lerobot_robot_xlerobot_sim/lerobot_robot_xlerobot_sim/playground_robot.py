"""The xlerobot_playground robot: the free-play sim world behind LeRobot's robot interface.

It has the same 17 joint values, units and camera names as the real XLeRobot
with use_degrees=True, so teleop and recording code drives it exactly like
the real robot. Unlike xlerobot_sim, it never resets by itself, both arms
are free, and the base drives with x.vel and theta.vel. See
xlerobot_rl/playground.py for the scenes.

Two extras for teleop: reset_scene() puts the objects back, and
min_height(x, y) tells the teleop code how low a gripper may go.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot

from xlerobot_rl.lerobot_format import DEFAULT_CONVENTION, FEATURE_NAMES, real_to_sim_units, sim_to_real_units
from xlerobot_rl.playground import DEFAULT_CAMERAS, Playground


@RobotConfig.register_subclass("xlerobot_playground")
@dataclass
class XLerobotPlaygroundConfig(RobotConfig):
    scene: str = "tidy"  # tidy, towel or empty
    fps: int = 30  # control steps per second
    # Camera name to [width, height]. The names match the real robot's. (Not
    # called "cameras": LeRobot expects that field to hold camera configs.)
    camera_sizes: dict[str, list[int]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_CAMERAS.items()})
    # Joint zero points and directions; "xlerobot" matches the real robot.
    joint_convention: str = DEFAULT_CONVENTION
    seed: int | None = None


class XLerobotPlayground(Robot):
    config_class = XLerobotPlaygroundConfig
    name = "xlerobot_playground"

    def __init__(self, config: XLerobotPlaygroundConfig):
        super().__init__(config)
        self.config = config
        self.cameras = {name: None for name in config.camera_sizes}  # LeRobot counts these
        self.world = None

    @property
    def observation_features(self) -> dict:
        images = {name: (height, width, 3) for name, (width, height) in self.config.camera_sizes.items()}
        return {**dict.fromkeys(FEATURE_NAMES, float), **images}

    @property
    def action_features(self) -> dict:
        return dict.fromkeys(FEATURE_NAMES, float)

    @property
    def is_connected(self) -> bool:
        return self.world is not None

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def connect(self, calibrate: bool = True) -> None:
        c = self.config
        self.world = Playground(c.scene, fps=c.fps, cameras={k: tuple(v) for k, v in c.camera_sizes.items()}, seed=c.seed)

    def get_observation(self, cameras: list[str] | None = None) -> dict:
        """Joint values and camera images. Pass `cameras` to render only some
        of them; the others are left out."""
        joints = sim_to_real_units(self.world.joint_positions(), self.config.joint_convention)
        observation = dict(zip(FEATURE_NAMES[:14], joints.tolist()))
        observation.update({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        for name in self.config.camera_sizes if cameras is None else cameras:
            observation[name] = self.world.render(name)
        return observation

    def send_action(self, action: dict, frames: int = 1) -> dict:
        """Set the targets and run the simulation one control step, or `frames`
        steps when the caller fell behind real time."""
        # Like the real robot, joints missing from the action keep their targets.
        targets = sim_to_real_units(self.world.joint_targets(), self.config.joint_convention)
        for i, name in enumerate(FEATURE_NAMES[:14]):
            if name in action:
                targets[i] = action[name]
        self.world.set_targets(real_to_sim_units(targets, self.config.joint_convention))
        self.world.set_base_speed(float(action.get("x.vel", 0.0)), math.radians(float(action.get("theta.vel", 0.0))))
        self.world.step(frames)
        return action

    def reset_scene(self) -> None:
        self.world.reset()

    def min_height(self, x: float, y: float) -> float:
        return self.world.min_height(x, y)

    def disconnect(self) -> None:
        if self.world is not None:
            self.world.close()
            self.world = None
