"""A simulated XLeRobot that LeRobot's tools can drive like the real one.

LeRobot imports this package automatically because its name starts with
"lerobot_robot_". It adds the robot type "xlerobot_sim", which has the same
17 joint values, units and camera names as the real "xlerobot" robot with
use_degrees=True. For example, this runs a trained policy in the simulator
through LeRobot's deployment tool:

    lerobot-rollout --strategy.type=base --robot.type=xlerobot_sim \\
        --policy.path=checkpoints/act_lift_v1/checkpoints/last/pretrained_model \\
        --task="Pick up the red cube and lift it." --duration=30

Set --robot.joint_convention to match the dataset the policy learned from.

It also adds "xlerobot_playground", a free-play world with both arms, a
moving base and several scenes, for teleop (see xlerobot_rl/vr/).
"""

from .playground_robot import XLerobotPlayground, XLerobotPlaygroundConfig
from .xlerobot_sim import XLerobotSim, XLerobotSimConfig

__all__ = ["XLerobotPlayground", "XLerobotPlaygroundConfig", "XLerobotSim", "XLerobotSimConfig"]
