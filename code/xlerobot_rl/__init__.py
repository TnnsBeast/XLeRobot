"""XLeRobot RL tasks in MuJoCo.

Importing this package registers the tasks with Gymnasium, so you can create
them with, for example, gymnasium.make("XLeRobotReach-v0").
"""

import gymnasium as gym

gym.register(id="XLeRobotReach-v0", entry_point="xlerobot_rl.envs.reach:XLeRobotReachEnv")
gym.register(id="XLeRobotPickCube-v0", entry_point="xlerobot_rl.envs.pick_cube:XLeRobotPickCubeEnv")
