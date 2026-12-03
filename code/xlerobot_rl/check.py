"""Check that the tasks still work. Run this after changing the model or a task.

    python -m xlerobot_rl.check

It takes about a minute and checks that:

1. Both tasks pass Gymnasium's environment checker, with and without
   physics randomization.
2. The scripted pick expert still succeeds in at least 90% of episodes, with
   and without randomization. If it doesn't, the task or the physics broke.
3. Replaying the expert's joint commands in joint control mode gives the same
   result, so recorded LeRobot actions reproduce the behavior.
"""

import sys
import warnings

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

import xlerobot_rl  # noqa: F401  (registers the tasks)
from xlerobot_rl.scripted import PickCubeExpert

EPISODES = 20


def main():
    warnings.filterwarnings("ignore", message=".*Box observation space.*")
    failures = []

    for env_id in ("XLeRobotReach-v0", "XLeRobotPickCube-v0"):
        for randomize in (False, True):
            name = f"{env_id} (randomize={randomize})"
            try:
                check_env(gym.make(env_id, randomize=randomize).unwrapped, skip_render_check=True)
                print(f"ok    environment checker: {name}")
            except Exception as error:  # report every failure, not just the first
                failures.append(f"environment checker: {name}: {error}")
                print(f"FAIL  environment checker: {name}: {error}")

    for randomize in (False, True):
        rate, unstable = expert_success(randomize)
        label = f"scripted expert (randomize={randomize}): {rate:.0%} success, {unstable} unstable episodes"
        if rate >= 0.9 and unstable == 0:
            print(f"ok    {label}")
        else:
            failures.append(label)
            print(f"FAIL  {label} (needs at least 90% and none unstable)")

    matched = replay_matches()
    label = f"joint-mode replay matches the expert in {matched}/5 episodes"
    print(f"{'ok  ' if matched == 5 else 'FAIL'}  {label}")
    if matched != 5:
        failures.append(label)

    if failures:
        print(f"\n{len(failures)} check(s) failed.")
        sys.exit(1)
    print("\nAll checks passed.")


def expert_success(randomize: bool) -> tuple[float, int]:
    env = gym.make("XLeRobotPickCube-v0", randomize=randomize)
    e = env.unwrapped
    expert = PickCubeExpert(env)
    successes, unstable = [], 0
    for seed in range(EPISODES):
        env.reset(seed=seed)
        expert.reset()
        for _ in range(e.max_steps):
            _, _, _, _, info = env.step(expert.act())
        successes.append(info["is_success"])
        unstable += e.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0
    return float(np.mean(successes)), unstable


def replay_matches() -> int:
    ee_env = gym.make("XLeRobotPickCube-v0")
    joint_env = gym.make("XLeRobotPickCube-v0", control_mode="joint")
    e = ee_env.unwrapped
    expert = PickCubeExpert(ee_env)
    matched = 0
    for seed in range(5):
        ee_env.reset(seed=seed)
        expert.reset()
        commands, cube_path = [], []
        for _ in range(e.max_steps):
            ee_env.step(expert.act())
            commands.append(e.joint_command().astype(np.float32))
            cube_path.append(e.cube_pos())
        joint_env.reset(seed=seed)
        gap = 0.0
        for command, cube in zip(commands, cube_path):
            joint_env.step(command)
            gap = max(gap, float(np.linalg.norm(joint_env.unwrapped.cube_pos() - cube)))
        matched += gap < 1e-6
    return matched


if __name__ == "__main__":
    main()
