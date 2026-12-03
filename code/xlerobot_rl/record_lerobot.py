"""Record scripted pick demonstrations as a LeRobot dataset.

The scripted expert picks the cube in the simulator with the left arm. Each
frame saves what a real XLeRobot recording saves, in the same format as
LeRobot's `xlerobot` robot with use_degrees=True, including its joint zero
points and directions (see lerobot_format.py):

    observation.state         17 joint values: arms and head in degrees,
                              grippers from 0 to 100, base speeds
    observation.images.head   head camera
    observation.images.left_wrist
    action                    the 17 motor targets sent this step

Only successful episodes are kept. Example:

    python -m xlerobot_rl.record_lerobot --episodes 100

The dataset goes to workspace.nosync/datasets/<name>/. Run this in the
foreground: twice, a background recording stopped partway (see the README).
"""

import argparse
import shutil
import time

import gymnasium as gym
import mujoco
import numpy as np

import xlerobot_rl  # noqa: F401  (registers the tasks)
from xlerobot_rl.lerobot_format import CONVENTIONS, DEFAULT_CONVENTION, FEATURE_NAMES, LeRobotFormat, save_convention
from xlerobot_rl.scripted import PickCubeExpert
from xlerobot_rl.utils import DATASETS_DIR

TASKS = {
    "lift": "Pick up the red cube and lift it.",
    "point": "Pick up the red cube and lift it to the green marker.",
}
CAMERAS = ("head", "left_wrist")


def main():
    args = parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = DATASETS_DIR / args.name
    if root.exists():
        if not args.overwrite:
            raise SystemExit(f"{root} already exists. Pass --overwrite to replace it.")
        shutil.rmtree(root)

    env = gym.make(
        "XLeRobotPickCube-v0",
        goal_mode=args.goal,
        control_hz=args.fps,
        randomize=args.randomize,
        cube_yaw=np.radians(args.cube_yaw),
        ee_roll=args.cube_yaw > 0,  # the expert turns the wrist to match a rotated cube
    )
    e = env.unwrapped
    expert = PickCubeExpert(env)
    fmt = LeRobotFormat(e.model, args.convention)
    renderer = mujoco.Renderer(e.model, args.height, args.width)

    features = {
        "observation.state": {"dtype": "float32", "shape": (17,), "names": FEATURE_NAMES},
        "action": {"dtype": "float32", "shape": (17,), "names": FEATURE_NAMES},
    }
    for camera in CAMERAS:
        features[f"observation.images.{camera}"] = {
            "dtype": "video",
            "shape": (args.height, args.width, 3),
            "names": ["height", "width", "channels"],
        }

    dataset = LeRobotDataset.create(
        repo_id=f"local/{args.name}",
        fps=args.fps,
        features=features,
        root=root,
        robot_type="xlerobot_sim",
        use_videos=True,
    )

    kept = tried = 0
    start = time.time()
    while kept < args.episodes:
        env.reset(seed=args.seed + tried)
        expert.reset()
        tried += 1
        for _ in range(e.max_steps):
            frame = {"observation.state": fmt.state(e.data), "task": TASKS[args.goal]}
            for camera in CAMERAS:
                renderer.update_scene(e.data, camera=camera)
                frame[f"observation.images.{camera}"] = renderer.render()
            _, _, _, _, info = env.step(expert.act())
            # The action is the motor targets the expert's move turned into,
            # the same kind of action a LeRobot policy sends to the real arm.
            frame["action"] = fmt.action(e.data)
            dataset.add_frame(frame)
        if info["is_success"]:
            # Encode the videos in this process. By default, LeRobot starts a
            # new worker process per camera for every episode. That is slow,
            # and in one 50-episode run a worker died at episode 28, which
            # left the dataset unfinished.
            dataset.save_episode(parallel_encoding=False)
            kept += 1
            print(f"episode {kept}/{args.episodes} saved")
        else:
            dataset.clear_episode_buffer()
            print("episode failed, not saved")

    dataset.finalize()
    save_convention(root, args.convention)
    renderer.close()
    print(f"Saved {kept} episodes ({kept * e.max_steps} frames) to {root} "
          f"in {(time.time() - start) / 60:.1f} min. {tried - kept} failed episodes were dropped.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--episodes", type=int, default=100, help="successful episodes to save")
    p.add_argument("--name", default="lift_cube", help="dataset folder name")
    p.add_argument("--convention", default=DEFAULT_CONVENTION, choices=list(CONVENTIONS),
                   help="joint zero points and directions; see lerobot_format.py")
    p.add_argument("--goal", default="lift", choices=["lift", "point"], help="see goal_mode in pick_cube.py")
    p.add_argument("--fps", type=int, default=30, help="frames per second, like lerobot-record")
    p.add_argument("--randomize", action="store_true", help="randomize physics each episode")
    p.add_argument("--cube-yaw", type=float, default=0.0, help="turn each cube by up to this many degrees either way")
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true", help="replace an existing dataset")
    return p.parse_args()


if __name__ == "__main__":
    main()
