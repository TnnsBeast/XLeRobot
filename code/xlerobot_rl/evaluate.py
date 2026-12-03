"""Evaluate a trained policy, save a video of it, or watch it live.

Examples:

    python -m xlerobot_rl.evaluate reach_ppo_v1              # success rate
    python -m xlerobot_rl.evaluate reach_ppo_v1 --video      # save an MP4
    python -m xlerobot_rl.evaluate reach_ppo_v1 --live       # show a window

The run name is a folder in workspace.nosync/checkpoints. Videos go to
<run folder>/videos/.
"""

import argparse
import json
import time

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import xlerobot_rl  # noqa: F401  (registers the tasks)
from xlerobot_rl.utils import RUNS_DIR, write_mp4

# The info field with the task's main distance: gripper to target for reach,
# cube to goal for pick.
DISTANCE_KEYS = ("distance", "goal_distance")


def main():
    args = parse_args()
    run_dir = RUNS_DIR / args.run
    config = json.loads((run_dir / "config.json").read_text())
    env_kwargs = json.loads(config["env_kwargs"]) | json.loads(args.env_kwargs)

    if args.live:
        render_mode = "human"
    elif args.video:
        render_mode = "rgb_array"
        env_kwargs |= {"camera": args.camera}
    else:
        render_mode = None

    env = gym.make(config["env"], render_mode=render_mode, **env_kwargs)
    venv = VecNormalize.load(str(run_dir / f"{args.which}_vecnormalize.pkl"), DummyVecEnv([lambda: env]))
    venv.training = False
    venv.norm_reward = False
    venv.seed(args.seed)
    model = PPO.load(run_dir / f"{args.which}_model.zip", device="cpu")

    episodes = args.episodes if args.episodes else (3 if (args.video or args.live) else 100)
    frames, results = [], []
    obs = venv.reset()
    episode_reward = 0.0
    while len(results) < episodes:
        if args.video:
            frames.append(env.render())
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = venv.step(action)
        episode_reward += float(reward[0])
        if done[0]:
            distance_key = next(k for k in DISTANCE_KEYS if k in info[0])
            results.append(
                {
                    "success": bool(info[0]["is_success"]),
                    "distance": info[0][distance_key],
                    "reward": episode_reward,
                }
            )
            episode_reward = 0.0
            viewer = env.unwrapped._viewer
            if args.live and viewer is not None and not viewer.is_alive:  # window closed
                break

    success = np.mean([r["success"] for r in results])
    distance = np.array([r["distance"] for r in results])
    print(f"{run_dir.name} ({args.which} model), {len(results)} episodes:")
    print(f"  success rate:          {success:.0%}")
    print(f"  final {distance_key} (mm): median {1000 * np.median(distance):.1f}, "
          f"90th percentile {1000 * np.percentile(distance, 90):.1f}")
    print(f"  mean episode reward:   {np.mean([r['reward'] for r in results]):.1f}")

    if args.video:
        video_dir = run_dir / "videos"
        video_dir.mkdir(exist_ok=True)
        path = video_dir / f"{args.which}_{args.camera}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        write_mp4(path, frames, fps=env.metadata["render_fps"])
        print(f"  video: {path}")

    venv.close()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", help="run folder name in workspace.nosync/checkpoints")
    p.add_argument("--which", default="best", choices=["best", "final"], help="which saved model to load")
    p.add_argument("--episodes", type=int, default=None, help="default: 100, or 3 with --video or --live")
    p.add_argument("--video", action="store_true", help="save an MP4 of the episodes")
    p.add_argument("--camera", default="front", help="camera for --video: front or head")
    p.add_argument("--live", action="store_true", help="show the episodes in a window")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--env-kwargs", default="{}", help='extra task settings as JSON, e.g. \'{"randomize": true}\'')
    return p.parse_args()


if __name__ == "__main__":
    main()
