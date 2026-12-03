"""Watch the newest policy of a training run, live, while it trains.

    python -m xlerobot_rl.watch pick_watch

Or start it together with training by adding --watch to xlerobot_rl.train.

A window plays one episode after another at real speed. Before each episode,
the script loads the newest policy that training saved (every --latest-every
steps, 20,000 by default), so you see the robot improve. The text in the
corner shows how many steps that policy has trained and how recent episodes
went. Training runs in its own processes, so the window doesn't slow it down.

Close the window or press Esc to stop watching.
"""

import argparse
import json
import pickle
import time
from collections import deque

import gymnasium as gym
from stable_baselines3 import PPO

import xlerobot_rl  # noqa: F401  (registers the tasks)
from xlerobot_rl.utils import RUNS_DIR


def main():
    args = parse_args()
    run_dir = RUNS_DIR / args.run
    latest = run_dir / "latest.json"

    print(f"Waiting for {args.run} to save its first policy...")
    while not latest.exists():
        time.sleep(1)

    config = json.loads((run_dir / "config.json").read_text())
    env = gym.make(config["env"], render_mode="human", **json.loads(config["env_kwargs"]))
    e = env.unwrapped

    model = scaler = None
    loaded_info = None
    recent = deque(maxlen=10)
    episode = 0
    while True:
        info = json.loads(latest.read_text())
        if info != loaded_info:
            model = PPO.load(run_dir / "latest_model.zip", device="cpu")
            with open(run_dir / "latest_vecnormalize.pkl", "rb") as f:
                scaler = pickle.load(f)  # the observation scaling used in training
            loaded_info = info

        episode += 1
        obs, _ = env.reset(seed=args.seed + episode)
        status = "training finished" if info["finished"] else "training"
        for _ in range(e.max_steps):
            e.overlay = (
                f"{args.run} ({status})\n"
                f"Policy trained for {info['timesteps']:,} steps\n"
                f"Episode {episode}\n"
                f"Last {len(recent)} episodes: {sum(recent)} succeeded"
            )
            action, _ = model.predict(scaler.normalize_obs(obs), deterministic=True)
            obs, _, _, _, step_info = env.step(action)
            if e._viewer is not None and not e._viewer.is_alive:  # window closed
                return
        recent.append(bool(step_info["is_success"]))
        print(f"episode {episode}: {'success' if recent[-1] else 'fail'} "
              f"(policy trained for {info['timesteps']:,} steps)", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", help="run folder name in workspace.nosync/checkpoints")
    p.add_argument("--seed", type=int, default=50_000)
    return p.parse_args()


if __name__ == "__main__":
    main()
