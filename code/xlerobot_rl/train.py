"""Train a PPO policy on an XLeRobot task.

Example:

    python -m xlerobot_rl.train --env XLeRobotReach-v0 --timesteps 2000000

Each run writes to workspace.nosync/checkpoints/<run name>/:

    config.json            the settings for this run
    best_model.zip         the policy with the best evaluation reward so far
    best_vecnormalize.pkl  the observation scaling that goes with best_model
    final_model.zip        the policy at the end of training
    final_vecnormalize.pkl
    checkpoints/           a copy of the policy every --checkpoint-every steps
    latest_model.zip       the newest policy, replaced every --latest-every steps
    latest_vecnormalize.pkl
    latest.json            how many steps latest_model.zip has trained
    tb/                    TensorBoard logs

To watch the robot while it trains, add --watch. A window plays episodes with
the newest policy at real speed (see watch.py). To see training graphs, run
in another terminal:

    tensorboard --logdir ~/Documents/XLeRobot/workspace.nosync/checkpoints
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from xlerobot_rl.utils import RUNS_DIR


def main():
    args = parse_args()
    run_name = args.run_name or f"{args.env.removesuffix('-v0').lower()}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(json.dumps(vars(args) | {"run_name": run_name}, indent=2))

    # "module:EnvId" makes each worker process import xlerobot_rl, which
    # registers the tasks, before it creates the environment.
    env_id = f"xlerobot_rl:{args.env}"
    env_kwargs = json.loads(args.env_kwargs)

    train_env = make_vec_env(
        env_id,
        n_envs=args.n_envs,
        seed=args.seed,
        env_kwargs=env_kwargs,
        vec_env_cls=SubprocVecEnv if args.n_envs > 1 else DummyVecEnv,
        # "spawn" starts each worker as a fresh Python process. The default
        # ("forkserver") needs a local socket, which the Claude Code sandbox
        # blocks. Spawn is also the safest choice on macOS.
        vec_env_kwargs={"start_method": "spawn"} if args.n_envs > 1 else None,
    )
    train_env = VecNormalize(train_env, gamma=args.gamma)

    # The evaluation environment uses the training environment's observation
    # scaling. EvalCallback copies it over before each evaluation.
    eval_env = make_vec_env(env_id, n_envs=1, seed=args.seed + 10_000, env_kwargs=env_kwargs)
    eval_env = VecNormalize(eval_env, training=False, norm_reward=False)

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=0.2,
        ent_coef=args.ent_coef,
        policy_kwargs={"net_arch": [256, 256], "activation_fn": torch.nn.ReLU},
        tensorboard_log=str(run_dir / "tb"),
        device=args.device,
        seed=args.seed,
        verbose=0,
    )

    callbacks = [
        EvalCallback(
            eval_env,
            n_eval_episodes=args.eval_episodes,
            eval_freq=max(args.eval_every // args.n_envs, 1),
            best_model_save_path=str(run_dir),
            callback_on_new_best=SaveVecNormalize(run_dir / "best_vecnormalize.pkl"),
            deterministic=True,
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=max(args.checkpoint_every // args.n_envs, 1),
            save_path=str(run_dir / "checkpoints"),
            name_prefix="model",
            save_vecnormalize=True,
        ),
        SaveLatest(run_dir, every=max(args.latest_every // args.n_envs, 1)),
    ]

    if args.watch:
        # The window runs in its own process, so it doesn't slow training.
        subprocess.Popen([sys.executable, "-m", "xlerobot_rl.watch", run_name])

    print(f"Training {args.env} for {args.timesteps:,} steps with {args.n_envs} environments.")
    print(f"Run folder: {run_dir}")
    start = time.time()
    model.learn(total_timesteps=args.timesteps, callback=callbacks, tb_log_name="ppo", progress_bar=True)
    minutes = (time.time() - start) / 60
    print(f"Finished in {minutes:.1f} min ({args.timesteps / (minutes * 60):,.0f} steps/s).")

    model.save(run_dir / "final_model")
    train_env.save(str(run_dir / "final_vecnormalize.pkl"))
    save_latest(model, run_dir, finished=True)
    train_env.close()
    eval_env.close()


class SaveLatest(BaseCallback):
    """Save the newest policy every `every` calls, for watch.py to load."""

    def __init__(self, run_dir: Path, every: int):
        super().__init__()
        self.run_dir = run_dir
        self.every = every

    def _on_step(self) -> bool:
        if self.n_calls % self.every == 0:
            save_latest(self.model, self.run_dir, finished=False)
        return True


def save_latest(model, run_dir: Path, finished: bool):
    """Write latest_model.zip, latest_vecnormalize.pkl and latest.json.

    Each file is written under a temporary name and then renamed, so a reader
    never sees a half-written file. latest.json goes last: when it changes,
    the other two files are already complete.
    """
    for name, save in (
        ("latest_vecnormalize.pkl", lambda path: model.get_vec_normalize_env().save(path)),
        ("latest_model.zip", lambda path: model.save(path)),
    ):
        tmp = run_dir / f"tmp_{name}"
        save(str(tmp))
        os.replace(tmp, run_dir / name)
    info = {"timesteps": int(model.num_timesteps), "finished": finished, "time": time.time()}
    tmp = run_dir / "tmp_latest.json"
    tmp.write_text(json.dumps(info))
    os.replace(tmp, run_dir / "latest.json")


class SaveVecNormalize(BaseCallback):
    """Save the observation scaling each time EvalCallback finds a new best model."""

    def __init__(self, path: Path):
        super().__init__()
        self.path = path

    def _on_step(self) -> bool:
        self.model.get_vec_normalize_env().save(str(self.path))
        return True


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--env", default="XLeRobotReach-v0", help="the task to train on")
    p.add_argument("--env-kwargs", default="{}", help='task settings as JSON, e.g. \'{"arm": "right"}\'')
    p.add_argument("--timesteps", type=int, default=2_000_000, help="total environment steps")
    p.add_argument("--n-envs", type=int, default=16, help="environments to run in parallel")
    p.add_argument("--run-name", default=None, help="folder name for this run (default: task and time)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", help="cpu is usually fastest for small networks")
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--n-steps", type=int, default=256, help="steps per environment between updates")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--ent-coef", type=float, default=0.0, help="bonus for random actions; above 0 explores more")
    p.add_argument("--eval-every", type=int, default=50_000, help="steps between evaluations")
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument("--checkpoint-every", type=int, default=250_000)
    p.add_argument("--latest-every", type=int, default=20_000, help="steps between saves of the newest policy")
    p.add_argument("--watch", action="store_true", help="open a window that plays the newest policy live")
    return p.parse_args()


if __name__ == "__main__":
    main()
