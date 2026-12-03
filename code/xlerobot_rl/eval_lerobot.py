"""Run a trained LeRobot policy (for example ACT) on the pick task.

The policy sees what a real XLeRobot gives it: head and left wrist camera
images and the 17 joint values, in the format of lerobot_format.py. It sends
17 motor targets, and the task uses the left arm's targets in joint control
mode, the way the real robot would.

Examples:

    python -m xlerobot_rl.eval_lerobot act_lift_v1              # success rate over 20 episodes
    python -m xlerobot_rl.eval_lerobot act_lift_v1 --video      # also save an MP4

The run name is a lerobot-train output folder in workspace.nosync/checkpoints.
"""

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch

import xlerobot_rl  # noqa: F401  (registers the tasks)
from xlerobot_rl.lerobot_format import CONVENTIONS, LeRobotFormat, load_convention
from xlerobot_rl.record_lerobot import TASKS
from xlerobot_rl.model import WORKSPACE
from xlerobot_rl.utils import RUNS_DIR, write_mp4

VIDEO_SIZE = (240, 320)  # height, width of each tile in the saved video


def main():
    args = parse_args()
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    run_dir = RUNS_DIR / args.run
    policy_dir = run_dir / "checkpoints" / args.checkpoint / "pretrained_model"
    config = PreTrainedConfig.from_pretrained(policy_dir)
    config.device = args.device
    policy = get_policy_class(config.type).from_pretrained(policy_dir, config=config)
    policy.eval()
    preprocess, postprocess = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=str(policy_dir),
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )

    # The cameras and image size come from the policy's inputs. Each image key
    # ends with a camera name in the model, such as head or left_wrist.
    image_keys = [k for k in config.input_features if k.startswith("observation.images.")]
    _, height, width = config.input_features[image_keys[0]].shape

    env = gym.make(
        "XLeRobotPickCube-v0",
        control_mode="joint",
        goal_mode=args.goal,
        control_hz=args.fps,
        randomize=args.randomize,
        cube_yaw=np.radians(args.cube_yaw),
    )
    e = env.unwrapped
    # Use the joint convention of the dataset the policy learned from.
    convention = args.convention or load_convention(training_dataset_root(policy_dir))
    fmt = LeRobotFormat(e.model, convention)
    print(f"joint convention: {convention}")
    renderer = mujoco.Renderer(e.model, height, width)
    video_renderer = mujoco.Renderer(e.model, *VIDEO_SIZE) if args.video else None

    results, frames = [], []
    for episode in range(args.episodes):
        env.reset(seed=args.seed + episode)
        policy.reset()
        start = time.time()
        for _ in range(e.max_steps):
            obs = {"observation.state": torch.from_numpy(fmt.state(e.data))[None], "task": [TASKS[args.goal]]}
            images = {}
            for key in image_keys:
                renderer.update_scene(e.data, camera=key.removeprefix("observation.images."))
                images[key] = renderer.render()
                obs[key] = torch.from_numpy(images[key]).permute(2, 0, 1)[None].float() / 255
            with torch.inference_mode():
                action = postprocess(policy.select_action(preprocess(obs)))[0].cpu().numpy()
            _, _, _, _, info = env.step(fmt.left_arm_command(action))

            if args.video and episode < 3:
                video_renderer.update_scene(e.data, camera="front")
                tiles = [video_renderer.render()] + [images[k] for k in image_keys]
                frames.append(np.concatenate([_resize(t) for t in tiles], axis=1))
        results.append(info["is_success"])
        print(f"episode {episode + 1}: {'success' if info['is_success'] else 'fail'} "
              f"({e.max_steps / (time.time() - start):.0f} steps/s)")

    print(f"{args.run}: success rate {np.mean(results):.0%} over {len(results)} episodes")
    if args.video:
        video_dir = run_dir / "videos"
        video_dir.mkdir(exist_ok=True)
        path = video_dir / f"{args.checkpoint}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        write_mp4(path, frames, fps=e.control_hz)
        print(f"video (front camera, then the policy's cameras): {path}")


def training_dataset_root(policy_dir: Path) -> Path:
    """Return the folder of the dataset a lerobot-train policy learned from.

    train_config.json stores the --dataset.root given to lerobot-train. If it
    is relative, it is relative to workspace.nosync, where the README runs
    lerobot-train from.
    """
    root = Path(json.loads((policy_dir / "train_config.json").read_text())["dataset"]["root"])
    return root if root.is_absolute() else WORKSPACE / root


def _resize(image: np.ndarray) -> np.ndarray:
    from PIL import Image

    if image.shape[:2] == VIDEO_SIZE:
        return image
    return np.asarray(Image.fromarray(image).resize(VIDEO_SIZE[::-1]))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", help="lerobot-train output folder name in workspace.nosync/checkpoints")
    p.add_argument("--checkpoint", default="last", help="checkpoint folder name, e.g. last or 010000")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--goal", default="lift", choices=["lift", "point"], help="must match the dataset")
    p.add_argument("--fps", type=int, default=30, help="must match the dataset")
    p.add_argument("--randomize", action="store_true", help="randomize physics each episode")
    p.add_argument("--cube-yaw", type=float, default=0.0, help="turn each cube by up to this many degrees either way")
    p.add_argument("--device", default="mps", help="mps (the Mac's GPU) or cpu")
    p.add_argument("--video", action="store_true", help="save an MP4 of the first 3 episodes")
    p.add_argument("--seed", type=int, default=10_000, help="first seed; recording uses 0 and up")
    p.add_argument("--convention", default=None, choices=list(CONVENTIONS),
                   help="default: the convention of the dataset the policy learned from")
    return p.parse_args()


if __name__ == "__main__":
    main()
