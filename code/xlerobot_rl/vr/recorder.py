"""Record teleop episodes as a LeRobot dataset, started and stopped from the headset.

The dataset gets the robot's own features: joint values as
observation.state, every camera as a video, and the 17 (or 16) values sent
to the motors as the action. That's the same layout lerobot-record writes,
so lerobot-train reads it directly.

Datasets go to workspace.nosync/datasets/<name>/.
"""

import shutil
import time

from xlerobot_rl.lerobot_format import save_convention
from xlerobot_rl.utils import DATASETS_DIR


class Recorder:
    def __init__(self, name: str, task: str, fps: int, robot, convention: str,
                 overwrite: bool = False, resume: bool = False, streaming_encoding: bool = True):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.utils.feature_utils import hw_to_dataset_features

        self.task = task
        self.root = DATASETS_DIR / name
        self.features = {
            **hw_to_dataset_features(robot.action_features, "action"),
            **hw_to_dataset_features(robot.observation_features, "observation", use_video=True),
        }
        repo_id = f"local/{name}"
        if self.root.exists() and resume:
            self.dataset = LeRobotDataset.resume(repo_id, root=self.root, streaming_encoding=streaming_encoding)
        else:
            if self.root.exists():
                if not overwrite:
                    raise SystemExit(f"{self.root} already exists. Pass --resume to add to it or --overwrite to replace it.")
                shutil.rmtree(self.root)
            self.dataset = LeRobotDataset.create(
                repo_id=repo_id,
                fps=fps,
                features=self.features,
                root=self.root,
                robot_type=robot.name,
                use_videos=True,
                # Encode the videos while recording, so saving an episode
                # takes a fraction of a second (0.16 s for 300 frames) instead of
                # holding the arms still for several seconds.
                streaming_encoding=streaming_encoding,
            )
            save_convention(self.root, convention)
        self.saved = self.dataset.meta.total_episodes
        self.active = False
        self.busy = False
        self.frames = 0
        self._started = 0.0

    @property
    def seconds(self) -> float:
        return time.monotonic() - self._started if self.active else 0.0

    def start(self) -> str:
        if self.active:
            return "Already recording."
        self.active = True
        self.frames = 0
        self._started = time.monotonic()
        return f"Recording episode {self.saved + 1}."

    def add(self, observation: dict, action: dict):
        from lerobot.utils.feature_utils import build_dataset_frame

        frame = {
            **build_dataset_frame(self.features, observation, "observation"),
            **build_dataset_frame(self.features, action, "action"),
            "task": self.task,
        }
        self.dataset.add_frame(frame)
        self.frames += 1

    def save(self) -> str:
        if not self.active:
            return "Not recording."
        self.active = False
        if self.frames == 0:
            return "The episode had no frames."
        self.busy = True
        try:
            self.dataset.save_episode(parallel_encoding=False)
        finally:
            self.busy = False
        self.saved += 1
        return f"Saved episode {self.saved} ({self.frames} frames)."

    def discard(self) -> str:
        if not self.active:
            return "Not recording."
        self.active = False
        self.dataset.clear_episode_buffer()
        return "Episode thrown away."

    def close(self):
        if self.active:
            self.discard()
            print("The episode in progress was thrown away.")
        self.dataset.finalize()

    def status(self) -> dict:
        return {
            "enabled": True,
            "active": self.active,
            "busy": self.busy,
            "seconds": round(self.seconds, 1),
            "episode": self.saved + 1,
            "saved": self.saved,
            "task": self.task,
        }


NOT_RECORDING_STATUS = {"enabled": False, "active": False, "busy": False, "seconds": 0.0, "episode": 0, "saved": 0, "task": ""}
