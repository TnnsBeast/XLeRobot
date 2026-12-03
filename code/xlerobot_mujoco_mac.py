"""Run the XLeRobot MuJoCo keyboard demo on a Mac.

This script reuses the controller in the XLeRobot repo
(simulation/mujoco/xlerobot_mujoco.py) and changes two things:

1. The base keys. The repo uses Home, End, Delete, Page Down, Insert and
   Page Up. Mac keyboards have no Insert key, and most have no Home, End or
   Page keys. This script uses the arrow keys and Z/X instead.
2. The viewer shortcuts. The viewer toggles a display mode when you release
   W, E, I, J or O (for example, W turns on wireframe). Those keys also move
   the arms, so this script stops the viewer from seeing any control key.

Run it with the workspace environment active:

    python code/xlerobot_mujoco_mac.py
"""

import sys
import time
from pathlib import Path

import glfw
import mujoco
import numpy as np

# The workspace, found from the venv: this file may be a link into ~/Developer/XLeRobot/code.
WORKSPACE = next((p for p in (Path(sys.prefix).parent, Path(__file__).absolute().parents[1]) if (p / "repos" / "XLeRobot").is_dir()), Path(__file__).absolute().parents[1])
SIM_DIR = WORKSPACE / "repos" / "XLeRobot" / "simulation" / "mujoco"
sys.path.insert(0, str(SIM_DIR))

from xlerobot_mujoco import XLeRobotController  # noqa: E402

# The repo's names for the base keys, mapped to the keys this script uses.
BASE_KEYS = {
    "home": glfw.KEY_UP,  # forward
    "end": glfw.KEY_DOWN,  # backward
    "delete": glfw.KEY_LEFT,  # move left
    "page_down": glfw.KEY_RIGHT,  # move right
    "insert": glfw.KEY_Z,  # turn left
    "page_up": glfw.KEY_X,  # turn right
}

# The arm keys are the same as in the repo.
ARM_KEYS = {name: getattr(glfw, f"KEY_{name.upper()}") for name in "qawsedujikol"}

HELP_TEXT = (
    "BASE       Up/Down: forward/back   Left/Right: move sideways   Z/X: turn\n"
    "LEFT ARM   q/a: joint 1   w/s: joint 2   e/d: joint 3\n"
    "RIGHT ARM  u/j: joint 1   i/k: joint 2   o/l: joint 3\n"
    "Esc: quit   H: hide left menu   Tab: switch camera\n"
)

# Actuators 3 to 14 drive the arm joints. Actuators 0 to 2 drive the base,
# and 15 to 17 drive the wheels.
ARM_ACTUATORS = slice(3, 15)

# How fast an arm joint moves while you hold its key, in rad/s.
ARM_SPEED = 1.0
# The repo moves an arm joint this far on each physics step.
REPO_ARM_STEP = 0.005

# If the simulation falls behind real time by more than this many physics
# steps (for example, while you drag the window), it skips ahead instead of
# trying to catch up.
MAX_STEPS_PER_FRAME = 50


class MacController(XLeRobotController):
    def __init__(self, mjcf_path):
        super().__init__(mjcf_path)
        self.key_map = {**BASE_KEYS, **ARM_KEYS}

        control_keys = set(self.key_map.values())
        viewer_callback = self.viewer._key_callback

        def key_callback(window, key, scancode, action, mods):
            # Send only the keys this script doesn't use to the viewer.
            if key not in control_keys:
                viewer_callback(window, key, scancode, action, mods)

        # Keep a reference so Python doesn't garbage-collect the callback.
        self._key_callback = key_callback
        glfw.set_key_callback(self.viewer.window, key_callback)

        # The joint limits for each arm actuator, used to clamp the commands.
        joint_ids = self.model.actuator_trnid[ARM_ACTUATORS, 0]
        self.arm_low = self.model.jnt_range[joint_ids, 0]
        self.arm_high = self.model.jnt_range[joint_ids, 1]

    def update_reference(self):
        before = self.qCmd[ARM_ACTUATORS].copy()
        super().update_reference()
        # The repo moves an arm joint 0.005 rad per physics step. In real
        # time that is 2.5 rad/s, which is too fast to control with keys,
        # so scale the change to ARM_SPEED.
        scale = ARM_SPEED * self.model.opt.timestep / REPO_ARM_STEP
        arm = before + (self.qCmd[ARM_ACTUATORS] - before) * scale
        # The repo also lets an arm command grow past the joint limit while
        # you hold a key. Then the opposite key does nothing until the
        # command comes back into range. Clamping the command fixes this.
        self.qCmd[ARM_ACTUATORS] = np.clip(arm, self.arm_low, self.arm_high)

    def run(self):
        # The repo runs one 2 ms physics step per frame, and each frame waits
        # for the display to refresh. That makes the simulation run at 10%
        # of real speed or less. This loop runs enough physics steps between
        # frames for simulated time to keep up with real time.
        print("Starting XLeRobot simulation. Press Esc in the window to quit.")
        timestep = self.model.opt.timestep
        wall_start = time.time()
        sim_start = self.data.time

        while self.viewer.is_alive:
            lag = (time.time() - wall_start) - (self.data.time - sim_start)
            steps = int(lag / timestep)
            if steps > MAX_STEPS_PER_FRAME:
                # Drop the extra lag so the simulation doesn't try to catch up.
                steps = MAX_STEPS_PER_FRAME
                wall_start += lag - steps * timestep

            for _ in range(steps):
                self.update_feedback()
                self.update_keyboards()
                self.update_reference()
                self.update_control()
                mujoco.mj_step(self.model, self.data)

            self.render_ui()
            if steps == 0:
                time.sleep(0.001)

        self.cleanup()

    def update_keyboards(self):
        window = self.viewer.window
        if window is None:
            return
        for name, key in self.key_map.items():
            self.key_states[name] = glfw.get_key(window, key) == glfw.PRESS

    def render_ui(self):
        # Same as the repo's render_ui, but with this script's key help.
        now = time.time()
        if now - self.last_render_time >= self.render_interval:
            self.last_render_time = now
            self.viewer.cam = self.camera
            self.viewer._overlay[mujoco.mjtGridPos.mjGRID_TOPLEFT] = [
                f"Time: {self.data.time:.3f} sec",
                "",
            ]
            self.viewer._overlay[mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT] = [
                HELP_TEXT
                + f"\nBase velocity command:  [{self.qdCmd[0]:.2f}, {self.qdCmd[1]:.2f}, {self.qdCmd[2]:.2f}]"
                + f"\nBase velocity measured: [{self.qdFb[0]:.2f}, {self.qdFb[1]:.2f}, {self.qdFb[2]:.2f}]"
                + f"\nLeft arm joints:  [{self.qCmd[3]:.2f}, {self.qCmd[4]:.2f}, {self.qCmd[5]:.2f}]"
                + f"\nRight arm joints: [{self.qCmd[9]:.2f}, {self.qCmd[10]:.2f}, {self.qCmd[11]:.2f}]",
                "",
            ]
            self.viewer.render()


def main():
    try:
        MacController(str(SIM_DIR / "scene.xml")).run()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
