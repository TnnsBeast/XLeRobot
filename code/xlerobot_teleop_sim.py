"""Run one of XLeRobot's real-robot control scripts on the simulated robot.

XLeRobot's example scripts (repos/XLeRobot/software/examples/) create the
real robot with `XLerobot(XLerobotConfig(...))`. This launcher swaps in the
simulated `xlerobot_sim` robot, then runs the script unchanged. So you can
practice with the same keyboard controls you'll use on the real robot.

Example, with the keyboard script:

    python code/xlerobot_teleop_sim.py \\
        repos/XLeRobot/software/examples/4_xlerobot_teleop_keyboard.py

Run it from workspace.nosync with the workspace environment. A window shows
the simulated robot. The script reads keys with LeRobot's keyboard
teleoperator, which reads keys system-wide. The first time, macOS may ask
you to allow your terminal to monitor input (System Settings > Privacy &
Security > Input Monitoring). The script prints its controls. Press Ctrl+C to
stop.

The simulated base doesn't move, so base keys do nothing.
"""

import os
import runpy
import sys
from pathlib import Path

import lerobot_robot_xlerobot as real
from lerobot_robot_xlerobot_sim import XLerobotSim, XLerobotSimConfig


def _script_fps(argv: list[str], default: int = 50) -> int:
    """Read the script's --fps option, so simulated time keeps pace with its loop."""
    for i, arg in enumerate(argv):
        if arg.startswith("--fps="):
            return int(arg.split("=", 1)[1])
        if arg == "--fps" and i + 1 < len(argv):
            return int(argv[i + 1])
    return default


class SimXLerobot(XLerobotSim):
    """xlerobot_sim with the one extra method XLeRobot's scripts call."""

    def _from_keyboard_to_base_action(self, pressed_keys):
        return {}  # the simulated base stays still


def sim_config(**kwargs):
    """Stand in for XLerobotConfig. Ports and cameras don't apply to the simulator."""
    return XLerobotSimConfig(
        id=kwargs.get("id"),
        fps=FPS,
        episode_seconds=3600,  # no automatic resets while you drive
        show_viewer=True,
    )


if len(sys.argv) < 2:
    raise SystemExit(__doc__)
script, script_args = sys.argv[1], sys.argv[2:]
FPS = _script_fps(script_args)

# XLeRobot's scripts open the Rerun viewer, whose `rerun` command sits next to
# this Python. Put that folder on PATH, in case the environment isn't activated.
os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"

real.XLerobot = SimXLerobot
real.XLerobotConfig = sim_config
sys.argv = [script, *script_args]
runpy.run_path(script, run_name="__main__")
