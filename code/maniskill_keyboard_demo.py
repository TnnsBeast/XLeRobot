"""Run XLeRobot's ManiSkill keyboard demo with the viewer's camera keys turned off.

The demo drives the robot with W/A/S/D, which it reads from its pygame control
window. ManiSkill's 3D viewer (SAPIEN) also flies its camera with W/A/S/D, so
the camera moved whenever the robot drove. This script turns off the viewer's
W/A/S/D camera controls, then runs the repo's demo unchanged.

The mouse still moves the camera in the viewer:
    - Drag with the right button to turn the camera.
    - Drag with the middle button (or two-finger drag with a click) to pan.
    - Scroll to move forward and back.

Run it with the ManiSkill environment:

    ~/Documents/XLeRobot/workspace.nosync/.venv-maniskill/bin/python \\
        ~/Documents/XLeRobot/workspace.nosync/code/maniskill_keyboard_demo.py

Options after the script name go to the demo. For example, --help lists them.
"""

import runpy
import sys
from pathlib import Path

from sapien.utils.viewer.control_window import ControlWindow

# The workspace, found from the venv: this file may be a link into ~/Developer/XLeRobot/code.
WORKSPACE = next((p for p in (Path(sys.prefix).parent, Path(__file__).absolute().parents[1]) if (p / "repos" / "XLeRobot").is_dir()), Path(__file__).absolute().parents[1])
DEMO = WORKSPACE / "repos/XLeRobot/simulation/Maniskill/examples/demo_ctrl_action_ee_keyboard.py"

# The viewer calls this every frame to move its camera with W/A/S/D.
ControlWindow._handle_input_wasd = lambda self: None

runpy.run_path(str(DEMO), run_name="__main__")
