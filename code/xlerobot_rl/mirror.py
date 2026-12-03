"""Show a robot's joint positions on the simulated XLeRobot, live.

Use this when the kit arrives, to check the joint conventions in
lerobot_format.py. It reads the real robot's 17 joint values through LeRobot,
converts them to sim angles, and poses the simulated robot to match. Move a
real arm, by hand or with a teleop script, and watch the window. If a sim
joint moves the other way, or sits at a different angle, fix that joint's
sign or offset in CONVENTIONS["xlerobot"].

Example with the real robot (use the ports from XLeRobot's setup guide):

    python -m xlerobot_rl.mirror --robot-type xlerobot \\
        --robot-kwargs '{"port1": "/dev/tty.usbmodemXXXX", "port2": "/dev/tty.usbmodemYYYY", "use_degrees": true}'

Add --torque-off to turn the arm motors off, so you can move the arms by
hand. The arms then fall under their own weight, so hold them first.

The text in the window lists each joint's value from the robot and the sim
angle it maps to. Close the window or press Ctrl+C to stop.
"""

import argparse
import json
import time

import mujoco
import numpy as np

from xlerobot_rl.lerobot_format import CONVENTIONS, DEFAULT_CONVENTION, FEATURE_NAMES, SIM_JOINTS, real_to_sim_units
from xlerobot_rl.model import build_model
from xlerobot_rl.robot_connect import connect_robot


def main():
    args = parse_args()
    import glfw
    import mujoco_viewer
    from lerobot.robots.config import RobotConfig
    from lerobot.robots.utils import make_robot_from_config
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()
    config = RobotConfig.get_choice_class(args.robot_type)(**json.loads(args.robot_kwargs))
    robot = make_robot_from_config(config)
    connect_robot(robot)  # restores the calibration without asking in the terminal
    if args.torque_off:
        for bus in (getattr(robot, "bus1", None), getattr(robot, "bus2", None)):
            if bus is not None:
                bus.disable_torque()

    model = build_model(table=True)
    data = mujoco.MjData(model)
    qpos_idx = np.array([model.jnt_qposadr[model.joint(n).id] for n in SIM_JOINTS])
    glfw.init()
    if not glfw.get_monitors():
        raise SystemExit("No screen found (are the displays asleep?).")
    from xlerobot_rl.viewer_compat import make_viewer_compatible

    make_viewer_compatible()
    viewer = mujoco_viewer.MujocoViewer(model, data, hide_menus=True)
    viewer.cam.lookat[:] = [0.0, 0.3, 0.9]
    viewer.cam.distance = 1.4
    viewer.cam.azimuth = 90.0
    viewer.cam.elevation = -20.0

    print(f"Mirroring {args.robot_type} with the {args.convention} convention. Close the window to stop.")
    try:
        while viewer.is_alive:
            start = time.time()
            observation = robot.get_observation()
            values = np.array([observation[name] for name in FEATURE_NAMES[:14]], dtype=np.float64)
            sim = real_to_sim_units(values, args.convention)
            data.qpos[qpos_idx] = sim
            mujoco.mj_kinematics(model, data)  # pose only; no physics
            viewer._overlay[mujoco.mjtGridPos.mjGRID_TOPRIGHT] = [
                "\n".join(
                    f"{name.removesuffix('.pos'):26s} {value:7.1f}   sim {np.degrees(angle):7.1f} deg"
                    for name, value, angle in zip(FEATURE_NAMES[:14], values, sim)
                ),
                "",
            ]
            viewer.render()
            time.sleep(max(0.0, 1 / 30 - (time.time() - start)))
    finally:
        robot.disconnect()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--robot-type", default="xlerobot", help="a LeRobot robot type, e.g. xlerobot or xlerobot_sim")
    p.add_argument("--robot-kwargs", default="{}", help="robot config settings as JSON")
    p.add_argument("--convention", default=DEFAULT_CONVENTION, choices=list(CONVENTIONS))
    p.add_argument("--torque-off", action="store_true", help="turn the arm motors off to move the arms by hand")
    return p.parse_args()


if __name__ == "__main__":
    main()
