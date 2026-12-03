"""Motor calibration for XLeRobot Control: the app drives it, one JSON message per line.

    python -u -m xlerobot_rl.calibrate --robot-type xlerobot_2wheels \\
        --robot-kwargs '{"id": "xlerobot", "port1": "...", "port2": "...", "wheels": false}'

It does what the robot's own calibrate() does, without questions in a terminal. For
each motor board (a "group"): the motors go limp; you hold the joints at the middle
pose and the tool makes that each motor's middle; then you move every joint from stop
to stop while it records the range. Last, it saves LeRobot's calibration file, the
same file lerobot-calibrate writes.

Lines it prints start with "@calib " and a JSON object:
    {"event": "ready", "groups": [{"id", "title", "joints": [{"motor", "id"}]}], "file": path}
    {"event": "joints", "group", "step": "middle" or "range",
     "joints": {motor: {"pos": raw, "min": raw, "max": raw}}}    about 10 times a second
    {"event": "group_done", "group"}
    {"event": "saved", "file": path}
    {"event": "error", "message": text}
Commands it reads, one JSON object per line:
    {"action": "begin", "group": id}   motors limp, start sending positions
    {"action": "middle"}               the present pose becomes the middle; ranges start
    {"action": "redo"}                 back to the middle step for this group
    {"action": "finish"}               write this group's calibration to its motors
    {"action": "save"}                 write the calibration file (every group finished)
    {"action": "quit"}
Raw positions run 0 to 4095 per turn; after the middle step, the middle is 2047.
"""

import argparse
import json
import queue
import signal
import sys
import threading
import time
from dataclasses import dataclass, field

FULL_TURN = 4095
HALF_TURN = 2047


@dataclass
class Group:
    id: str
    title: str
    bus: object
    motors: list            # moved by hand
    full_turn: list = field(default_factory=list)  # wheels: whole turn, no homing


def groups_for(robot) -> list[Group]:
    """The robot's motor boards, in the order the app calibrates them."""
    groups = []
    if hasattr(robot, "bus1"):
        groups.append(Group("left", "Left arm and head", robot.bus1,
                            list(robot.left_arm_motors) + list(getattr(robot, "head_motors", []))))
    if hasattr(robot, "bus2"):
        groups.append(Group("right", "Right arm", robot.bus2, list(robot.right_arm_motors),
                            list(getattr(robot, "base_motors", []))))
    if not groups:
        raise SystemExit(f"Don't know the motor boards of {type(robot).__name__}.")
    return groups


class Calibrator:
    def __init__(self, robot, emit):
        self.robot = robot
        self.emit = emit
        self.groups = {g.id: g for g in groups_for(robot)}
        self.done: dict[str, dict] = {}
        self.group: Group | None = None
        self.step = None
        self.homing: dict[str, int] = {}
        self.mins: dict[str, int] = {}
        self.maxes: dict[str, int] = {}

    def ready(self):
        self.emit({"event": "ready", "file": str(self.robot.calibration_fpath),
                   "groups": [{"id": g.id, "title": g.title,
                               "joints": [{"motor": m, "id": g.bus.motors[m].id} for m in g.motors]}
                              for g in self.groups.values()]})

    def begin(self, group_id):
        from lerobot.motors.feetech import OperatingMode

        group = self.groups[group_id]
        group.bus.disable_torque(group.motors + group.full_turn)
        for motor in group.motors:
            group.bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)
        self.group, self.step = group, "middle"
        self.mins, self.maxes = {}, {}

    def middle(self):
        group = self._active()
        self.homing = group.bus.set_half_turn_homings(group.motors)
        self.homing.update(dict.fromkeys(group.full_turn, 0))
        start = self._positions()
        self.mins, self.maxes = dict(start), dict(start)
        self.step = "range"

    def redo(self):
        self._active()
        self.step = "middle"
        self.mins, self.maxes = {}, {}

    def poll(self):
        """Reads the positions, widens the ranges, and sends them to the app."""
        if self.group is None:
            return
        positions = self._positions()
        if self.step == "range":
            for motor, pos in positions.items():
                self.mins[motor] = min(self.mins[motor], pos)
                self.maxes[motor] = max(self.maxes[motor], pos)
        self.emit({"event": "joints", "group": self.group.id, "step": self.step,
                   "joints": {m: {"pos": p, "min": self.mins.get(m, p), "max": self.maxes.get(m, p)}
                              for m, p in positions.items()}})

    def finish(self):
        from lerobot.motors import MotorCalibration

        group = self._active()
        if self.step != "range":
            raise ValueError("Hold the middle pose and record it first.")
        still = [m for m in group.motors if self.mins[m] == self.maxes[m]]
        if still:
            raise ValueError("These joints didn't move: " + ", ".join(still) + ". Move each one from stop to stop.")
        calibration = {}
        for motor in group.motors + group.full_turn:
            low, high = (0, FULL_TURN) if motor in group.full_turn else (self.mins[motor], self.maxes[motor])
            calibration[motor] = MotorCalibration(id=group.bus.motors[motor].id, drive_mode=0,
                                                  homing_offset=self.homing[motor], range_min=low, range_max=high)
        group.bus.write_calibration(calibration)
        self.done[group.id] = calibration
        self.emit({"event": "group_done", "group": group.id})
        self.group, self.step = None, None

    def save(self):
        missing = [g for g in self.groups if g not in self.done]
        if missing:
            raise ValueError("Calibrate these first: " + ", ".join(self.groups[g].title for g in missing))
        self.robot.calibration = {name: cal for group in self.done.values() for name, cal in group.items()}
        self.robot._save_calibration()
        self.emit({"event": "saved", "file": str(self.robot.calibration_fpath)})

    def _active(self) -> Group:
        if self.group is None:
            raise ValueError("Start a group first.")
        return self.group

    def _positions(self):
        group = self.group
        return group.bus.sync_read("Present_Position", group.motors, normalize=False, num_retry=3)


def make_robot(robot_type: str, kwargs: dict):
    from lerobot.robots.config import RobotConfig
    from lerobot.robots.utils import make_robot_from_config
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()
    return make_robot_from_config(RobotConfig.get_choice_class(robot_type)(**kwargs))


def emit(message: dict) -> None:
    print("@calib " + json.dumps(message), flush=True)


def read_commands(commands: queue.Queue) -> None:
    for line in sys.stdin:
        line = line.strip()
        if line:
            commands.put(line)
    commands.put('{"action": "quit"}')  # the app went away


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--robot-type", required=True)
    p.add_argument("--robot-kwargs", default="{}", help="robot config settings as JSON")
    p.add_argument("--rate", type=float, default=10, help="position messages per second")
    args = p.parse_args(argv)

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        robot = make_robot(args.robot_type, json.loads(args.robot_kwargs))
        calibrator = Calibrator(robot, emit)
        for group in calibrator.groups.values():
            group.bus.connect()  # checks that every motor of the board answers
    except Exception as e:
        text = str(e).strip()
        if "Could not connect on port" in text:
            port = text.split("'")[1] if "'" in text else "a motor board"
            text = (f"Couldn't open {port}. Close any other program that uses it, such as a calibration "
                    "in Terminal or a running teleop session, and check the board's USB cable and power.")
        emit({"event": "error", "message": f"Couldn't reach the motors. {text}"})
        return 1

    commands: queue.Queue = queue.Queue()
    threading.Thread(target=read_commands, args=(commands,), daemon=True).start()
    calibrator.ready()
    actions = {"begin": None, "middle": calibrator.middle, "redo": calibrator.redo,
               "finish": calibrator.finish, "save": calibrator.save}
    try:
        while True:
            try:
                line = commands.get(timeout=1 / args.rate)
            except queue.Empty:
                line = None
            if line is not None:
                try:
                    command = json.loads(line)
                    action = command.get("action")
                    if action == "quit":
                        break
                    if action == "begin":
                        calibrator.begin(command["group"])
                    elif action in actions:
                        actions[action]()
                    else:
                        raise ValueError(f"Unknown command {action!r}")
                except Exception as e:
                    emit({"event": "error", "message": str(e)})
            try:
                calibrator.poll()
            except Exception as e:
                emit({"event": "error", "message": f"Couldn't read the motors: {e}"})
                time.sleep(0.5)
    finally:
        for group in calibrator.groups.values():
            try:
                group.bus.disconnect(disable_torque=False)  # they are limp already
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
