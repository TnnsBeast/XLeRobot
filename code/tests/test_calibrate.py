"""Checks xlerobot_rl.calibrate with fake motor boards: no serial port, nothing moves.

    .venv/bin/python -m pytest code/tests/test_calibrate.py -q
"""
import json

import pytest

from lerobot_robot_xlerobot_2wheels import XLerobot2Wheels, XLerobot2WheelsConfig
from xlerobot_rl.calibrate import HALF_TURN, Calibrator


class FakeBus:
    """Motors that report `self.pos` (raw), shifted by their homing offset like a Feetech servo."""

    is_connected = True

    def __init__(self, motors, start=1000):
        self.motors = motors
        self.actual = dict.fromkeys(motors, start)
        self.homing = dict.fromkeys(motors, 0)
        self.torque_off, self.calibration = set(), None

    def disable_torque(self, motors=None, num_retry=0):
        self.torque_off.update(motors or self.motors)

    def write(self, item, motor, value):
        pass

    def set_half_turn_homings(self, motors):
        self.homing.update({m: self.actual[m] - HALF_TURN for m in motors})
        return {m: self.homing[m] for m in motors}

    def sync_read(self, item, motors, normalize=True, num_retry=0):
        return {m: self.actual[m] - self.homing[m] for m in motors}

    def write_calibration(self, calibration):
        self.calibration = calibration


@pytest.fixture
def setup(tmp_path):
    config = XLerobot2WheelsConfig(id="fake", port1="/dev/null", port2="/dev/null", use_degrees=True,
                                   wheels=False, calibration_dir=tmp_path)
    robot = XLerobot2Wheels(config)
    robot.bus1, robot.bus2 = FakeBus(robot.bus1.motors), FakeBus(robot.bus2.motors)
    messages = []
    return robot, Calibrator(robot, messages.append), messages


def sweep(bus, motors, low, high, calibrator):
    """Moves each joint to low, then high, polling in between, as a person would."""
    for value in (low, high):
        for m in motors:
            bus.actual[m] = value
        calibrator.poll()


def test_ready_lists_both_boards_and_the_head(setup):
    robot, cal, messages = setup
    cal.ready()
    groups = messages[-1]["groups"]
    assert [g["id"] for g in groups] == ["left", "right"]
    assert [j["id"] for j in groups[0]["joints"]] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert [j["id"] for j in groups[1]["joints"]] == [1, 2, 3, 4, 5, 6]


def test_full_flow_saves_lerobots_calibration_file(setup):
    robot, cal, messages = setup
    for group_id, bus in (("left", robot.bus1), ("right", robot.bus2)):
        cal.begin(group_id)
        assert set(bus.motors) <= bus.torque_off          # limp before you touch it
        cal.poll()
        assert messages[-1]["step"] == "middle"
        cal.middle()
        cal.poll()
        assert all(j["pos"] == HALF_TURN for j in messages[-1]["joints"].values())
        sweep(bus, list(bus.motors), 400, 1700, cal)
        joints = messages[-1]["joints"]
        assert all(j["min"] == 400 - 1000 + HALF_TURN and j["max"] == 1700 - 1000 + HALF_TURN for j in joints.values())
        cal.finish()
        assert messages[-1] == {"event": "group_done", "group": group_id}
        assert bus.calibration["right_arm_gripper" if group_id == "right" else "head_motor_2"].range_min == 1447
    cal.save()
    saved = json.loads(robot.calibration_fpath.read_text())
    assert len(saved) == 14 and "base_left_wheel" not in saved
    assert saved["left_arm_elbow_flex"]["homing_offset"] == 1000 - HALF_TURN
    assert messages[-1]["event"] == "saved"


def test_finish_refuses_joints_that_did_not_move(setup):
    robot, cal, messages = setup
    cal.begin("right")
    cal.middle()
    sweep(robot.bus2, ["right_arm_shoulder_pan"], 500, 3000, cal)
    with pytest.raises(ValueError, match="right_arm_elbow_flex"):
        cal.finish()


def test_save_needs_every_board(setup):
    robot, cal, messages = setup
    cal.begin("left")
    cal.middle()
    sweep(robot.bus1, list(robot.bus1.motors), 300, 3000, cal)
    cal.finish()
    with pytest.raises(ValueError, match="Right arm"):
        cal.save()


def test_redo_goes_back_to_the_middle_step(setup):
    robot, cal, messages = setup
    cal.begin("left")
    cal.middle()
    cal.redo()
    cal.poll()
    assert messages[-1]["step"] == "middle"
    with pytest.raises(ValueError):
        cal.finish()


def test_wheels_get_a_full_turn_without_being_moved(tmp_path):
    config = XLerobot2WheelsConfig(id="fake", port1="/dev/null", port2="/dev/null", calibration_dir=tmp_path)
    robot = XLerobot2Wheels(config)
    robot.bus2 = FakeBus(robot.bus2.motors)
    cal = Calibrator(robot, lambda m: None)
    cal.begin("right")
    cal.middle()
    sweep(robot.bus2, list(robot.right_arm_motors), 300, 3000, cal)
    cal.finish()
    wheel = robot.bus2.calibration["base_left_wheel"]
    assert (wheel.range_min, wheel.range_max, wheel.homing_offset) == (0, 4095, 0)
