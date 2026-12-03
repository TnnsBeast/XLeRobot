"""Checks the xlerobot_2wheels robot code with fake motor boards: no serial port, nothing moves.

    .venv/bin/python -m pytest code/tests/test_xlerobot_2wheels.py -q

Covers the step limit (max_relative_target, XLeRobot issue #166) and running
without the wheel servos (wheels=False). Every fake motor reports 10.0.
"""
import json

import pytest

from lerobot_robot_xlerobot_2wheels import XLerobot2Wheels, XLerobot2WheelsConfig

ACTION = {"left_arm_shoulder_pan.pos": 30.0, "right_arm_gripper.pos": 12.0, "head_motor_1.pos": 0.0,
          "x.vel": 0.1, "theta.vel": 0.0}


class FakeBus:
    is_connected = True

    def __init__(self, motors):
        self.motors = motors
        self.reads, self.writes = [], []
        self.events = []  # register writes and torque changes, in order

    def sync_read(self, item, motors, **kwargs):
        self.reads.append((item, list(motors)))
        return {m: 10.0 for m in motors}

    def sync_write(self, item, values, **kwargs):
        self.writes.append((item, dict(values)))
        self.events.append(("sync_write", item, tuple(values)))

    def write(self, item, motor, value):
        self.events.append(("write", item, motor))

    def configure_motors(self):
        pass

    def disable_torque(self, motors=None, num_retry=0):
        self.events.append(("torque", False))

    def enable_torque(self, motors=None, num_retry=0):
        self.events.append(("torque", True))


def make_robot(cap=5, wheels=True):
    # The app sends its settings as JSON, so the cap arrives as an int such as 5.
    kwargs = json.loads(json.dumps({"id": "fake_test", "port1": "/dev/null", "port2": "/dev/null",
                                    "use_degrees": True, "max_relative_target": cap, "wheels": wheels}))
    robot = XLerobot2Wheels(XLerobot2WheelsConfig(**kwargs))
    robot.bus1 = FakeBus(robot.bus1.motors)
    robot.bus2 = FakeBus(robot.bus2.motors)
    return robot


def test_int_cap_limits_jumps_and_keeps_small_moves():
    sent = make_robot(5).send_action(ACTION)
    assert sent["left_arm_shoulder_pan.pos"] == 15.0
    assert sent["head_motor_1.pos"] == 5.0
    assert sent["right_arm_gripper.pos"] == 12.0


def test_no_cap_sends_targets_unchanged():
    assert make_robot(None).send_action(ACTION)["left_arm_shoulder_pan.pos"] == 30.0


def test_base_only_action_drives_the_wheels():
    robot = make_robot(5)
    robot.send_action({"x.vel": 0.1, "theta.vel": 0.0})
    assert any(item == "Goal_Velocity" for item, _ in robot.bus2.writes)


@pytest.mark.parametrize("wheels", [True, False])
def test_features_are_the_same_with_or_without_wheels(wheels):
    robot = make_robot(wheels=wheels)
    assert "x.vel" in robot.action_features and "theta.vel" in robot.action_features
    assert len(robot.action_features) == 16


def test_without_wheels_port2_has_only_the_right_arm():
    robot = make_robot(wheels=False)
    assert sorted(m.id for m in robot.bus2.motors.values()) == [1, 2, 3, 4, 5, 6]
    assert robot.base_motors == []
    assert sorted(m.id for m in robot.bus1.motors.values()) == [1, 2, 3, 4, 5, 6, 7, 8]


def test_without_wheels_observation_reports_zero_speed_and_reads_no_wheels():
    robot = make_robot(wheels=False)
    robot.cameras = {}
    obs = robot.get_observation()
    assert obs["x.vel"] == 0.0 and obs["theta.vel"] == 0.0
    assert obs["right_arm_gripper.pos"] == 10.0
    assert all(item != "Present_Velocity" for item, _ in robot.bus2.reads)


def test_without_wheels_drive_commands_are_ignored_and_arms_still_move():
    robot = make_robot(wheels=False)
    sent = robot.send_action(ACTION)
    assert all(item != "Goal_Velocity" for item, _ in robot.bus2.writes)
    assert sent["x.vel"] == 0.0
    assert sent["left_arm_shoulder_pan.pos"] == 15.0
    robot.stop_base()  # must not write to the missing wheels
    assert all(item != "Goal_Velocity" for item, _ in robot.bus2.writes)



@pytest.mark.parametrize("wheels", [True, False])
def test_configure_holds_each_joint_where_it_is_before_torque_turns_on(wheels):
    robot = make_robot(wheels=wheels)
    robot.configure()
    for bus, motors in ((robot.bus1, robot.left_arm_motors + robot.head_motors), (robot.bus2, robot.right_arm_motors)):
        goal = next(i for i, e in enumerate(bus.events) if e[:2] == ("sync_write", "Goal_Position"))
        torque_on = bus.events.index(("torque", True))
        assert goal < torque_on
        assert set(bus.events[goal][2]) == set(motors)
