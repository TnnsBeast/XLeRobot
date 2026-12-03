"""Tests for the Mac side of Vision Pro teleop (xlerobot_rl/vr).

    .venv/bin/python -m pytest code/tests/test_vr.py -q

The full loop with the simulator is checked by `python -m xlerobot_rl.vr.selftest`.
"""

import asyncio
import json
import socket
import time

import numpy as np
import pytest

from xlerobot_rl.ik import POINT_AXIS
from xlerobot_rl.lerobot_format import FEATURE_NAMES
from xlerobot_rl.vr import protocol
from xlerobot_rl.vr import synthetic as S
from xlerobot_rl.vr.hands import parse_hands
from xlerobot_rl.vr.retarget import MAX_JOINT_SPEED, REACH, TeleopController
from xlerobot_rl.vr.server import TeleopServer
from xlerobot_rl.vr.teleop import build_action

DT = 1 / 30
LEFT = np.array([-0.2, 0.9, -0.35])
RIGHT = np.array([0.2, 0.9, -0.35])


# Protocol


def test_json_and_video_round_trip():
    async def go():
        reader = asyncio.StreamReader()
        reader.feed_data(protocol.encode_json({"type": "ping", "id": 3}))
        reader.feed_data(protocol.encode_video("head", 7, b"\xff\xd8jpeg", 640, 480, 12.5))
        reader.feed_eof()
        kind, payload = await protocol.read_message(reader)
        assert kind == protocol.KIND_JSON and json.loads(payload) == {"type": "ping", "id": 3}
        kind, payload = await protocol.read_message(reader)
        header, jpeg = protocol.decode_video(payload)
        assert kind == protocol.KIND_VIDEO and jpeg == b"\xff\xd8jpeg"
        assert header == {"camera": "head", "seq": 7, "w": 640, "h": 480, "t": 12.5}

    asyncio.run(go())


def test_rejects_huge_message():
    async def go():
        reader = asyncio.StreamReader()
        reader.feed_data((protocol.MAX_MESSAGE + 1).to_bytes(4, "big") + b"\x01")
        with pytest.raises(protocol.ProtocolError):
            await protocol.read_message(reader)

    asyncio.run(go())


def test_matrix_order_is_column_major():
    m = np.eye(4)
    m[:3, 3] = (1, 2, 3)
    values = protocol.matrix_to_list(m)
    assert values[12:15] == [1, 2, 3]
    assert np.allclose(protocol.matrix_from_list(values), m)


# Hands


def frame(left=LEFT, right=RIGHT, head=None, left_rot=S.PALM_DOWN, right_rot=S.PALM_DOWN, **shape):
    head = S.head_matrix() if head is None else head
    message = S.hands_message(0, 0.0, head, S.hand_message(left, left_rot, "left", **shape),
                              S.hand_message(right, right_rot, "right", **shape))
    return parse_hands(json.loads(json.dumps(message)))  # through JSON, like the real link


def test_hand_measurements():
    hands = frame(pinch=0.05)
    for side in ("left", "right"):
        hand = hands.hand(side)
        assert hand.pinch == pytest.approx(0.05, abs=0.001)
        assert np.allclose(hand.palm, LEFT if side == "left" else RIGHT, atol=1e-3)
        rotation = hand.frame(side)
        assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
        assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-6)
        assert rotation[:, 0] @ [1, 0, 0] > 0.99  # right points right for both hands, palm down
    assert frame(closure=0.0).right.openness > 1.7
    assert frame(closure=1.0).right.openness < 1.0


# Controller


class Driver:
    """Steps a controller with synthetic hands and tracks the time."""

    def __init__(self):
        self.controller = TeleopController()
        self.controller.sync(self.controller.home_targets())
        self.t = 0.0

    def run(self, steps=60, **pose):
        for _ in range(steps):
            self.t += DT
            self.controller.update(frame(**pose), (0.0, 0.0), self.t, DT)

    def grip(self, side):
        arm = self.controller.arms[side]
        return arm.ik.forward(self.controller.qpos, arm.q)[0]

    def engage(self):
        self.controller.handle_command({"action": "engage", "arm": "both"}, frame())
        self.run(5)


def test_directions_follow_the_users_view():
    d = Driver()
    d.engage()
    start = {s: d.grip(s) for s in ("left", "right")}
    scale = d.controller.options.scale
    # Hand right, forward (-z in ARKit) and up (+y) become robot +x, +y and +z.
    for hand_move, robot_axis in (([0.1, 0, 0], 0), ([0, 0, -0.1], 1), ([0, 0.1, 0], 2)):
        move = np.array(hand_move)
        d.run(60, left=LEFT + move, right=RIGHT + move)
        for side in ("left", "right"):
            delta = d.grip(side) - start[side]
            assert delta[robot_axis] == pytest.approx(0.1 * scale, abs=0.01), (hand_move, side, delta)
        d.run(60)


def test_directions_follow_head_yaw_at_engage():
    # Facing left (yaw 90 degrees), "forward" for the user is ARKit -x.
    d = Driver()
    head = S.head_matrix(yaw=np.pi / 2)
    d.controller.handle_command({"action": "engage", "arm": "right"}, frame(head=head))
    d.run(5, head=head)
    start = d.grip("right")
    d.run(60, head=head, right=RIGHT + [-0.1, 0, 0])
    delta = d.grip("right") - start
    assert delta[1] == pytest.approx(0.08, abs=0.01)  # robot forward


def test_hand_roll_turns_the_wrist_roll():
    d = Driver()
    d.engage()
    before = d.controller.arms["right"].q.copy()
    rolled = S.rotation_about([0, 0, -1], np.radians(30)) @ S.PALM_DOWN
    d.run(60, right_rot=rolled)
    change = np.degrees(d.controller.arms["right"].q - before)
    assert abs(change[4]) == pytest.approx(30, abs=4)
    assert np.all(np.abs(change[:4]) < 10)


def test_pinch_sets_the_gripper():
    d = Driver()
    d.engage()
    d.run(40, pinch=0.012)
    assert d.controller.arms["right"].gripper < 3
    d.run(40, pinch=0.09)
    assert d.controller.arms["right"].gripper > 97


def test_middle_finger_gesture_toggles_engage():
    d = Driver()
    d.run(20, middle_touch=True, pinch=0.06)  # 0.67 s, longer than the 0.4 s hold
    assert all(arm.engaged for arm in d.controller.arms.values())
    d.run(20, middle_touch=True, pinch=0.06)  # still held: no second toggle
    assert all(arm.engaged for arm in d.controller.arms.values())
    d.run(5)  # let go
    d.run(20, middle_touch=True, pinch=0.06)
    assert not any(arm.engaged for arm in d.controller.arms.values())


def test_lost_hand_holds_then_continues_without_a_jump():
    d = Driver()
    d.engage()
    d.run(30, right=RIGHT + [0.05, 0, 0])
    held = d.grip("right")
    # ARKit loses the hand while it moves 10 cm further.
    for _ in range(30):
        d.t += DT
        message = S.hands_message(0, d.t, S.head_matrix(), S.hand_message(LEFT, side="left"),
                                  S.hand_message(RIGHT + [0.15, 0, 0], tracked=False))
        d.controller.update(parse_hands(message), (0, 0), d.t, DT)
    assert np.allclose(d.grip("right"), held, atol=1e-6)
    d.run(10, right=RIGHT + [0.15, 0, 0])  # back, at a new spot: no jump
    assert np.linalg.norm(d.grip("right") - held) < 0.005


def test_target_stays_in_reach_and_above_the_floor():
    d = Driver()
    d.engage()
    d.run(90, right=RIGHT + [0, -1.5, 0])  # far below the floor
    arm = d.controller.arms["right"]
    assert arm.limited
    assert d.grip("right")[2] >= 0.03 - 0.01


def test_joint_speed_is_limited():
    d = Driver()
    d.engage()
    before = d.controller.arms["right"].q.copy()
    d.run(1, right=RIGHT + [0.3, 0.3, -0.3])
    assert np.all(np.abs(d.controller.arms["right"].q - before) <= MAX_JOINT_SPEED * DT + 1e-9)


def test_home_only_when_disengaged():
    d = Driver()
    d.engage()
    d.controller.handle_command({"action": "home"}, frame())
    assert any("Disengage" in text for text, _ in d.controller.toasts)
    d.controller.handle_command({"action": "disengage", "arm": "both"}, frame())
    d.controller.handle_command({"action": "home"}, frame())
    assert all(arm.homing for arm in d.controller.arms.values())


def test_engage_needs_a_visible_hand():
    d = Driver()
    d.controller.handle_command({"action": "engage", "arm": "left"}, None)
    assert not d.controller.arms["left"].engaged
    assert d.controller.toasts


def test_options():
    d = Driver()
    d.controller.handle_command({"action": "set", "key": "scale", "value": 9}, None)
    assert d.controller.options.scale == 1.5
    d.controller.handle_command({"action": "set", "key": "gripper_mode", "value": "grab"}, None)
    assert d.controller.options.gripper_mode == "grab"
    d.controller.handle_command({"action": "set", "key": "nope", "value": 1}, None)
    assert d.controller.toasts


def test_action_for_two_wheel_robot_has_no_y_speed():
    two_wheel = {name: float for name in FEATURE_NAMES if name != "y.vel"}
    action = build_action(np.zeros(14), (0.1, 5.0), two_wheel, "xlerobot")
    assert list(action) == list(two_wheel)
    assert action["x.vel"] == 0.1 and action["theta.vel"] == 5.0


# Server


def test_server_handshake_commands_and_disconnect():
    server = TeleopServer(bonjour=False, verbose=False)
    server.welcome = {"type": "welcome", "version": 1, "robot": "test"}
    server.start(listen=False)
    ours, theirs = socket.socketpair()
    server.attach(ours)

    async def headset():
        reader, writer = await asyncio.open_connection(sock=theirs)
        writer.write(protocol.encode_json({"type": "hello", "app": "test"}))
        _, payload = await protocol.read_message(reader)
        assert json.loads(payload)["type"] == "welcome"
        writer.write(protocol.encode_json({"type": "ping", "id": 1, "t": 5.0}))
        _, payload = await protocol.read_message(reader)
        assert json.loads(payload) == {"type": "pong", "id": 1, "t": 5.0}
        writer.write(protocol.encode_json({"type": "command", "action": "home"}))
        writer.write(protocol.encode_json({"type": "drive", "forward": 2.0, "turn": -0.5}))
        writer.write(protocol.encode_json(S.hands_message(1, 0.0, S.head_matrix(), None, None)))
        await writer.drain()
        await asyncio.sleep(0.1)
        assert server.connected
        assert server.latest_drive() == (1.0, -0.5)  # clipped to -1..1
        assert server.latest_hands() is not None
        writer.close()
        await asyncio.sleep(0.1)

    asyncio.run(headset())
    time.sleep(0.1)
    commands = server.pop_commands()
    assert commands[0]["action"] == "home"
    assert commands[-1]["action"] == "stop"  # added when the app disconnects
    assert not server.connected
    server.stop()


# Reach and calibration


def test_arm_reaches_almost_full_extension():
    # Before position took priority over tilt, the arm stopped at 33 cm.
    d = Driver()
    d.engage()
    d.run(240, right=RIGHT + [0, 0, -0.6])  # far forward
    arm = d.controller.arms["right"]
    reach = np.linalg.norm(d.grip("right") - arm.ik.shoulder_position(d.controller.qpos))
    assert reach > 0.37  # the straight arm reaches 0.398 m
    assert arm.error < 0.015


# A standing user: head at 1.6 m, facing -z (ARKit forward). Their real
# shoulders (ARKit world) and reach, which the scan doesn't know.
STAND_HEAD = S.head_matrix((0.0, 1.6, 0.0))
TRUE_SHOULDER = {"left": np.array([-0.19, 1.44, 0.08]), "right": np.array([0.19, 1.44, 0.08])}
TRUE_REACH = 0.62
FORWARD_WORLD = np.array([0.0, 0.0, -1.0])


def reachable(side, point):
    """The closest point to `point` that the simulated user's hand can reach."""
    offset = np.asarray(point) - TRUE_SHOULDER[side]
    distance = np.linalg.norm(offset)
    return TRUE_SHOULDER[side] + offset * min(1.0, TRUE_REACH / max(distance, 1e-6))


def hands_at(left, right, head=STAND_HEAD):
    return parse_hands(S.hands_message(0, 0.0, head, S.hand_message(left, side="left"), S.hand_message(right)))


def scanned_controller(tmp_path):
    """Runs the range scan with a simulated user who chases each target."""
    controller = TeleopController(calibration_file=tmp_path / "calibration.json")
    controller.sync(controller.home_targets())
    controller.handle_command({"action": "calibrate"}, None)
    palms = {side: TRUE_SHOULDER[side] + [0.0, -0.25, -0.3] for side in ("left", "right")}
    t, views = 0.0, []
    while controller.calibration is not None and t < 150:
        t += DT
        view = controller.calibration_view
        if view and view["targets"]:
            views.append(view)
            for side in palms:
                target = view["targets"].get(side)
                if target is not None:
                    goal = reachable(side, target)
                    step = goal - palms[side]
                    palms[side] = palms[side] + step * min(1.0, 1.2 * DT / max(np.linalg.norm(step), 1e-6))
        controller.update(hands_at(palms["left"], palms["right"]), (0, 0), t, DT)
    return controller, views, t


def test_range_scan_builds_a_reach_map(tmp_path):
    from xlerobot_rl.vr.calibration import load_calibration

    controller, views, t = scanned_controller(tmp_path)
    assert controller.calibration is None and t < 150
    assert controller.options.mapping == "body"
    assert any("Calibrated" in text for text, _ in controller.toasts)
    # The app got targets and a growing reach edge for both hands.
    assert all(views[-1]["points"][side] for side in ("left", "right"))
    for side, arm in controller.arms.items():
        forward = arm.reach_map.user_reach(np.array([0.0, 1.0, 0.0]))
        assert 0.5 < forward < 0.7, (side, forward)
    saved = load_calibration(tmp_path / "calibration.json")
    again = TeleopController(calibration=saved)
    assert np.allclose(again.arms["right"].reach_map.reach, controller.arms["right"].reach_map.reach, atol=1e-4)


def settle(controller, left, right, t, steps=150, head=STAND_HEAD):
    for _ in range(steps):
        t += DT
        controller.update(hands_at(left, right, head), (0, 0), t, DT)
    return t


def test_full_reach_extends_and_close_in_folds(tmp_path):
    controller, _, t = scanned_controller(tmp_path)
    full = {side: reachable(side, TRUE_SHOULDER[side] + FORWARD_WORLD) for side in ("left", "right")}
    close = {side: TRUE_SHOULDER[side] + [0.0, -0.03, -0.18] for side in ("left", "right")}
    controller.handle_command({"action": "engage", "arm": "both"}, hands_at(full["left"], full["right"]))
    t = settle(controller, full["left"], full["right"], t)
    for side, arm in controller.arms.items():
        offset = arm.ik.forward(controller.qpos, arm.q)[0] - arm.reach_map.robot_shoulder
        assert np.linalg.norm(offset) > 0.34 and offset[1] > 0.33, (side, offset)  # extended forward
    t = settle(controller, close["left"], close["right"], t)
    for side, arm in controller.arms.items():
        offset = arm.ik.forward(controller.qpos, arm.q)[0] - arm.reach_map.robot_shoulder
        assert np.linalg.norm(offset) < 0.2, (side, offset)  # folded in


def test_body_mapping_ignores_head_turns(tmp_path):
    controller, _, t = scanned_controller(tmp_path)
    pose = {side: TRUE_SHOULDER[side] + [0.0, -0.05, -0.45] for side in ("left", "right")}
    controller.handle_command({"action": "engage", "arm": "right"}, hands_at(pose["left"], pose["right"]))
    t = settle(controller, pose["left"], pose["right"], t)
    arm = controller.arms["right"]
    before = arm.ik.forward(controller.qpos, arm.q)[0]
    turned = S.head_matrix((0.0, 1.6, 0.0), yaw=np.radians(40), pitch=np.radians(-20))
    t = settle(controller, pose["left"], pose["right"], t, steps=60, head=turned)
    after = arm.ik.forward(controller.qpos, arm.q)[0]
    assert np.linalg.norm(after - before) < 0.005


def test_body_mapping_needs_calibration():
    controller = TeleopController(calibration_file=None)
    controller.handle_command({"action": "set", "key": "mapping", "value": "body"}, None)
    assert controller.options.mapping == "relative"
    assert any("range scan" in text for text, _ in controller.toasts)


def test_calibration_without_hands_changes_nothing(tmp_path):
    controller = TeleopController(calibration_file=tmp_path / "c.json")
    controller.handle_command({"action": "calibrate"}, None)
    t = 0.0
    while controller.calibration is not None and t < 12:
        t += DT
        controller.update(None, (0.0, 0.0), t, DT)
    controller.handle_command({"action": "stop"}, None)  # without hands the scan waits; Stop ends it
    assert controller.calibration is None
    assert controller.options.mapping == "relative" and controller.options.scale == 0.8
    assert not (tmp_path / "c.json").exists()


def test_banner_draws_on_a_copy():
    from xlerobot_rl.vr.teleop import with_banner

    image = np.zeros((480, 640, 3), dtype=np.uint8)
    out = with_banner(image, "Calibrating reach (1 of 2): Hold both hands relaxed in front of your belly. 3")
    assert out.shape == image.shape and out.max() > 200 and image.max() == 0


# 3D view (overlay mapping)


def test_overlay_puts_the_gripper_on_the_hand():
    controller = TeleopController()
    controller.sync(controller.home_targets())
    controller.handle_command({"action": "set", "key": "view", "value": "3d"}, None)
    assert controller.options.mapping == "overlay"
    # Hands about 45 cm in front of the shoulders, palms down, fingers forward.
    reach = {side: TRUE_SHOULDER[side] + [0.0, -0.12, -0.45] for side in ("left", "right")}
    t = settle(controller, reach["left"], reach["right"], 0.0, steps=2)
    assert controller.placement is not None
    controller.handle_command({"action": "engage", "arm": "both"}, hands_at(reach["left"], reach["right"]))
    t = settle(controller, reach["left"], reach["right"], t, steps=150)
    for side, arm in controller.arms.items():
        grip, rotation = arm.ik.forward(controller.qpos, arm.q)
        grip_world = (controller.placement @ np.append(grip, 1.0))[:3]
        hand = parse_hands(S.hands_message(0, 0, STAND_HEAD, None, None) | {side: S.hand_message(reach[side], side=side)}).hand(side)
        grasp, _, _ = hand.pinch_pose()  # between the thumb tip and index fingertip
        assert np.linalg.norm(grip_world - grasp) < 0.015, (side, grip_world, grasp)
        assert (rotation @ POINT_AXIS)[1] > 0.9  # pointing forward, like the fingers


def test_3d_view_opens_the_drawn_jaws_as_wide_as_the_fingers():
    from xlerobot_rl.vr.retarget import FINGERTIPS_TOUCH, JAW_TIP_GAP, gripper_for_fingertips, gripper_to_jaw

    angles, gaps = zip(*JAW_TIP_GAP)
    for size in (1.0, 1.6):
        for finger_gap in (0.01, 0.03, 0.06):
            hand = parse_hands(S.hands_message(0, 0, STAND_HEAD, None, S.hand_message(RIGHT, side="right",
                                                                                      pinch=FINGERTIPS_TOUCH + finger_gap))).right
            finger_gap = hand.pinch - FINGERTIPS_TOUCH  # what the synthetic hand really measures
            drawn_gap = size * np.interp(gripper_to_jaw(gripper_for_fingertips(hand, size)), angles, gaps)
            assert drawn_gap == pytest.approx(finger_gap, abs=0.002), (size, finger_gap)
    touching = parse_hands(S.hands_message(0, 0, STAND_HEAD, None, S.hand_message(RIGHT, side="right", pinch=0.008))).right
    assert gripper_for_fingertips(touching, 1.6) == 0.0  # fingertips together close the jaws fully


def test_lead_sends_moving_arm_joints_ahead():
    from xlerobot_rl.vr.retarget import ARM_JOINT_INDEXES, MAX_LEAD

    controller = TeleopController(lead=0.04)
    targets = controller.home_targets()
    speed = np.zeros(14)
    speed[ARM_JOINT_INDEXES] = 0.5  # rad/s: 0.02 rad ahead, under the cap
    speed[[5, 11, 12, 13]] = 0.5  # jaws and head get no lead
    for i in range(60):
        sent = controller._with_lead(targets + speed * DT * i, DT)
    ahead = sent - (targets + speed * DT * 59)
    assert np.allclose(ahead[ARM_JOINT_INDEXES], 0.02, atol=0.002)
    assert np.allclose(ahead[[5, 11, 12, 13]], 0.0)
    fast = controller._with_lead(targets + speed * DT * 59 + 1.0, DT)  # a big jump: capped
    assert np.all(fast[ARM_JOINT_INDEXES] - (targets + speed * DT * 59 + 1.0)[ARM_JOINT_INDEXES] <= MAX_LEAD + 1e-9)
    assert np.array_equal(TeleopController()._with_lead(targets, DT), targets)  # no lead by default


def test_overlay_returns_to_the_previous_mapping():
    controller = TeleopController()
    controller.handle_command({"action": "set", "key": "view", "value": "3d"}, None)
    controller.handle_command({"action": "set", "key": "mapping", "value": "body"}, None)
    assert controller.options.mapping == "overlay"  # can't change mapping in the 3D view
    controller.handle_command({"action": "set", "key": "view", "value": "camera"}, None)
    assert controller.options.mapping == "relative" and controller.placement is None


def test_scene_export_and_poses():
    from xlerobot_rl.playground import Playground
    from xlerobot_rl.vr.scene3d import SceneExporter

    world = Playground("tidy", seed=0)
    exporter = SceneExporter(world.model)
    description = exporter.description()
    kinds = {g["kind"] for g in description["geoms"]}
    assert {"mesh", "box", "plane"} <= kinds and len(description["meshes"]) > 5
    from xlerobot_rl.vr.scene3d import GHOST_ID

    names = {world.model.body(g["body"]).name for g in description["geoms"] if g["body"] < GHOST_ID}
    assert "chassis" not in names and "Fixed_Jaw" in names and "cube_red" in names
    ghosts = {g["body"] - GHOST_ID for g in description["geoms"] if g["body"] >= GHOST_ID}
    assert {world.model.body(b).name for b in ghosts} >= {"Fixed_Jaw", "Moving_Jaw", "Fixed_Jaw_2", "Moving_Jaw_2"}
    blobs = list(exporter.mesh_messages())
    assert len(blobs) == len(description["meshes"])
    kind = blobs[0][4]
    header_length = int.from_bytes(blobs[0][5:7], "big")
    header = json.loads(blobs[0][7:7 + header_length])
    assert kind == 3 and len(blobs[0]) == 7 + header_length + 24 * header["nvert"] + 12 * header["nface"]
    poses = exporter.poses(world.data, np.eye(4))
    assert len(poses["bodies"]) == len(exporter.bodies) and len(poses["root"]) == 16
    world.close()


def test_fit_size_matches_the_drawn_reach_to_the_person(tmp_path):
    controller = TeleopController(calibration_file=tmp_path / "c.json")
    controller.handle_command({"action": "set", "key": "view", "value": "3d"}, None)
    # The person stretches both arms straight forward: pinch points at full reach.
    straight = {side: reachable(side, TRUE_SHOULDER[side] + 2 * FORWARD_WORLD) for side in ("left", "right")}
    t = settle(controller, straight["left"], straight["right"], 0.0, steps=2)
    controller.handle_command({"action": "fit_size"}, None)
    t = settle(controller, straight["left"], straight["right"], t, steps=int(4 / DT))
    assert controller._fit is None and any("Robot size set" in text for text, _ in controller.toasts)
    # Placed at that size, each drawn shoulder is one drawn arm length from the hand.
    t = settle(controller, straight["left"], straight["right"], t, steps=2)
    for side, arm in controller.arms.items():
        shoulder = (controller.placement @ np.append(arm.ik.shoulder_position(controller.qpos), 1.0))[:3]
        hand = hands_at(straight["left"], straight["right"]).hand(side).pinch_pose()[0]
        drawn_reach = REACH * controller.options.size
        assert abs(np.linalg.norm(hand - shoulder) - drawn_reach) < 0.01, side
    from xlerobot_rl.vr.calibration import load_calibration
    assert load_calibration(tmp_path / "c.json")["size"] == pytest.approx(controller.options.size, abs=1e-3)


# Real robot


class _PromptingRobot:
    """Stands in for XLeRobot, whose connect() asks in the terminal."""

    def __init__(self, calibration_fpath):
        self.calibration_fpath = calibration_fpath
        self.answer = None

    def connect(self):
        self.answer = input("Press ENTER to restore calibration from file: ")


def test_real_robot_connects_without_terminal_questions(tmp_path):
    from xlerobot_rl.robot_connect import NotCalibratedError, connect_robot

    import builtins

    original_input = builtins.input
    calibration = tmp_path / "xlerobot.json"
    robot = _PromptingRobot(calibration)
    with pytest.raises(NotCalibratedError):  # never calibrates without a person there
        connect_robot(robot)
    assert robot.answer is None
    calibration.write_text("{}")
    connect_robot(robot)
    assert robot.answer == ""  # Return: restore the calibration from the file
    assert builtins.input is original_input  # the normal input() is back afterward


# Mac control (keyboard or game controller)


def test_mac_jog_moves_the_named_arm_and_stops_at_its_reach():
    from xlerobot_rl.vr.retarget import MANUAL_SPEED

    controller = TeleopController()
    controller.sync(controller.home_targets())
    arm, other = controller.arms["right"], controller.arms["left"]
    start, _ = arm.ik.forward(controller.qpos, arm.q)
    other_q = other.q.copy()
    t = 0.0

    def jog(steps, move):
        nonlocal t
        for _ in range(steps):
            t += DT
            controller.update(None, (0.0, 0.0), t, DT, jog={"type": "jog", "arm": "right", "move": move})
        return arm.ik.forward(controller.qpos, arm.q)[0]

    moved = jog(30, [0.0, 0.5, 0.0]) - start  # 1 s forward at half speed
    assert moved[1] == pytest.approx(0.5 * MANUAL_SPEED, abs=0.02)
    assert abs(moved[0]) < 0.01 and abs(moved[2]) < 0.01
    assert np.allclose(other.q, other_q)  # the other arm holds still
    assert controller.status()["arms"]["right"]["manual"]
    edge = jog(150, [0.0, 1.0, 0.0])  # 5 s forward: 75 cm, far past its reach
    assert arm.limited
    assert np.linalg.norm(arm.manual["target"] - edge) < 0.02  # the target waits at the edge, not past it
    back = jog(6, [0.0, -1.0, 0.0])  # so going back moves the gripper back at once
    assert edge[1] - back[1] > 0.01


def test_mac_jog_grips_turns_the_head_and_drives():
    from xlerobot_rl.vr.retarget import MAX_BASE_SPEED

    controller = TeleopController()
    controller.sync(controller.home_targets())
    gripper, head = controller.arms["left"].gripper, controller.head.q.copy()
    for i in range(15):
        controller.update(None, (0.0, 0.0), i * DT, DT,
                          jog={"type": "jog", "arm": "left", "grip": -1.0, "head": [1.0, 0.0], "drive": [0.5, 0.0]})
    assert controller.arms["left"].gripper < gripper - 30  # closing
    assert not np.allclose(controller.head.q, head)
    assert controller.base[0] == pytest.approx(0.5 * MAX_BASE_SPEED)
    controller.update(None, (0.0, 0.0), 1.0, DT, jog=None)  # input stopped: the base stops
    assert controller.base == (0.0, 0.0)
