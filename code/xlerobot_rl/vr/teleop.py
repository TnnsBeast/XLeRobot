"""Teleoperate the XLeRobot, real or simulated, from the Vision Pro.

Start this on the Mac, then open the XLeTeleop app on the Vision Pro. The app
finds the Mac by itself (Bonjour), or you can type one of the addresses this
prints.

The simulated playground (the default), with cubes to tidy into a bin:

    python -m xlerobot_rl.vr.teleop

Other scenes, and a window on the Mac that shows the simulation:

    python -m xlerobot_rl.vr.teleop --scene towel --viewer

Record a dataset, with Record / Save / Discard buttons in the headset:

    python -m xlerobot_rl.vr.teleop --record tidy_cubes --task "Put the cubes in the bin."

The real robot (the kit's two-wheel base), once it is built and calibrated:

    python -m xlerobot_rl.vr.teleop --robot-type xlerobot_2wheels \\
        --robot-kwargs '{"port1": "/dev/tty.usbmodemA", "port2": "/dev/tty.usbmodemB", "use_degrees": true, "max_relative_target": 10}' \\
        --cameras '{"head": 0, "left_wrist": 1, "right_wrist": 2}'

In the headset: touch your thumb to your middle fingertip for half a second
to engage or release that arm, then move your hand. Pinch thumb and index
finger to close the gripper. The buttons do the same, and more. Press Ctrl+C
here to stop.
"""

import argparse
import io
import json
import os
import signal
import sys
import threading
import time

import mujoco
import numpy as np
from PIL import Image

from xlerobot_rl.robot_connect import NotCalibratedError, connect_robot
from xlerobot_rl.lerobot_format import CONVENTIONS, DEFAULT_CONVENTION, FEATURE_NAMES, real_to_sim_units, sim_to_real_units
from xlerobot_rl.vr import protocol
from xlerobot_rl.vr.calibration import load_calibration
from xlerobot_rl.vr.demo_video import DemoRecorder
from xlerobot_rl.vr.hands import parse_hands
from xlerobot_rl.vr.recorder import NOT_RECORDING_STATUS, Recorder
from xlerobot_rl.vr.retarget import TeleopController, TeleopOptions
from xlerobot_rl.vr.scene3d import SceneExporter
from xlerobot_rl.vr.server import TeleopServer, local_addresses

JOINT_NAMES = FEATURE_NAMES[:14]  # arms, grippers and head, in lerobot_format order
WRIST_CAMERAS = ("left_wrist", "right_wrist")
STATUS_HZ = 10
MONITOR_HZ = 2  # status lines for a control app on the Mac (--status-lines)
TABLE_MARGIN = 0.02  # m the gripper stays above a real table (--table-height)
PARK_SPEED = 0.6  # rad/s when a real robot's arms go back to their start pose
PARK_SECONDS = 6.0
# Mac control input older than this counts as none, so the robot stops if the
# control app stops sending (it lost focus, a controller disconnected, it hung).
JOG_TIMEOUT = 0.25  # s
DEFAULT_SCALE = 0.8  # until the user calibrates their reach
SIM_JOINT_SPEED = 8.0  # rad/s
REAL_JOINT_SPEED = 3.0  # rad/s; the STS3215 manages about 4.7 with no load


class Bridge:
    """The teleop loop: one call to step() per control step.

    Each step applies the app's commands and hand data, records a frame if
    recording, sends the joint targets, then reads the robot and streams the
    new camera frames and status to the app. Reading the cameras after the
    move, not before, gets each frame to the headset one step sooner.
    """

    def __init__(self, args, server: TeleopServer | None = None):
        self.args = args
        self.robot = make_robot(args)
        self.server = server or TeleopServer(port=args.port, bonjour=not args.no_bonjour)
        # The last range scan, if any, sets the scale and turns on
        # body mapping. Command-line options override it.
        self.calibration = None if args.no_calibration else load_calibration()
        saved = self.calibration or {}
        scale = args.scale if args.scale is not None else saved.get("scale", DEFAULT_SCALE)
        mapping = args.mapping or ("body" if "reach_map" in saved else "relative")
        self.options = TeleopOptions(scale=scale, rotation=not args.no_rotation, gripper_mode=args.gripper_mode,
                                     head_tracking=args.head_tracking, mapping=mapping, view=args.view)
        self.recorder = None
        self.period = 1.0 / args.fps
        self.steps = 0
        self.seq = 0
        self.fps = float(args.fps)
        self._last_status = 0.0
        self._last_monitor = 0.0
        self._addresses = None
        self.start_joints = None  # the robot's joints when the bridge connected (sim radians)
        self._jog = None  # the control app's latest keyboard or game controller input
        self._jog_time = 0.0
        self._jog_lock = threading.Lock()
        self._calibration_shown = False
        self._scene_connection = None  # the connection that has the 3D scene
        self.session_log = None if args.no_log else SessionLog()
        self.demo = DemoRecorder(camera=args.demo_camera, microphone=args.demo_microphone,
                                 blur_background=not args.demo_keep_background)
        self._demo_renderer = None
        self._demo_saving = None  # the thread putting a finished demo video together

    def start(self, listen: bool = True):
        args, robot = self.args, self.robot
        connect_robot(robot)  # a real robot: restores its calibration without asking in the terminal
        self.cameras = [name for name, shape in robot.observation_features.items() if isinstance(shape, tuple)]
        sizes = {name: robot.observation_features[name] for name in self.cameras}  # (height, width, 3)
        # The simulator can render just some cameras each step; a real robot reads them all.
        self.can_render_some = robot.name == "xlerobot_playground"
        self.observation = robot.get_observation()
        # The simulated arm can move as fast as a person; the real servos can't.
        speed = SIM_JOINT_SPEED if robot.name == "xlerobot_playground" else REAL_JOINT_SPEED
        # Send the arm joints ahead to make up for the motors' delay: the
        # simulated motors' own figure, or --lead for a real robot.
        world = getattr(robot, "world", None)
        lead = world.motor_lag if world is not None and args.lead is None else (args.lead or 0.0)
        # How low the gripper may go: the simulator knows its table. For a
        # real robot, --table-height keeps it above yours.
        min_height = getattr(robot, "min_height", None)
        if min_height is None and args.table_height is not None:
            min_height = lambda x, y: args.table_height + TABLE_MARGIN  # noqa: E731
        self.controller = TeleopController(self.options, min_height=min_height,
                                           calibration=self.calibration, max_joint_speed=speed, lead=lead)
        self.start_joints = joints_from_observation(self.observation, args.convention)
        self.controller.sync(self.start_joints)
        if args.record:
            self.recorder = Recorder(args.record, args.task, args.fps, robot, args.convention,
                                     overwrite=args.overwrite, resume=args.resume)
        self.server.welcome = {
            "type": "welcome",
            "version": protocol.VERSION,
            "robot": robot.name,
            "cameras": [{"name": n, "w": sizes[n][1], "h": sizes[n][0]} for n in self.cameras],
            "options": self.controller.status()["options"],
            "recording": {"enabled": self.recorder is not None, "task": args.task if self.recorder else ""},
            "can_reset": hasattr(robot, "reset_scene"),
            "can_drive": any(name.endswith(".vel") for name in robot.action_features),
        }
        # The 3D view draws the simulator's own scene, or for a real robot, the
        # controller's model of the robot posed with its measured joints.
        if hasattr(robot, "world"):
            self.scene_model, self.scene_data = robot.world.model, robot.world.data
            self._chassis_id = robot.world.chassis_id
            self._chassis_rest = body_transform(self.scene_data, self._chassis_id)
        else:
            self.scene_model, self.scene_data = self.controller.model, mujoco.MjData(self.controller.model)
            self._chassis_id = None
        self.exporter = SceneExporter(self.scene_model)
        self.server.start(listen=listen)
        if args.demo:
            print(self.demo.start())

    def _stream_scene(self):
        """In the 3D view, send the scene once per connection, then the poses every step."""
        server, controller = self.server, self.controller
        if controller.options.view != "3d" or not server.connected:
            if self._scene_connection is not None and server.connected:
                server.send_json({"type": "scene", "active": False})
            self._scene_connection = None
            return
        if self._scene_connection != server.connection_id:
            server.send_json(self.exporter.description())
            for message in self.exporter.mesh_messages():
                server.send_raw(message)
            self._scene_connection = server.connection_id
        if controller.placement is None:
            return
        if self._chassis_id is not None:
            # Keep the robot on the user as the base drives: the scene moves instead.
            robot_from_sim = self._chassis_rest @ np.linalg.inv(body_transform(self.scene_data, self._chassis_id))
        else:
            self.scene_data.qpos[controller._qpos_idx] = joints_from_observation(self.observation, self.args.convention)
            mujoco.mj_kinematics(self.scene_model, self.scene_data)
            robot_from_sim = np.eye(4)
        server.send_json(self.exporter.poses(self.scene_data, controller.placement @ robot_from_sim,
                                             self._ghost_poses(np.linalg.inv(robot_from_sim))))

    def _ghost_poses(self, sim_from_robot: np.ndarray) -> dict:
        """The grippers' commanded poses, from the controller's own model, in scene coordinates."""
        controller = self.controller
        data = controller.data
        data.qpos[:] = controller.qpos  # the commanded joint targets
        mujoco.mj_kinematics(controller.model, data)
        rotation = sim_from_robot[:3, :3]
        turn = np.zeros(4)
        mujoco.mju_mat2Quat(turn, rotation.reshape(-1))
        poses = {}
        for body in self.exporter.ghost_bodies:
            position = sim_from_robot[:3, :3] @ data.xpos[body] + sim_from_robot[:3, 3]
            quat = np.zeros(4)
            mujoco.mju_mulQuat(quat, turn, data.xquat[body])
            poses[body] = np.concatenate([position, quat])
        return poses

    def step(self, now: float | None = None, frames: int = 1):
        """One control step. frames > 1 when the loop fell behind real time:
        the simulation then catches up by that many steps."""
        now = time.monotonic() if now is None else now
        robot, controller, recorder, server = self.robot, self.controller, self.recorder, self.server

        # 1. Read the app.
        hands = None
        message = server.latest_hands()
        if message is not None:
            try:
                hands = parse_hands(message)
            except (protocol.ProtocolError, KeyError, ValueError, TypeError) as error:
                print(f"Ignoring a bad hands message: {error}")
        commands = server.pop_commands()
        for command in commands:
            action = controller.handle_command(command, hands)
            if action is not None:
                self.handle_action(action)
        if self.session_log is not None and (message is not None or commands):
            self.session_log.write(now, message, commands, controller)
        recording = recorder is not None and recorder.active

        # 2. Act. A recorded frame pairs what the robot saw before the move
        # with the move, as lerobot-record does.
        targets = controller.update(hands, server.latest_drive(), now, self.period * frames, jog=self.latest_jog())
        action = build_action(targets, controller.base, robot.action_features, self.args.convention)
        if recording:
            missing = [n for n in self.cameras if n not in self.observation]
            if missing:  # recording just started, and the last step skipped these cameras
                self.observation.update({n: robot.get_observation(cameras=missing)[n] for n in missing})
            recorder.add(self.observation, action)
        if frames > 1 and hasattr(robot, "world"):
            robot.send_action(action, frames=frames)
        else:
            robot.send_action(action)

        # 3. Observe. Read the head camera every step and each wrist camera
        # every third step, unless recording needs them all.
        if recording or not self.can_render_some:
            wanted = self.cameras
        elif controller.options.view == "3d":
            # The 3D view hides the camera screens; keep a slow head feed for the launch window.
            wanted = ["head"] if self.steps % 6 == 0 and "head" in self.cameras else []
        else:
            wanted = [n for n in self.cameras
                      if n not in WRIST_CAMERAS or self.steps % 3 == 1 + WRIST_CAMERAS.index(n)]
        self.observation = robot.get_observation(cameras=wanted) if self.can_render_some else robot.get_observation()

        # 4. Stream.
        self._stream_scene()
        if self.demo.active and self.steps % max(1, round(self.args.fps / 30)) == 0:
            self.demo.add_frame(self._demo_view())
        if server.connected:
            for name in wanted:
                if name in self.observation:
                    image = self.observation[name]
                    if name == "head" and controller.calibration_text:
                        image = with_banner(image, controller.calibration_text)
                    self._send_image(name, image, now)
            self.seq += 1
        for text, level in controller.toasts:
            server.send_json({"type": "toast", "text": text, "level": level})
            print(f"[{level}] {text}")
            if self.args.status_lines:
                print("@toast " + json.dumps({"text": text, "level": level}), flush=True)
        controller.toasts.clear()
        if self.args.status_lines and now - self._last_monitor >= 1.0 / MONITOR_HZ:
            self._last_monitor = now
            print("@status " + json.dumps(self.monitor_status()), flush=True)
        if now - self._last_status >= 1.0 / STATUS_HZ:
            self._last_status = now
            server.send_json(self.status())
            # While a range scan runs, the app draws its targets and reach edge.
            if controller.calibration_view is not None:
                server.send_json(controller.calibration_view)
                self._calibration_shown = True
            elif self._calibration_shown:
                server.send_json({"type": "calibration", "active": False})
                self._calibration_shown = False
        self.steps += 1

    def set_jog(self, message: dict):
        """Keyboard or game controller input from the control app (a "jog" message)."""
        with self._jog_lock:
            self._jog, self._jog_time = message, time.monotonic()

    def latest_jog(self) -> dict | None:
        with self._jog_lock:
            fresh = self._jog is not None and time.monotonic() - self._jog_time <= JOG_TIMEOUT
            return self._jog if fresh else None

    def monitor_status(self) -> dict:
        """The status for a control app on the Mac: the headset's status, plus
        the connection and the robot."""
        if self._addresses is None:
            self._addresses = local_addresses()
        hello = self.server.hello if self.server.connected else None
        app = None if hello is None else {key: hello.get(key) for key in ("app", "version", "device", "simulated_hands")}
        return {**self.status(), "robot": self.robot.name, "simulated": hasattr(self.robot, "world"),
                "port": self.args.port, "addresses": self._addresses, "connected": self.server.connected,
                "peer": self.server.peer, "app": app}

    def park(self):
        """Move a real robot's arms slowly back to where they were when the
        bridge connected. Its motors turn off when it disconnects, and arms
        left raised would drop."""
        if hasattr(self.robot, "world") or self.start_joints is None:
            return
        print("Moving the arms back to where they started...", flush=True)
        current = self.controller.targets()
        step = PARK_SPEED * self.period
        for _ in range(int(PARK_SECONDS / self.period)):
            current = current + np.clip(self.start_joints - current, -step, step)
            self.robot.send_action(build_action(current, (0.0, 0.0), self.robot.action_features, self.args.convention))
            time.sleep(self.period)
            if np.allclose(current, self.start_joints, atol=1e-3):
                break

    def status(self, busy: bool = False) -> dict:
        recording = self.recorder.status() if self.recorder else dict(NOT_RECORDING_STATUS)
        recording["busy"] = recording["busy"] or busy
        demo = {"active": self.demo.active, "seconds": round(self.demo.seconds, 1),
                "saving": self._demo_saving is not None and self._demo_saving.is_alive()}
        return {"type": "status", **self.controller.status(), "recording": recording, "demo": demo,
                "fps": round(self.fps, 1)}

    def _demo_view(self) -> np.ndarray:
        """The demo video's robot view: the simulator from outside, or a real robot's head camera."""
        if not hasattr(self.robot, "world"):
            return self.observation.get("head", np.zeros((540, 960, 3), dtype=np.uint8))
        if self._demo_renderer is None:
            world = self.robot.world
            self._demo_renderer = mujoco.Renderer(world.model, 540, 960)
            self._demo_camera = mujoco.MjvCamera()
            # In front of the table, to the robot's left, looking back at it.
            self._demo_camera.lookat[:] = [0.0, 0.33, 0.86]
            self._demo_camera.distance = 1.2
            self._demo_camera.azimuth = -130
            self._demo_camera.elevation = -28
        self._demo_renderer.update_scene(self.robot.world.data, camera=self._demo_camera)
        return self._demo_renderer.render()

    def _stop_demo(self):
        """Stop the demo and put the video together in the background; the arms keep working."""
        def finish():
            text = self.demo.stop()
            print(f"[demo] {text}")
            self.controller.toast(text)

        self._demo_saving = threading.Thread(target=finish, daemon=True)
        self._demo_saving.start()

    def _send_image(self, name: str, image: np.ndarray, now: float):
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="JPEG", quality=self.args.jpeg_quality)
        self.server.send_frame(name, buffer.getvalue(), image.shape[1], image.shape[0], self.seq, now)

    def handle_action(self, action: str):
        """Commands the controller leaves to the bridge: scene reset and recording."""
        robot, controller, recorder = self.robot, self.controller, self.recorder
        if action == "reset_scene":
            if not hasattr(robot, "reset_scene"):
                controller.toast("Only the simulator can reset the scene.", "warn")
                return
            robot.reset_scene()
            self.observation = robot.get_observation()
            controller.sync(joints_from_observation(self.observation, self.args.convention))
            controller.toast("Scene reset.")
        elif action == "demo_start":
            if self._demo_saving is not None and self._demo_saving.is_alive():
                controller.toast("Still saving the last demo video.", "warn")
            else:
                controller.toast(self.demo.start())
        elif action == "demo_stop":
            if self.demo.active:
                controller.toast("Saving the demo video...")
                self._stop_demo()
            else:
                controller.toast("No demo is recording.", "warn")
        elif action in ("record_start", "record_save", "record_discard"):
            if recorder is None:
                controller.toast("Recording is off. Start the bridge with --record NAME.", "warn")
                return
            if action == "record_save":
                # Tell the app the arms hold still while the episode saves.
                self.server.send_json({"type": "toast", "text": "Saving...", "level": "info"})
                self.server.send_json(self.status(busy=True))
            text = {"record_start": recorder.start, "record_save": recorder.save,
                    "record_discard": recorder.discard}[action]()
            controller.toast(text)
        else:
            controller.toast(f"Unknown command {action!r}.", "warn")

    def close(self):
        if self.demo.active:
            print("[demo] Saving the demo video...")
            print(f"[demo] {self.demo.stop()}")
        elif self._demo_saving is not None:
            self._demo_saving.join(timeout=120)
        if self.session_log is not None:
            self.session_log.close()
        self.server.stop()
        if self.recorder is not None:
            self.recorder.close()
        try:
            self.park()
        finally:
            self.robot.disconnect()


def main():
    args = parse_args()
    bridge = Bridge(args)
    try:
        bridge.start(listen=not args.no_listen)
    except NotCalibratedError as error:
        raise SystemExit(str(error))
    except OSError as error:
        if error.errno == 48:  # address already in use
            bridge.robot.disconnect()
            raise SystemExit(f"Port {args.port} is in use, probably by another bridge. Stop it with Ctrl+C "
                             f"in its terminal (or run: pkill -INT -f xlerobot_rl.vr.teleop), then try again.")
        raise
    addresses = ", ".join(local_addresses()) or "unknown"
    print(f"Teleop bridge for {bridge.robot.name} on port {args.port}. This Mac's addresses: {addresses}.")
    print("Open XLeTeleop on the Vision Pro. Press Ctrl+C to stop.")
    if args.control_stdin:
        threading.Thread(target=read_control, args=(bridge,), daemon=True).start()
    viewer = make_viewer(bridge.robot, forward_keys=args.control_stdin) if args.viewer else None
    # Steps run on a fixed schedule. When one runs late (the Mac was busy),
    # the next advances the simulation by the steps it missed, up to 3, so
    # the simulated robot keeps real time instead of slowing down.
    tick = next_tick = time.monotonic()
    try:
        # From a terminal, closing the simulator window stops the bridge. Under
        # XLeRobot Control the session goes on without it.
        while viewer is None or viewer.is_alive or args.control_stdin:
            now = time.monotonic()
            frames = 1 + min(max(int((now - next_tick) / bridge.period), 0), 2)
            next_tick += frames * bridge.period
            if now - next_tick > bridge.period:  # far behind: start the schedule again from now
                next_tick = now
            bridge.step(now, frames)
            if viewer is not None and not viewer.is_alive:
                print("The simulator window closed; the bridge keeps running.", flush=True)
                viewer = None
            if viewer is not None:
                try:
                    render_viewer(viewer)
                except Exception as error:  # a window problem must not end the session
                    print(f"The simulator window failed ({type(error).__name__}: {error}). "
                          f"The bridge keeps running without it.", flush=True)
                    try:
                        viewer.close()
                    except Exception:
                        pass
                    viewer = None
            time.sleep(max(0.0, next_tick - time.monotonic()))
            bridge.fps = 0.9 * bridge.fps + 0.1 / max(time.monotonic() - tick, 1e-6)
            tick = time.monotonic()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        if viewer is not None and viewer.is_alive:
            viewer.close()
        bridge.close()


def with_banner(image: np.ndarray, text: str) -> np.ndarray:
    """A copy of image with text in a dark band across its top, for instructions.

    Only the streamed frame gets the band; recorded frames stay clean.
    """
    from PIL import ImageDraw, ImageFont

    picture = Image.fromarray(image).convert("RGBA")
    width, height = picture.size
    font = ImageFont.load_default(size=max(14, width // 28))
    draw = ImageDraw.Draw(picture)
    # Wrap the text to the image width.
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=font) > width * 0.92 and line:
            lines.append(line)
            line = word
        else:
            line = trial
    lines.append(line)
    line_height = int(font.size * 1.3)
    band = Image.new("RGBA", (width, line_height * len(lines) + line_height // 2), (0, 0, 0, 170))
    picture.alpha_composite(band)
    for i, line in enumerate(lines):
        draw.text((width * 0.04, line_height // 4 + i * line_height), line, font=font, fill=(255, 255, 255, 255))
    return np.asarray(picture.convert("RGB"))


class SessionLog:
    """Writes every step's hand data, commands and arm state to a JSON-lines file.

    The logs go to workspace.nosync/vr_sessions/. Replaying one through the
    controller offline shows exactly what a real session did, for tuning
    the mapping. A minute of logging takes about 7 MB.
    """

    def __init__(self):
        from xlerobot_rl.model import WORKSPACE

        folder = WORKSPACE / "vr_sessions"
        folder.mkdir(exist_ok=True)
        self.path = folder / time.strftime("%Y%m%d-%H%M%S.jsonl")
        self._file = None

    def write(self, now: float, hands: dict | None, commands: list, controller: TeleopController):
        if self._file is None:
            self._file = self.path.open("w", buffering=1 << 16)
        record = {
            "t": round(now, 4), "hands": hands, "commands": commands, "options": controller.status()["options"],
            "placement": None if controller.placement is None else np.round(controller.placement, 5).tolist(),
            "arms": {side: {"engaged": arm.engaged, "q": np.round(arm.q, 4).tolist(), "gripper": round(arm.gripper, 1),
                            "error": round(arm.error, 4), "limited": arm.limited}
                     for side, arm in controller.arms.items()},
        }
        self._file.write(json.dumps(record, separators=(",", ":")) + "\n")

    def close(self):
        if self._file is not None:
            self._file.close()
            print(f"Session log: {self.path}")


def body_transform(data, body: int) -> np.ndarray:
    """A body's 4x4 pose in the MuJoCo world."""
    transform = np.eye(4)
    transform[:3, :3] = data.xmat[body].reshape(3, 3)
    transform[:3, 3] = data.xpos[body]
    return transform


def joints_from_observation(observation: dict, convention: str) -> np.ndarray:
    real = np.array([observation[name] for name in JOINT_NAMES], dtype=np.float64)
    return real_to_sim_units(real, convention)


def read_control(bridge: "Bridge"):
    """Take commands from a control app on the Mac: one JSON command per
    line on stdin, in the app's format ({"action": ...}), or keyboard and
    game controller input ({"type": "jog", ...}, see TeleopController._manual_arm). When the control
    app closes its end (it quit or crashed), the bridge stops, so a robot is
    never left running without it."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            command = json.loads(line)
        except ValueError:
            print(f"Ignoring a control line that isn't JSON: {line[:80]}", flush=True)
            continue
        if isinstance(command, dict) and command.get("type") == "jog":
            bridge.set_jog(command)
        elif isinstance(command, dict) and "action" in command:
            bridge.server.add_command(command)
    print("The control app closed; stopping.", flush=True)
    os.kill(os.getpid(), signal.SIGINT)


def build_action(targets: np.ndarray, base: tuple[float, float], features: dict, convention: str) -> dict:
    """The action dict for the robot: 14 joint targets in real units, and base speeds."""
    real = sim_to_real_units(targets, convention)
    action = {name: float(value) for name, value in zip(JOINT_NAMES, real)}
    speeds = {"x.vel": base[0], "y.vel": 0.0, "theta.vel": base[1]}
    action.update({name: float(speeds[name]) for name in features if name in speeds})
    return {name: action[name] for name in features if name in action}


def make_robot(args):
    from lerobot.robots.config import RobotConfig
    from lerobot.robots.utils import make_robot_from_config
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()
    kwargs = json.loads(args.robot_kwargs)
    if args.robot_type == "xlerobot_playground":
        kwargs = {"scene": args.scene, "fps": args.fps, "joint_convention": args.convention, **kwargs}
    if args.cameras:
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

        cameras = {}
        for name, spec in json.loads(args.cameras).items():
            spec = spec if isinstance(spec, dict) else {"index_or_path": spec}
            cameras[name] = OpenCVCameraConfig(**{"width": 640, "height": 480, "fps": args.fps, **spec})
        kwargs["cameras"] = cameras
    config = RobotConfig.get_choice_class(args.robot_type)(**kwargs)
    return make_robot_from_config(config)


def make_viewer(robot, forward_keys: bool = False):
    """A MuJoCo window on the Mac that shows the simulation (playground only).
    forward_keys passes keys pressed in it to XLeRobot Control (see forward_viewer_keys)."""
    if not hasattr(robot, "world"):
        print("--viewer works only with the simulator.")
        return None
    import glfw
    import mujoco_viewer

    from xlerobot_rl.viewer_compat import make_viewer_compatible

    glfw.init()
    if not glfw.get_monitors():
        print("No screen found (are the displays asleep?). Running without a window.")
        return None
    make_viewer_compatible()
    viewer = mujoco_viewer.MujocoViewer(robot.world.model, robot.world.data, hide_menus=True)
    viewer.cam.lookat[:] = [0.0, 0.35, 0.85]
    viewer.cam.distance = 1.6
    viewer.cam.azimuth = 60.0
    viewer.cam.elevation = -25.0
    if forward_keys:
        forward_viewer_keys(viewer)
    return viewer


def forward_viewer_keys(viewer):
    """Pass keys pressed in the simulator window to XLeRobot Control, as
    '@key down w' and '@key up w' lines, and say when the window gains or
    loses focus ('@viewer focus', '@viewer blur'). The app's Mac control then
    works with this window in front too. The viewer's own key shortcuts are
    off: they used the same letters (W toggled wireframe, Esc closed it)."""
    import glfw

    names = {getattr(glfw, f"KEY_{letter}"): letter.lower() for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
    names.update({glfw.KEY_UP: "up", glfw.KEY_DOWN: "down", glfw.KEY_LEFT: "left", glfw.KEY_RIGHT: "right",
                  glfw.KEY_TAB: "tab", glfw.KEY_ESCAPE: "escape", glfw.KEY_LEFT_SHIFT: "shift",
                  glfw.KEY_RIGHT_SHIFT: "shift"})

    def on_key(window, key, scancode, action, mods):
        if action != glfw.REPEAT and key in names:
            print(f"@key {'down' if action == glfw.PRESS else 'up'} {names[key]}", flush=True)

    def on_focus(window, focused):
        print(f"@viewer {'focus' if focused else 'blur'}", flush=True)

    glfw.set_key_callback(viewer.window, on_key)
    glfw.set_window_focus_callback(viewer.window, on_focus)


def render_viewer(viewer):
    """Draw one frame in the Mac window.

    The camera renderer switches to its own graphics context each time it
    renders, and the viewer doesn't switch back by itself. Without this, the
    viewer draws into the camera renderer's buffer, and some camera frames
    come out washed out with the viewer's picture mixed in (the headset's
    head camera flickered).
    """
    import glfw

    glfw.make_context_current(viewer.window)
    viewer.render()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n\n".join(__doc__.split("\n\n")[1:]))
    p.add_argument("--robot-type", default="xlerobot_playground",
                   help="a LeRobot robot type: xlerobot_playground (simulator), xlerobot_2wheels, xlerobot, ...")
    p.add_argument("--scene", default="tidy", choices=["tidy", "towel", "empty"], help="simulator scene")
    p.add_argument("--robot-kwargs", default="{}", help="robot config settings as JSON")
    p.add_argument("--cameras", default="",
                   help='real robot cameras as JSON: name to OpenCV index, or to {"index_or_path", "width", "height", "fps"}')
    p.add_argument("--convention", default=DEFAULT_CONVENTION, choices=list(CONVENTIONS),
                   help="joint zero points and directions; see lerobot_format.py")
    p.add_argument("--lead", type=float, default=None,
                   help="seconds to send the arm joints ahead by their speed, to make up for the motors' delay "
                        "(default: the simulated motors' delay, 0.04 s; 0 for a real robot until measured)")
    p.add_argument("--fps", type=int, default=None,
                   help="control steps per second (default: 60 when starting in the 3D view, so the arm moves "
                        "smoothly; 30 otherwise, like lerobot-record)")
    p.add_argument("--port", type=int, default=protocol.PORT)
    p.add_argument("--no-bonjour", action="store_true", help="don't advertise this Mac to the app")
    p.add_argument("--record", default="", metavar="NAME", help="record a dataset with this name")
    p.add_argument("--task", default="Put the cubes in the bin.", help="the task text saved with each frame")
    p.add_argument("--overwrite", action="store_true", help="replace an existing dataset")
    p.add_argument("--resume", action="store_true", help="add episodes to an existing dataset")
    p.add_argument("--scale", type=float, default=None,
                   help="robot movement per unit of hand movement (default: from the last reach calibration, or 0.8)")
    p.add_argument("--gripper-mode", default="pinch", choices=["pinch", "grab"])
    p.add_argument("--mapping", choices=["body", "relative"], default=None,
                   help="body: your arm pose sets the robot's (needs the range scan); "
                        "relative: the gripper moves as your hand moves (default: body once calibrated)")
    p.add_argument("--no-calibration", action="store_true", help="ignore the saved calibration")
    p.add_argument("--no-log", action="store_true", help="don't write a session log to workspace.nosync/vr_sessions/")
    p.add_argument("--demo", action="store_true",
                   help="record a demo video from the start: the headset view, you (Mac camera) and the simulator")
    p.add_argument("--demo-camera", default="0",
                   help="demo video camera: a number or part of a name (XLeRobotCamera --list shows them; see vr/README.md)")
    p.add_argument("--demo-microphone", default="0", help="demo video sound: none for no sound (the default microphone otherwise)")
    p.add_argument("--demo-keep-background", action="store_true",
                   help="don't blur the room behind you in the demo video's camera view")
    p.add_argument("--view", choices=["camera", "3d"], default="camera",
                   help="start in the camera view or the 3D view (the app can switch)")
    p.add_argument("--head-tracking", action="store_true", help="robot head follows your head from the start")
    p.add_argument("--no-rotation", action="store_true", help="follow hand position only, not its rotation")
    p.add_argument("--jpeg-quality", type=int, default=80)
    p.add_argument("--viewer", action="store_true", help="show the simulation in a window on the Mac")
    p.add_argument("--table-height", type=float, default=None,
                   help="real robot: the table's height above the floor (m); the gripper stays above it")
    p.add_argument("--status-lines", action="store_true",
                   help="print status as '@status {json}' lines twice a second, for a control app")
    p.add_argument("--control-stdin", action="store_true",
                   help="take JSON commands on stdin, and stop when stdin closes, for a control app")
    p.add_argument("--no-listen", action="store_true", help="don't open the network port (for tests)")
    args = p.parse_args(argv)
    if args.fps is None:
        args.fps = 60 if args.view == "3d" else 30
    return args


if __name__ == "__main__":
    main()
