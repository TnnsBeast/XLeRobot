"""A stand-in for the Mac bridge, for testing the Vision Pro app.

It speaks the protocol in ../PROTOCOL.md: it sends welcome, status 10 times a
second and test-pattern camera frames, answers pings, and prints the hand and
command messages it gets. It checks every message against the protocol and
counts the problems. It also detects the engage gesture (thumb to middle
fingertip for 0.4 s), so scripted simulated hands show up as engaged.

Run it with the workspace Python (Pillow draws the test pattern):

    ../../../.venv/bin/python stub_server.py
    ../../../.venv/bin/python stub_server.py --duration 60 --summary /tmp/stub.json

Without Pillow, it sends no video.
"""

import argparse
import asyncio
import io
import json
import math
import socket
import struct
import sys
import time

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # video is optional
    Image = None

MAX_MESSAGE = 8 * 1024 * 1024
ACTIONS = {"engage", "disengage", "toggle_engage", "stop", "home", "reset_scene",
           "record_start", "record_save", "record_discard", "set"}
ARMS = {"left", "right", "both"}
OPTION_TYPES = {"scale": (int, float), "rotation": bool, "gripper_mode": str, "head_tracking": bool}
THUMB_TIP, INDEX_TIP, MIDDLE_TIP = 4, 9, 14


def frame(kind: int, payload: bytes) -> bytes:
    return struct.pack(">IB", len(payload) + 1, kind) + payload


def json_frame(obj: dict) -> bytes:
    return frame(1, json.dumps(obj).encode())


def video_frame(camera: str, seq: int, jpeg: bytes, w: int, h: int) -> bytes:
    header = json.dumps({"camera": camera, "seq": seq, "w": w, "h": h, "t": round(time.monotonic(), 4)}).encode()
    return frame(2, struct.pack(">H", len(header)) + header + jpeg)


def is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def check_matrix(m, name: str, problems: list) -> None:
    if not isinstance(m, list) or len(m) != 16 or not all(is_number(x) for x in m):
        problems.append(f"{name}: needs 16 numbers")
        return
    # Column-major: the bottom row is numbers 3, 7, 11 and 15.
    if any(abs(m[i]) > 1e-3 for i in (3, 7, 11)) or abs(m[15] - 1) > 1e-3:
        problems.append(f"{name}: bottom row is not 0 0 0 1 (column-major?)")
    cols = [m[0:3], m[4:7], m[8:11]]
    for i, c in enumerate(cols):
        if abs(math.sqrt(sum(v * v for v in c)) - 1) > 0.02:
            problems.append(f"{name}: rotation column {i} is not unit length")
    det = (cols[0][0] * (cols[1][1] * cols[2][2] - cols[2][1] * cols[1][2])
           - cols[1][0] * (cols[0][1] * cols[2][2] - cols[2][1] * cols[0][2])
           + cols[2][0] * (cols[0][1] * cols[1][2] - cols[1][1] * cols[0][2]))
    if abs(det - 1) > 0.05:
        problems.append(f"{name}: rotation determinant {det:.3f}, not 1")


def check_hand(hand, name: str, problems: list) -> None:
    if hand is None:
        return
    if not isinstance(hand, dict):
        problems.append(f"{name}: must be an object or null")
        return
    if not isinstance(hand.get("tracked"), bool):
        problems.append(f"{name}.tracked: must be true or false")
    check_matrix(hand.get("wrist"), f"{name}.wrist", problems)
    joints = hand.get("joints")
    if not isinstance(joints, list) or len(joints) != 81 or not all(is_number(x) for x in joints):
        problems.append(f"{name}.joints: needs 81 numbers (27 joints)")
        return
    wrist = hand["wrist"]
    if isinstance(wrist, list) and len(wrist) == 16:
        d = math.dist(joints[0:3], wrist[12:15])
        if d > 0.005:
            problems.append(f"{name}: joint 0 (wrist) is {d * 100:.1f} cm from the wrist matrix")
    # Fingertips should sit within about 25 cm of the wrist.
    for i in range(27):
        if math.dist(joints[3 * i:3 * i + 3], joints[0:3]) > 0.4:
            problems.append(f"{name}: joint {i} is more than 40 cm from the wrist")
            break


def joint(hand: dict, i: int) -> list:
    return hand["joints"][3 * i:3 * i + 3]


class Arm:
    def __init__(self):
        self.engaged = False
        self.tracked = False
        self.gripper = 100.0
        self.pinch_cm = None
        self.middle_since = None
        self.middle_armed = True  # must release before the next toggle

    def update(self, hand, now: float, gripper_mode: str, log) -> None:
        self.tracked = bool(hand and hand.get("tracked"))
        if not self.tracked or len(hand.get("joints", [])) != 81:
            self.middle_since = None
            return
        pinch = math.dist(joint(hand, THUMB_TIP), joint(hand, INDEX_TIP))
        middle = math.dist(joint(hand, THUMB_TIP), joint(hand, MIDDLE_TIP))
        self.pinch_cm = pinch * 100
        if self.engaged and gripper_mode == "pinch":
            self.gripper = max(0.0, min(100.0, (pinch - 0.015) / (0.08 - 0.015) * 100))
        if middle < 0.02 and pinch > 0.035:
            if self.middle_since is None:
                self.middle_since = now
            if self.middle_armed and now - self.middle_since >= 0.4:
                self.engaged = not self.engaged
                self.middle_armed = False
                log(f"gesture: {'engaged' if self.engaged else 'released'}")
        else:
            self.middle_since = None
            if middle > 0.04:
                self.middle_armed = True

    def status(self) -> dict:
        return {"engaged": self.engaged, "tracked": self.tracked, "gripper": round(self.gripper, 1),
                "error_mm": 0.0, "limited": False}


class Session:
    def __init__(self, args):
        self.args = args
        self.arms = {"left": Arm(), "right": Arm()}
        self.options = {"scale": 0.8, "rotation": True, "gripper_mode": "pinch", "head_tracking": False}
        self.recording = {"enabled": True, "active": False, "busy": False, "seconds": 0.0,
                          "episode": 0, "saved": 0, "task": "Test task from the stub server."}
        self.record_start = None
        self.writer = None
        self.stats = {"connections": 0, "hello": 0, "hands": 0, "commands": [], "drive": 0, "pings": 0,
                      "problems": 0, "problem_examples": [], "gestures": 0, "video_sent": 0,
                      "video_dropped": 0, "seq_gaps": 0, "simulated_hands": None}
        self.last_seq = None
        self.last_hands = None
        self.hands_times = []
        self.drive = (0.0, 0.0)
        self.font = None
        if Image is not None:
            try:
                self.font = ImageFont.load_default(size=28)
                self.small_font = ImageFont.load_default(size=16)
            except TypeError:
                self.font = self.small_font = ImageFont.load_default()

    def log(self, text: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)

    def problem(self, text: str) -> None:
        self.stats["problems"] += 1
        if len(self.stats["problem_examples"]) < 20:
            self.stats["problem_examples"].append(text)
        if self.stats["problems"] <= 20:
            self.log(f"PROTOCOL PROBLEM: {text}")

    def send(self, data: bytes) -> None:
        if self.writer is not None and not self.writer.is_closing():
            self.writer.write(data)

    # Incoming

    def handle(self, kind: int, payload: bytes) -> None:
        if kind != 1:
            self.problem(f"the app sent kind {kind}; only kind 1 (JSON) goes from app to Mac")
            return
        try:
            msg = json.loads(payload)
        except ValueError:
            self.problem("a message was not valid JSON")
            return
        if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
            self.problem("a message has no type")
            return
        handler = getattr(self, f"on_{msg['type']}", None)
        if handler is None:
            self.problem(f"unknown message type {msg['type']!r}")
            return
        handler(msg)

    def on_hello(self, msg: dict) -> None:
        self.stats["hello"] += 1
        self.stats["simulated_hands"] = msg.get("simulated_hands")
        for key, kind in (("app", str), ("version", int), ("device", str), ("simulated_hands", bool)):
            if not isinstance(msg.get(key), kind):
                self.problem(f"hello.{key} missing or wrong type")
        self.log(f"hello: {msg}")
        self.send(json_frame({
            "type": "welcome", "version": 1, "robot": "stub_server",
            "cameras": [{"name": "head", "w": 640, "h": 480},
                        {"name": "left_wrist", "w": 320, "h": 240},
                        {"name": "right_wrist", "w": 320, "h": 240}],
            "options": self.options,
            "recording": {"enabled": True, "task": self.recording["task"]},
            "can_reset": True, "can_drive": True,
        }))

    def on_hands(self, msg: dict) -> None:
        self.stats["hands"] += 1
        now = time.monotonic()
        self.hands_times.append(now)
        problems = []
        if not isinstance(msg.get("seq"), int):
            problems.append("hands.seq must be an integer")
        elif self.last_seq is not None and msg["seq"] != self.last_seq + 1:
            if msg["seq"] <= self.last_seq:
                problems.append(f"hands.seq went from {self.last_seq} to {msg['seq']}")
            else:
                self.stats["seq_gaps"] += 1  # dropped on purpose when the network is slow
        self.last_seq = msg.get("seq") if isinstance(msg.get("seq"), int) else self.last_seq
        if not is_number(msg.get("t")):
            problems.append("hands.t must be a number")
        check_matrix(msg.get("head"), "head", problems)
        for side in ("left", "right"):
            if side not in msg:
                problems.append(f"hands.{side} is missing (use null)")
            check_hand(msg.get(side), side, problems)
        for p in problems:
            self.problem(p)
        self.last_hands = msg
        before = sum(a.engaged for a in self.arms.values())
        for side, arm in self.arms.items():
            hand = msg.get(side) if isinstance(msg.get(side), dict) else None
            arm.update(hand, now, self.options["gripper_mode"], lambda t, s=side: self.log(f"{s} {t}"))
        if sum(a.engaged for a in self.arms.values()) != before:
            self.stats["gestures"] += 1

    def on_command(self, msg: dict) -> None:
        action = msg.get("action")
        self.stats["commands"].append({k: v for k, v in msg.items() if k != "type"})
        self.log(f"command: {msg}")
        if action not in ACTIONS:
            self.problem(f"unknown command action {action!r}")
            return
        if action in ("engage", "disengage", "toggle_engage"):
            arm = msg.get("arm")
            if arm not in ARMS:
                self.problem(f"{action} needs arm left, right or both, not {arm!r}")
                return
            for side in (("left", "right") if arm == "both" else (arm,)):
                a = self.arms[side]
                a.engaged = {"engage": True, "disengage": False}.get(action, not a.engaged)
        elif action == "stop":
            for a in self.arms.values():
                a.engaged = False
            self.drive = (0.0, 0.0)
        elif action == "set":
            key, value = msg.get("key"), msg.get("value")
            if key not in OPTION_TYPES or not isinstance(value, OPTION_TYPES[key]) or isinstance(value, bool) != (OPTION_TYPES[key] is bool):
                self.problem(f"bad set: key {key!r} value {value!r}")
                return
            if key == "gripper_mode" and value not in ("pinch", "grab"):
                self.problem(f"bad gripper_mode {value!r}")
                return
            self.options[key] = value
            self.send(json_frame({"type": "toast", "text": f"{key} set to {value}", "level": "info"}))
        elif action == "record_start":
            self.recording.update(active=True, seconds=0.0)
            self.recording["episode"] += 1
            self.record_start = time.monotonic()
        elif action in ("record_save", "record_discard"):
            if self.recording["active"]:
                self.recording["active"] = False
                if action == "record_save":
                    self.recording["saved"] += 1
                self.send(json_frame({"type": "toast", "level": "info",
                                      "text": "Saved episode" if action == "record_save" else "Discarded episode"}))
        elif action == "reset_scene":
            self.send(json_frame({"type": "toast", "text": "Scene reset (stub)", "level": "info"}))

    def on_drive(self, msg: dict) -> None:
        self.stats["drive"] += 1
        f, t = msg.get("forward"), msg.get("turn")
        if not (is_number(f) and is_number(t) and -1 <= f <= 1 and -1 <= t <= 1):
            self.problem(f"bad drive message {msg}")
            return
        self.drive = (f, t)

    def on_ping(self, msg: dict) -> None:
        self.stats["pings"] += 1
        self.send(json_frame({"type": "pong", "id": msg.get("id"), "t": msg.get("t")}))

    # Outgoing

    def status(self) -> dict:
        if self.recording["active"] and self.record_start is not None:
            self.recording["seconds"] = round(time.monotonic() - self.record_start, 1)
        return {"type": "status", "arms": {s: a.status() for s, a in self.arms.items()},
                "options": self.options, "recording": self.recording, "fps": 30.0}

    def test_pattern(self, camera: str, seq: int, w: int, h: int) -> bytes:
        colors = {"head": (30, 60, 110), "left_wrist": (40, 90, 160), "right_wrist": (160, 90, 40)}
        img = Image.new("RGB", (w, h), colors.get(camera, (60, 60, 60)))
        d = ImageDraw.Draw(img)
        x = (seq * 6) % w
        d.rectangle([x, 0, x + w // 16, h], fill=(230, 230, 230))
        for i in range(0, w, w // 8):
            d.line([i, 0, i, h], fill=(255, 255, 255, 60))
        font = self.font if camera == "head" else self.small_font
        lines = [f"STUB {camera}", f"frame {seq}  {time.strftime('%H:%M:%S')}"]
        if camera == "head":
            for side, arm in self.arms.items():
                pinch = f"{arm.pinch_cm:.1f} cm" if arm.pinch_cm is not None else "-"
                state = "ENGAGED" if arm.engaged else "free"
                lines.append(f"{side}: {state}  tracked={arm.tracked}  pinch {pinch}  gripper {arm.gripper:.0f}")
            lines.append(f"drive forward {self.drive[0]:+.2f} turn {self.drive[1]:+.2f}")
        y = 12
        for line in lines:
            d.text((14, y), line, fill=(255, 255, 255), font=font)
            y += 40 if camera == "head" else 22
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        return buf.getvalue()

    async def stream(self) -> None:
        seq = 0
        next_tick = time.monotonic()
        while True:
            next_tick += 1 / 30
            await asyncio.sleep(max(0.0, next_tick - time.monotonic()))
            seq += 1
            if self.writer is None:
                continue
            if seq % 3 == 0:
                self.send(json_frame(self.status()))
            if self.args.no_video or Image is None:
                continue
            for camera, w, h, every in (("head", 640, 480, 1), ("left_wrist", 320, 240, 2), ("right_wrist", 320, 240, 2)):
                if seq % every:
                    continue
                if self.writer.transport.get_write_buffer_size() > 256_000:
                    self.stats["video_dropped"] += 1
                    continue
                self.send(video_frame(camera, seq, self.test_pattern(camera, seq, w, h), w, h))
                self.stats["video_sent"] += 1

    async def report(self) -> None:
        while True:
            await asyncio.sleep(2)
            now = time.monotonic()
            self.hands_times = [t for t in self.hands_times if now - t < 2]
            if self.last_hands is None:
                continue
            parts = [f"hands {len(self.hands_times) / 2:.0f}/s"]
            for side in ("left", "right"):
                h = self.last_hands.get(side)
                arm = self.arms[side]
                if isinstance(h, dict) and isinstance(h.get("wrist"), list) and len(h["wrist"]) == 16:
                    p = h["wrist"][12:15]
                    parts.append(f"{side}: wrist ({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f}) pinch "
                                 f"{arm.pinch_cm:.1f}cm {'ENGAGED' if arm.engaged else 'free'}")
                else:
                    parts.append(f"{side}: none")
            parts.append(f"problems {self.stats['problems']}")
            self.log(" | ".join(parts))

    async def client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self.writer is not None:
            self.log("new connection replaces the old one")
            self.writer.close()
        sock = writer.get_extra_info("socket")
        if sock is not None and sock.family in (socket.AF_INET, socket.AF_INET6):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.writer = writer
        self.stats["connections"] += 1
        self.last_seq = None
        self.log(f"connection from {writer.get_extra_info('peername')}")
        try:
            while True:
                head = await reader.readexactly(4)
                (length,) = struct.unpack(">I", head)
                if length < 1 or length > MAX_MESSAGE:
                    self.problem(f"bad message length {length}")
                    break
                body = await reader.readexactly(length)
                self.handle(body[0], body[1:])
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            self.log("connection closed")
            if self.writer is writer:
                self.writer = None
                for a in self.arms.values():
                    a.engaged = False
            writer.close()


async def main() -> None:
    p = argparse.ArgumentParser(description="Stand-in Mac bridge for testing the Vision Pro app.")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--duration", type=float, default=0, help="stop after this many seconds (0 runs until Ctrl+C)")
    p.add_argument("--summary", help="write a JSON summary here when stopping")
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()

    session = Session(args)
    server = await asyncio.start_server(session.client, args.host, args.port)
    session.log(f"stub server listening on {args.host}:{args.port}"
                + ("" if Image is not None else " (no Pillow, so no video)"))
    tasks = [asyncio.create_task(session.stream()), asyncio.create_task(session.report())]
    try:
        if args.duration > 0:
            await asyncio.sleep(args.duration)
        else:
            await asyncio.Event().wait()
    finally:
        for t in tasks:
            t.cancel()
        server.close()
        summary = dict(session.stats)
        summary["hands_per_second"] = round(summary["hands"] / args.duration, 1) if args.duration else None
        text = json.dumps(summary, indent=2)
        print(text, flush=True)
        if args.summary:
            with open(args.summary, "w") as f:
                f.write(text)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
