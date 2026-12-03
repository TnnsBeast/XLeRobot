"""A stand-in for the Vision Pro app, for testing the bridge without a headset.

It connects like the app, sends simulated hands that run a short demo, and
reports what comes back: camera frames, status and notices. It saves the
newest head camera frame now and then, so you can see what the headset
would show.

    python -m xlerobot_rl.vr.fake_headset --seconds 20 --save-dir /tmp/fake_headset

The demo: both hands use the engage gesture (thumb to middle finger), move
the grippers around, pinch them closed and open, roll the right wrist, then
release with the gesture again.
"""

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

import numpy as np

from xlerobot_rl.vr import protocol
from xlerobot_rl.vr.synthetic import PALM_DOWN, hand_message, hands_message, head_matrix, rotation_about

HEAD = head_matrix((0.0, 1.2, 0.0))
LEFT_REST = np.array([-0.18, 0.95, -0.35])
RIGHT_REST = np.array([0.18, 0.95, -0.35])


def demo_pose(t: float):
    """Both hands' poses and shapes at time t (seconds) of the demo loop.

    Returns two (palm, rotation, shape) tuples. The loop lasts 16 seconds.
    """
    t = t % 16.0
    left, right = LEFT_REST.copy(), RIGHT_REST.copy()
    rotation_left = rotation_right = PALM_DOWN
    shape = {"pinch": 0.09}
    if 1.0 <= t < 1.7 or 14.0 <= t < 14.7:
        shape = {"pinch": 0.06, "middle_touch": True}  # engage or release
    elif 2.0 <= t < 6.0:
        # Trace a circle 6 cm across in front of each hand.
        a = (t - 2.0) / 4.0 * 2 * math.pi
        offset = 0.06 * np.array([math.cos(a) - 1, 0.0, math.sin(a)])
        left, right = left + offset, right + offset * [-1, 1, 1]
    elif 6.0 <= t < 9.0:
        # Reach down and forward, then pinch.
        f = min(1.0, (t - 6.0) / 1.5)
        offset = f * np.array([0.0, -0.10, -0.05])
        left, right = left + offset, right + offset
        if t >= 7.8:
            shape = {"pinch": 0.012}
    elif 9.0 <= t < 11.0:
        # Lift with the grippers closed.
        f = 1.0 - min(1.0, (t - 9.0) / 1.5)
        offset = f * np.array([0.0, -0.10, -0.05])
        left, right = left + offset, right + offset
        shape = {"pinch": 0.012}
    elif 11.0 <= t < 13.5:
        # Roll the right wrist 40 degrees and back.
        a = math.radians(40) * math.sin((t - 11.0) / 2.5 * math.pi)
        rotation_right = rotation_about([0.0, 0.0, -1.0], a) @ PALM_DOWN
    return (left, rotation_left, shape), (right, rotation_right, shape)


async def run(args, sock=None):
    """Run the demo against the bridge. Pass a connected socket to skip TCP (for tests)."""
    if sock is not None:
        reader, writer = await asyncio.open_connection(sock=sock)
    else:
        reader, writer = await asyncio.open_connection(args.host, args.port)
    writer.write(protocol.encode_json({"type": "hello", "app": "FakeHeadset", "version": protocol.VERSION,
                                       "device": "Mac", "simulated_hands": True}))
    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    report = {"frames": {}, "toasts": [], "welcome": None, "status": None, "rtt_ms": [], "engaged_seen": set()}
    start = time.monotonic()

    async def receive():
        last_saved = 0.0
        while True:
            kind, payload = await protocol.read_message(reader)
            if kind == protocol.KIND_VIDEO:
                header, jpeg = protocol.decode_video(payload)
                camera = header["camera"]
                report["frames"][camera] = report["frames"].get(camera, 0) + 1
                now = time.monotonic()
                if save_dir and camera == "head" and now - last_saved > 2.0:
                    last_saved = now
                    (save_dir / f"head_{now - start:05.1f}s.jpg").write_bytes(jpeg)
                if save_dir:
                    (save_dir / f"latest_{camera}.jpg").write_bytes(jpeg)
                continue
            message = json.loads(payload)
            kind = message.get("type")
            if kind == "welcome":
                report["welcome"] = message
                print(f"welcome: robot {message.get('robot')}, cameras {[c['name'] for c in message.get('cameras', [])]}")
            elif kind == "status":
                report["status"] = message
                for side, arm in message["arms"].items():
                    if arm["engaged"]:
                        report["engaged_seen"].add(side)
            elif kind == "toast":
                report["toasts"].append(message["text"])
                print(f"toast: {message['text']}")
            elif kind == "pong":
                report["rtt_ms"].append((time.monotonic() - message["t"]) * 1000)

    async def send():
        seq = 0
        next_ping = 0.0
        pending = sorted(args.commands_at)
        while time.monotonic() - start < args.seconds:
            t = time.monotonic() - start
            (lp, lr, ls), (rp, rr, rs) = demo_pose(t)
            message = hands_message(seq, t, HEAD, hand_message(lp, lr, "left", **ls), hand_message(rp, rr, "right", **rs))
            writer.write(protocol.encode_json(message))
            if t >= next_ping:
                writer.write(protocol.encode_json({"type": "ping", "id": seq, "t": time.monotonic()}))
                next_ping = t + 1.0
            while pending and t >= pending[0][0]:
                _, action = pending.pop(0)
                writer.write(protocol.encode_json({"type": "command", "action": action}))
            seq += 1
            await writer.drain()
            await asyncio.sleep(1.0 / args.rate)

    receiver = asyncio.create_task(receive())
    try:
        await send()
    finally:
        receiver.cancel()
        writer.close()
    elapsed = time.monotonic() - start
    frames = {camera: f"{count} ({count / elapsed:.1f}/s)" for camera, count in report["frames"].items()}
    rtt = f"{np.median(report['rtt_ms']):.1f} ms" if report["rtt_ms"] else "none"
    print(f"\nReceived frames: {frames}")
    print(f"Median round trip: {rtt}")
    print(f"Arms engaged at some point: {sorted(report['engaged_seen'])}")
    if report["status"]:
        print(f"Last status: {json.dumps(report['status']['arms'])}, fps {report['status'].get('fps')}")
    return report


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=protocol.PORT)
    p.add_argument("--seconds", type=float, default=16.0)
    p.add_argument("--rate", type=float, default=60.0, help="hands messages per second")
    p.add_argument("--save-dir", default="", help="save head camera frames here")
    p.add_argument("--command", dest="commands_at", nargs=2, action="append", default=[],
                   metavar=("SECONDS", "ACTION"), help="send a command at a time, e.g. --command 3 record_start")
    args = p.parse_args(argv)
    args.commands_at = [(float(at), action) for at, action in args.commands_at]
    return args


def main():
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
