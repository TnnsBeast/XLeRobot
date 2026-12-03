"""Check the whole Mac side of Vision Pro teleop in about 20 seconds, without a headset.

It runs the bridge on the simulated playground and connects the fake
headset (fake_headset.py) to it through a socket pair, so it needs no
network port. The fake headset engages both arms with the gesture, moves
them, pinches, records one episode, saves it and resets the scene. Then
this checks that:

- camera frames and status reached the headset at about the right rates,
- both arms engaged, moved and closed their grippers,
- the episode was saved to a LeRobot dataset with every camera.

    python -m xlerobot_rl.vr.selftest

It writes the dataset to workspace.nosync/datasets/vr_selftest/ and the
headset's view to /tmp/xlerobot_vr_selftest/.
"""

import asyncio
import json
import socket
import threading
import time

import numpy as np

from xlerobot_rl.utils import DATASETS_DIR
from xlerobot_rl.vr import fake_headset, teleop

SECONDS = 17.0
SAVE_DIR = "/tmp/xlerobot_vr_selftest"


def main():
    args = teleop.parse_args(["--no-bonjour", "--no-calibration", "--no-log", "--record", "vr_selftest", "--overwrite",
                              "--task", "Self-test: move both arms."])
    bridge = teleop.Bridge(args)
    bridge.start(listen=False)
    bridge_end, headset_end = socket.socketpair()
    bridge.server.attach(bridge_end)

    headset_args = fake_headset.parse_args([
        "--seconds", str(SECONDS), "--save-dir", SAVE_DIR,
        "--command", "2.5", "record_start", "--command", "12.5", "record_save", "--command", "15.5", "reset_scene",
    ])
    result = {}
    thread = threading.Thread(target=lambda: result.update(report=asyncio.run(fake_headset.run(headset_args, headset_end))))
    thread.start()

    grippers = {side: [] for side in ("left", "right")}
    positions = {side: [] for side in ("left", "right")}
    step_times = []
    start = time.monotonic()
    while thread.is_alive():
        tick = time.monotonic()
        bridge.step()
        step_times.append(time.monotonic() - tick)
        for side, arm in bridge.controller.arms.items():
            grippers[side].append(arm.gripper)
            positions[side].append(arm.ik.forward(bridge.controller.qpos, arm.q)[0])
        time.sleep(max(0.0, bridge.period - (time.monotonic() - tick)))
    elapsed = time.monotonic() - start
    report = result["report"]
    bridge.close()

    checks = []

    def check(name, ok, detail):
        checks.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    frames = report["frames"]
    check("head frames", frames.get("head", 0) > 20 * elapsed, f"{frames.get('head', 0)} in {elapsed:.0f} s")
    for camera in ("left_wrist", "right_wrist"):
        check(f"{camera} frames", frames.get(camera, 0) > 6 * elapsed, f"{frames.get(camera, 0)} in {elapsed:.0f} s")
    check("welcome", report["welcome"] is not None and report["welcome"]["robot"] == "xlerobot_playground",
          json.dumps(report["welcome"])[:120] if report["welcome"] else "none")
    check("both arms engaged", report["engaged_seen"] == {"left", "right"}, f"{sorted(report['engaged_seen'])}")
    for side in ("left", "right"):
        path = np.array(positions[side])
        travel = float(np.linalg.norm(path.max(axis=0) - path.min(axis=0)))
        check(f"{side} gripper moved", travel > 0.05, f"{travel * 100:.1f} cm across its path")
        check(f"{side} gripper closed and opened", min(grippers[side]) < 15 and max(grippers[side]) > 85,
              f"from {min(grippers[side]):.0f} to {max(grippers[side]):.0f}")
    toasts = " | ".join(report["toasts"])
    check("episode saved", "Saved episode 1" in toasts, toasts[:200])
    check("scene reset", "Scene reset." in toasts, "")
    info_path = DATASETS_DIR / "vr_selftest" / "meta" / "info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
        videos = sorted(k for k, v in info["features"].items() if v["dtype"] == "video")
        check("dataset", info["total_episodes"] == 1 and len(videos) == 3,
              f"{info['total_episodes']} episode, {info['total_frames']} frames, videos {videos}")
    else:
        check("dataset", False, f"{info_path} missing")
    step_ms = 1000 * np.array(step_times)
    check("step time", np.median(step_ms) < 25, f"median {np.median(step_ms):.1f} ms, 95th percentile {np.percentile(step_ms, 95):.1f} ms")
    print(f"\n{sum(checks)} of {len(checks)} checks passed. The headset's view is in {SAVE_DIR}/.")
    raise SystemExit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
