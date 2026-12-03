"""Replay a logged teleop session through the controller and simulator, and measure it.

The bridge logs every session (workspace.nosync/vr_sessions/). This feeds a
log's hand data and button presses back through the current controller and
physics, as if the user were doing it again, so changes to the mapping can
be judged on real movements:

    python -m xlerobot_rl.vr.replay                     # the newest log
    python -m xlerobot_rl.vr.replay vr_sessions/20261128-133729.jsonl

It reports, over the time each arm was engaged:

- blocked: the hand was somewhere the arm couldn't reach (beyond reach,
  below the table), so the gripper stopped short;
- error: how far the drawn grasp point was from the pinch point (3D view);
- lag: how far behind the pinch point the drawn grasp point trails (3D view);
- roll at the stop: the wrist roll sat at the end of its range;
- extra gripper swings: the gripper's pointing direction turned more than
  45 degrees within 0.3 s while the hand's turned less than 20 degrees;
- at a joint stop: time each joint spent at the end of its range.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from xlerobot_rl.model import WORKSPACE
from xlerobot_rl.playground import Playground
from xlerobot_rl.vr.hands import parse_hands
from xlerobot_rl.vr.retarget import TeleopController, TeleopOptions

SIDES = ("left", "right")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def replay(records: list[dict], verbose: bool = False, **controller_kwargs) -> dict:
    """Run a session's records through a fresh controller and simulator. Returns measurements."""
    first = records[0]["options"]
    options = TeleopOptions(**{k: first[k] for k in ("scale", "rotation", "gripper_mode", "mapping", "view", "size")
                               if k in first})
    world = Playground("tidy", fps=60, seed=0)
    controller_kwargs = {"max_joint_speed": 8.0, "lead": world.motor_lag, **controller_kwargs}  # as the bridge does
    controller = TeleopController(options, min_height=world.min_height, calibration_file=None, **controller_kwargs)
    controller.sync(world.joint_positions())
    site_ids = {side: world.model.site(arm.ik.model.site(arm.ik.site_id).name).id
                for side, arm in controller.arms.items()}
    stats = {side: {"steps": 0, "blocked": 0, "roll_stop": 0, "errors": [], "free_errors": [], "flex": [],
                    "pointing": [], "stops": np.zeros(5), "paths": [[]]} for side in SIDES}
    previous_t = None
    for record in records:
        t = record["t"]
        dt = 1 / 60 if previous_t is None else min(max(t - previous_t, 1e-3), 0.1)
        previous_t = t
        hands = None
        if record["hands"]:
            try:
                hands = parse_hands(record["hands"])
            except Exception:
                hands = None
        for command in record["commands"]:
            if command.get("action") in ("reset_scene", "record_start", "record_save", "record_discard"):
                continue
            controller.handle_command(command, hands)
        targets = controller.update(hands, (0.0, 0.0), t, dt)
        world.set_targets(targets)
        world.set_base_speed(0.0, 0.0)
        world.step()
        for side, arm in controller.arms.items():
            s = stats[side]
            hand = hands.hand(side) if hands else None
            if not arm.engaged or hand is None or not hand.tracked:
                s["flex"].append(None)
                s["pointing"].append(None)
                if s["paths"][-1]:
                    s["paths"].append([])  # a new stretch of engaged tracking
                continue
            s["steps"] += 1
            s["blocked"] += arm.limited
            s["roll_stop"] += abs(abs(arm.q[4]) - np.pi) < 0.05
            s["stops"] += (np.abs(arm.q - arm.ik.low) < 0.02) | (np.abs(arm.q - arm.ik.high) < 0.02)
            _, jaw = arm.ik.forward(controller.qpos, arm.q)
            s["flex"].append(jaw @ np.array([0.0, -1.0, 0.0]))  # the gripper's pointing direction
            s["pointing"].append(-hand.frame(side)[:, 2])
            if controller.placement is not None:
                drawn = (controller.placement @ np.append(world.data.site_xpos[site_ids[side]], 1.0))[:3]
                error = np.linalg.norm(drawn - hand.pinch_pose()[0])
                s["paths"][-1].append((t, hand.pinch_pose()[0], drawn))
                s["errors"].append(error)
                if not arm.limited:
                    s["free_errors"].append(error)
    world.close()

    result = {}
    for side, s in stats.items():
        steps = max(s["steps"], 1)
        flex, pointing = s["flex"], s["pointing"]
        swings = 0
        for i in range(len(flex) - 18):
            if flex[i] is None or flex[i + 18] is None:
                continue
            hand_turn = np.degrees(np.arccos(np.clip(np.dot(pointing[i], pointing[i + 18]), -1, 1)))
            gripper_turn = np.degrees(np.arccos(np.clip(np.dot(flex[i], flex[i + 18]), -1, 1)))
            if gripper_turn > 45 and hand_turn < 20:
                swings += 1
        errors = np.array(s["errors"]) if s["errors"] else np.array([np.nan])
        free = np.array(s["free_errors"]) if s["free_errors"] else np.array([np.nan])
        result[side] = {
            "tracked_engaged_s": round(s["steps"] / 60, 1),
            "blocked_pct": round(100 * s["blocked"] / steps, 1),
            "error_cm": round(100 * float(np.nanmedian(errors)), 1),
            "error_p90_cm": round(100 * float(np.nanpercentile(errors, 90)), 1),
            "unblocked_error_cm": round(100 * float(np.nanmedian(free)), 1),
            "unblocked_error_p90_cm": round(100 * float(np.nanpercentile(free, 90)), 1),
            "lag_ms": _lag_ms(s["paths"]),
            "roll_at_stop_pct": round(100 * s["roll_stop"] / steps, 1),
            "extra_gripper_swings": swings,
            "at_stop_pct": dict(zip(("pan", "lift", "elbow", "flex", "roll"), np.round(100 * s["stops"] / steps, 1).tolist())),
        }
    if verbose:
        for side, r in result.items():
            print(f"{side:5s}: " + ", ".join(f"{k} {v}" for k, v in r.items()))
    return result


def _lag_ms(paths: list, max_lag: float = 0.4, step: float = 1 / 60) -> float | None:
    """The delay that best lines up the drawn grasp point's path with the
    pinch point's, over stretches of at least 2 s, resampled to 60 a second."""
    pairs = []
    for path in paths:
        if len(path) < 2 or path[-1][0] - path[0][0] < 2.0:
            continue
        times = np.array([p[0] for p in path])
        grid = np.arange(times[0], times[-1], step)
        want = np.stack([np.interp(grid, times, [p[1][k] for p in path]) for k in range(3)], axis=1)
        got = np.stack([np.interp(grid, times, [p[2][k] for p in path]) for k in range(3)], axis=1)
        pairs.append((want, got))
    if not pairs:
        return None
    errors = []
    for shift in range(int(max_lag / step) + 1):
        parts = [np.linalg.norm(w[: len(w) - shift] - g[shift:], axis=1) for w, g in pairs if len(w) > shift + 10]
        errors.append(float(np.mean(np.concatenate(parts))))
    return round(1000 * step * _parabola_minimum(errors))


def _parabola_minimum(values: list[float]) -> float:
    """Where the smallest value lies, between samples: the minimum of a
    parabola through it and its neighbors."""
    i = int(np.argmin(values))
    if 0 < i < len(values) - 1:
        a, b, c = values[i - 1], values[i], values[i + 1]
        if a - 2 * b + c > 0:
            return i + 0.5 * (a - c) / (a - 2 * b + c)
    return float(i)


def newest_log() -> Path:
    logs = sorted((WORKSPACE / "vr_sessions").glob("*.jsonl"))
    if not logs:
        raise SystemExit("No session logs in workspace.nosync/vr_sessions/ yet.")
    return logs[-1]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("log", nargs="?", type=Path, help="a session log (default: the newest)")
    args = p.parse_args()
    path = args.log or newest_log()
    print(f"Replaying {path.name}")
    replay(load(path), verbose=True)


if __name__ == "__main__":
    main()
