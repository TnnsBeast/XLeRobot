"""Measure how well Vision Pro teleop maps a person's hands onto the robot, in simulation.

A simulated person stands in front of the robot's table and reaches for
points across it with each hand, in smooth human-like movements. Their
shoulders sit a little away from where the bridge estimates them, as a real
person's would. Their hand poses go through the real teleop controller and
the physics simulation, as in a live session, and this measures:

- error: in the 3D view, how far the robot's drawn grasp point is from the
  person's pinch point (cm), over the whole run and while holding still;
- lag: how far behind the hand the drawn gripper trails (ms);
- reach: how often the robot couldn't get to where the hand was.

    python -m xlerobot_rl.vr.eval_teleop

Use it to compare settings before trying them in the headset.
"""

import argparse
import json
import math
from dataclasses import dataclass, field

import numpy as np

from xlerobot_rl.model import TABLE_TOP_Z
from xlerobot_rl.playground import Playground
from xlerobot_rl.vr import synthetic as S
from xlerobot_rl.vr.hands import parse_hands
from xlerobot_rl.vr.protocol import JOINT
from xlerobot_rl.vr.replay import _parabola_minimum
from xlerobot_rl.vr.retarget import TeleopController, TeleopOptions

SIDES = ("left", "right")


@dataclass
class Person:
    """A standing person, in ARKit world coordinates (y up, facing -z)."""

    head: np.ndarray = field(default_factory=lambda: S.head_matrix((0.0, 1.62, 0.0)))
    # Real shoulders: 2 cm wider and 3 cm lower than the bridge's estimate
    # from the neck, and 3 cm further back.
    shoulders: dict = field(default_factory=lambda: {"left": np.array([-0.20, 1.42, 0.13]),
                                                     "right": np.array([0.20, 1.42, 0.13])})
    arm_reach: float = 0.64  # shoulder to pinch point, arm straight


PINCH = 0.04  # the simulated person's thumb-to-index gap while reaching (m)


def pinch_offset(side: str) -> np.ndarray:
    """Where the pinch point (between thumb and index tips) sits from the palm, in the hand's own frame."""
    joints = S.hand_joints(pinch=PINCH, side=side)
    pinch = 0.5 * (joints[JOINT["thumbTip"]] + joints[JOINT["indexFingerTip"]])
    return pinch - S.palm_offset(side)


def grasp_rotation(pitch_down: float, yaw: float) -> np.ndarray:
    """A hand pose for grasping: fingers forward, tilted down by pitch_down, turned left by yaw."""
    return S.rotation_about([0, 1, 0], yaw) @ S.rotation_about([1, 0, 0], -pitch_down) @ S.PALM_DOWN


def min_jerk(a, b, s):
    s = np.clip(s, 0.0, 1.0)
    return a + (b - a) * (10 * s**3 - 15 * s**4 + 6 * s**5)


def reach_plan(person: Person, rng, table_height: float, moves: int = 12):
    """For each hand, a list of (pinch point, rotation) waypoints over the table in front.

    table_height is the virtual table's top in ARKit coordinates: a person
    sees it and keeps their hands above it.
    """
    plans = {}
    for side, sign in (("left", -1), ("right", 1)):
        points = []
        for _ in range(moves):
            # In front, from just above the table to 30 cm above it, 25 to 55 cm out.
            x = person.shoulders[side][0] + sign * rng.uniform(-0.15, 0.2)
            y = table_height + rng.uniform(0.03, 0.30)
            z = person.shoulders[side][2] - rng.uniform(0.3, 0.55)
            point = np.array([x, y, z])
            offset = point - person.shoulders[side]
            distance = np.linalg.norm(offset)
            point = person.shoulders[side] + offset * min(1.0, 0.95 * person.arm_reach / distance)
            rotation = grasp_rotation(rng.uniform(0.2, 0.9), rng.uniform(-0.4, 0.4))
            points.append((point, rotation))
        plans[side] = points
    return plans


def run(options: dict | None = None, seconds_per_move: float = 1.6, hold: float = 0.7, seed: int = 0,
        fps: int = 60, motor_kp: float | None = None, prediction: float = 0.0, person: Person | None = None,
        max_joint_speed: float = 8.0, filter_cutoff: float | None = None, lead: float | None = None,
        verbose: bool = False) -> dict:
    """Run the reach plan through the controller and simulator. Returns the
    measurements. max_joint_speed and lead (None: the motors' delay) default
    to what the bridge uses for the simulator."""
    person = person or Person()
    rng = np.random.default_rng(seed)
    world = Playground("empty", fps=fps, seed=seed)
    if motor_kp is not None:
        set_motor_stiffness(world, motor_kp)
    controller = TeleopController(TeleopOptions(**{"view": "3d", **(options or {})}),
                                  min_height=world.min_height, calibration_file=None,
                                  max_joint_speed=max_joint_speed,
                                  lead=world.motor_lag if lead is None else lead)
    if filter_cutoff is not None:
        for arm in controller.arms.values():
            arm._pinch_filter.min_cutoff = filter_cutoff
    controller.sync(world.joint_positions())
    # Place the robot on the person, then plan reaches over the table they see.
    controller.update(parse_hands(S.hands_message(0, 0.0, person.head, None, None)), (0, 0), 0.0, 1.0 / fps)
    table_height = float((controller.placement @ np.array([0.0, 0.40, TABLE_TOP_Z, 1.0]))[1])
    plans = reach_plan(person, rng, table_height)
    offsets = {side: pinch_offset(side) for side in SIDES}
    dt = 1.0 / fps
    t = 0.0
    log = {side: {"want": [], "got": []} for side in SIDES}
    holding = {side: [] for side in SIDES}

    def hands_at(time):
        """The person's hands at a time; with prediction, the poses a little ahead."""
        messages = {}
        for side in SIDES:
            plan = plans[side]
            total = seconds_per_move + hold
            k = min(int(time // total), len(plan) - 1)
            s = (time - k * total) / seconds_per_move
            start = plan[k - 1] if k > 0 else plan[0]
            point = min_jerk(start[0], plan[k][0], s)
            rotation = plan[k][1] if s >= 1 else start[1]
            palm = point - rotation @ offsets[side]
            messages[side] = (S.hand_message(palm, rotation, side, pinch=PINCH), point, s >= 1.0)
        return messages

    first = hands_at(0.0)
    frame = parse_hands(S.hands_message(0, 0.0, person.head, first["left"][0], first["right"][0]))
    controller.update(frame, (0, 0), t, dt)  # places the robot
    controller.handle_command({"action": "engage", "arm": "both"}, frame)
    end = len(plans["left"]) * (seconds_per_move + hold)
    while t < end:
        t += dt
        now = hands_at(t)
        sent = hands_at(t + prediction) if prediction else now
        frame = parse_hands(S.hands_message(0, t, person.head, sent["left"][0], sent["right"][0]))
        targets = controller.update(frame, (0, 0), t, dt)
        world.set_targets(targets)
        world.step()
        if t < 2.0:
            continue  # the arms are still moving onto the hands
        for side, arm in controller.arms.items():
            site = world.data.site_xpos[world.model.site(arm.ik.model.site(arm.ik.site_id).name).id]
            got = (controller.placement @ np.append(site, 1.0))[:3]
            want = now[side][1]
            log[side]["want"].append(want)
            log[side]["got"].append(got)
            if now[side][2]:
                holding[side].append(np.linalg.norm(got - want))
    world.close()

    errors = np.concatenate([np.linalg.norm(np.array(log[s]["got"]) - np.array(log[s]["want"]), axis=1) for s in SIDES])
    hold_errors = np.concatenate([holding[s] for s in SIDES])
    lags = [estimate_lag(np.array(log[s]["want"]), np.array(log[s]["got"]), dt) for s in SIDES]
    result = {
        "error_cm": round(100 * float(np.median(errors)), 1),
        "error_p90_cm": round(100 * float(np.percentile(errors, 90)), 1),
        "still_error_cm": round(100 * float(np.median(hold_errors)), 1),
        "lag_ms": round(1000 * float(np.mean(lags))),
    }
    if verbose:
        print(json.dumps(result))
    return result


def estimate_lag(want: np.ndarray, got: np.ndarray, dt: float, max_lag: float = 0.6) -> float:
    """The delay that best lines up the drawn gripper's path with the hand's (s)."""
    errors = []
    for shift in range(int(max_lag / dt) + 1):
        a = want[: len(want) - shift] if shift else want
        errors.append(float(np.mean(np.linalg.norm(a - got[shift:], axis=1))))
    return _parabola_minimum(errors) * dt


def set_motor_stiffness(world: Playground, kp: float):
    """Change the simulated arm motors' stiffness, keeping them critically damped."""
    m = world.model
    for a in world.act_idx:
        old_kp = m.actuator_gainprm[a, 0]
        old_kv = -m.actuator_biasprm[a, 2]
        m.actuator_gainprm[a, 0] = kp
        m.actuator_biasprm[a, 1] = -kp
        m.actuator_biasprm[a, 2] = -old_kv * math.sqrt(kp / old_kp)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    print("Current settings:")
    run(seed=args.seed, verbose=True)


if __name__ == "__main__":
    main()
