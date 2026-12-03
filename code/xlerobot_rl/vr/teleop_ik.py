"""Inverse kinematics for teleop: follow a moving gripper pose every control step.

This builds on ArmIK (xlerobot_rl/ik.py). Teleop needs three changes:

- It starts from the last step's answer and runs a few iterations, because
  the target moves only a little between steps.
- It follows the full wrist roll. ArmIK picks the smallest roll that lines
  the jaws up with a cube's faces, which repeat every 90 degrees.
- Position always comes first. The shoulder pan, shoulder lift and elbow
  put the gripper where the hand is. The wrist tilt then matches the hand's
  tilt only as far as that doesn't move the gripper ("null space" control).
  The arm has five joints, so it can't match every hand orientation, and
  near full reach it has no freedom left for tilt at all. Mixing the two
  goals with weights instead kept the arm from ever straightening.

All angles are sim joint angles in radians, for one arm's five joints.
"""

import math

import mujoco
import numpy as np

from xlerobot_rl.ik import CLOSE_AXIS, POINT_AXIS, ArmIK
from xlerobot_rl.model import ArmNames

# Damping for the two solver stages. More damping keeps the steps small and
# smooth near full reach, where the arm loses a direction of motion.
POSITION_DAMPING = 1e-3
TILT_DAMPING = 1e-2
MAX_STEP = 0.2  # rad per solver iteration
LIFT_JOINTS = slice(0, 4)  # pan, shoulder lift, elbow, wrist tilt; roll is set on its own
TILT_GAIN = 0.5  # how much of the tilt correction to take per iteration; less makes the wrist calmer

# Teleop keeps the arm inside these ranges, tighter than the joints allow.
# Measured in the model: the forearm hits the arm's own shoulder when the
# elbow folds past about 140 degrees with the shoulder level, up to 176
# degrees with it raised 90 degrees; the wrist hits the arm past about 90
# degrees; and a shoulder past about 126 degrees flips the arm over its own
# top. In a live session the solver went to all three, and physics then held
# the arm far from where it was sent.
SHOULDER_LIFT_MAX = np.radians(126)
WRIST_FLEX_RANGE = (np.radians(-100), np.radians(80))
ELBOW_MARGIN = np.radians(8)
RESTART_ERROR = 0.02  # m; solve again from other poses when the answer misses by more
ARM_CLEARANCE = 0.03  # m the elbow and wrist joints stay above the table
TILT_CONTINUITY = 0.7  # weight on staying near the last tilt, against reaching the wanted one
MAX_TILT_STEP = 0.08  # rad the chosen tilt should change per solve (about 5 rad/s at 60 per second)
RESTARTS = True


def elbow_max(lift: float) -> float:
    """The most the elbow may fold at a shoulder lift, before the forearm hits the shoulder."""
    return np.radians(140) + 0.45 * max(0.0, float(lift)) - ELBOW_MARGIN


class TeleopArmIK(ArmIK):
    def __init__(self, model: mujoco.MjModel, arm: ArmNames):
        super().__init__(model, arm)
        # Reach is measured from the shoulder pitch joint, on the upper arm.
        self.shoulder_body = model.jnt_bodyid[model.joint(arm.joints[1]).id]
        self.low = self.low.copy()
        self.high = self.high.copy()
        self.high[1] = min(self.high[1], SHOULDER_LIFT_MAX)
        self.low[3], self.high[3] = max(self.low[3], WRIST_FLEX_RANGE[0]), min(self.high[3], WRIST_FLEX_RANGE[1])
        self.seeds: list[np.ndarray] = []  # natural poses to restart from when stuck (set by the controller)

    def clamp(self, q: np.ndarray) -> np.ndarray:
        q = np.clip(q, self.low, self.high)
        q[2] = min(q[2], elbow_max(q[1]))
        return q

    def forward(self, qpos: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The grasp point and the fixed jaw's rotation for arm angles q."""
        d = self.data
        d.qpos[:] = qpos
        d.qpos[self.qpos_idx] = q
        mujoco.mj_kinematics(self.model, d)
        return d.site_xpos[self.site_id].copy(), d.xmat[self.jaw_body].reshape(3, 3).copy()

    def shoulder_position(self, qpos: np.ndarray) -> np.ndarray:
        d = self.data
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, d)
        return d.xpos[self.shoulder_body].copy()

    def track(self, qpos: np.ndarray, q_start: np.ndarray, target: np.ndarray,
              rotation: np.ndarray | None = None, iterations: int = 12) -> tuple[np.ndarray, float]:
        """Return arm angles near q_start that reach target, and the position error (m).

        rotation is the wanted fixed-jaw rotation in world coordinates. The
        solver reaches the position first, tilts the gripper toward
        rotation's pointing direction with whatever freedom is left, and sets
        the wrist roll to match rotation's roll.
        """
        point_dir = None if rotation is None else rotation @ POINT_AXIS
        q = self._solve(qpos, q_start, target, point_dir, iterations)
        if RESTARTS and self.seeds and self._miss(qpos, q, target) > RESTART_ERROR:
            # Stuck, for example folded the wrong way: try from natural poses.
            for seed in self.seeds:
                candidate = self._solve(qpos, self.clamp(np.array(seed, dtype=float)), target, point_dir, 3 * iterations)
                if self._miss(qpos, candidate, target) < self._miss(qpos, q, target) - 0.005:
                    q = candidate
        if rotation is not None:
            # Rolling moves the grasp point a little (it sits 1 cm off the
            # roll axis), so correct the position once more afterward.
            q[4] = self._roll_to_match(qpos, q, rotation @ CLOSE_AXIS)
            q = self._solve(qpos, q, target, point_dir, 4)
        position, _ = self.forward(qpos, q)
        return q, float(np.linalg.norm(target - position))

    def _miss(self, qpos, q, target) -> float:
        return float(np.linalg.norm(target - self.forward(qpos, q)[0]))

    def _solve(self, qpos, q, target, point_dir, iterations):
        d = self.data
        d.qpos[:] = qpos
        q = q.copy()
        joints = LIFT_JOINTS
        n = joints.stop - joints.start
        for _ in range(iterations):
            d.qpos[self.qpos_idx] = q
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            mujoco.mj_jacSite(self.model, d, self._jacp, self._jacr, self.site_id)
            jp_all = self._jacp[:, self.dof_idx][:, joints]
            jo_all = self._jacr[:, self.dof_idx][:, joints]
            position_error = target - d.site_xpos[self.site_id]
            tilt_error = None
            if point_dir is not None:
                axis = d.xmat[self.jaw_body].reshape(3, 3) @ POINT_AXIS
                tilt_error = np.cross(axis, point_dir)
            low = self.low[joints].copy()
            high = self.high[joints].copy()
            high[2] = min(high[2], elbow_max(q[1]))
            # Joints that would pass a limit are held there, and the others
            # solve again. Clamping after the fact instead breaks the
            # position solution whenever a joint hits a stop.
            free = np.ones(n, dtype=bool)
            for _attempt in range(n):
                step = self._step(jp_all, jo_all, position_error, tilt_error, free)
                new = q[joints] + step
                over = free & ((new < low - 1e-9) | (new > high + 1e-9))
                if not over.any():
                    break
                free &= ~over
                if not free.any():
                    break
            if np.linalg.norm(position_error) < 1e-4 and np.linalg.norm(step) < 1e-4:
                break
            norm = np.linalg.norm(step)
            if norm > MAX_STEP:
                step *= MAX_STEP / norm
            q[joints] = q[joints] + step
            q = self.clamp(q)
        return q

    @staticmethod
    def _step(jp_all, jo_all, position_error, tilt_error, free):
        """One solver step using only the free joints: position first, then
        tilt with the motions that leave the grasp point where it is."""
        n = len(free)
        step = np.zeros(n)
        jp, jo = jp_all[:, free], jo_all[:, free]
        k = jp.shape[1]
        jp_pinv = jp.T @ np.linalg.inv(jp @ jp.T + POSITION_DAMPING * np.eye(3))
        move = jp_pinv @ position_error
        if tilt_error is not None and k > 3:
            # Exact pseudo-inverse for the null space: the damped one lets
            # tilting leak into position.
            null = np.eye(k) - np.linalg.pinv(jp, rcond=1e-2) @ jp
            jo_null = jo @ null
            correction = jo_null.T @ np.linalg.solve(jo_null @ jo_null.T + TILT_DAMPING * np.eye(3),
                                                     tilt_error - jo @ move)
            move = move + TILT_GAIN * (null @ correction)
        step[free] = move
        return step

    def _roll_to_match(self, qpos, q, close_dir):
        """The wrist roll that turns the jaws' closing direction toward close_dir."""
        _, rot = self.forward(qpos, q)
        axis = rot @ POINT_AXIS
        current = rot @ CLOSE_AXIS
        # Project close_dir onto the plane the roll can reach.
        wanted = close_dir - np.dot(close_dir, axis) * axis
        if np.linalg.norm(wanted) < 1e-6:
            return q[4]
        angle = np.arctan2(np.dot(np.cross(current, wanted), axis), np.dot(current, wanted))
        return float(np.clip(q[4] + angle, self.low[4], self.high[4]))


class CollisionTable:
    """Which shoulder, elbow and wrist tilt angles make an arm hit itself or the cart.

    Measured in the model on a grid (with the base turned straight ahead and
    no roll), then grown by one grid cell for a margin. Building it takes
    about a second per arm. A one-line rule for how far the elbow may fold
    missed that tilting the wrist up lowers that limit, and in a live session
    the arm was sent into poses it physically couldn't reach.
    """

    STEP = np.radians(4.0)

    def __init__(self, model: mujoco.MjModel, arm: ArmNames, low: np.ndarray, high: np.ndarray):
        from xlerobot_rl.model import CHASSIS_BODY, ARMS as ALL_ARMS

        data = mujoco.MjData(model)
        idx = [model.jnt_qposadr[model.joint(n).id] for n in arm.joints]
        own = _subtree(model, model.body(arm.shoulder_body).id)
        others = set()
        for other in ALL_ARMS.values():
            if other is not arm:
                others |= _subtree(model, model.body(other.shoulder_body).id)
        robot = _subtree(model, model.body(CHASSIS_BODY).id) - others  # own arm, cart and head
        self.axes = [np.arange(low[i], high[i] + self.STEP, self.STEP) for i in (1, 2, 3)]
        hits = np.zeros([len(a) for a in self.axes], dtype=bool)
        for i, lift in enumerate(self.axes[0]):
            for j, elbow in enumerate(self.axes[1]):
                for k, flex in enumerate(self.axes[2]):
                    data.qpos[:] = model.qpos0
                    data.qpos[idx] = (0.0, lift, elbow, flex, 0.0)
                    mujoco.mj_kinematics(model, data)
                    mujoco.mj_collision(model, data)
                    for c in range(data.ncon):
                        b1 = model.geom_bodyid[data.contact[c].geom1]
                        b2 = model.geom_bodyid[data.contact[c].geom2]
                        if (b1 in own and b2 in robot) or (b2 in own and b1 in robot):
                            hits[i, j, k] = True
                            break
        grown = hits.copy()  # one cell of margin in every direction
        for axis in range(3):
            for shift in (1, -1):
                grown |= np.roll(hits, shift, axis=axis)
        self.hits = grown
        self.low = np.array([a[0] for a in self.axes])

    def collides(self, lift, elbow, flex) -> np.ndarray:
        cells = np.round((np.stack([lift, elbow, flex], axis=-1) - self.low) / self.STEP).astype(int)
        for axis in range(3):
            cells[..., axis] = np.clip(cells[..., axis], 0, self.hits.shape[axis] - 1)
        return self.hits[cells[..., 0], cells[..., 1], cells[..., 2]]


_COLLISION_TABLES: dict = {}


def _subtree(model, root):
    bodies = {root}
    for b in range(root + 1, model.nbody):
        if model.body_parentid[b] in bodies:
            bodies.add(b)
    return bodies


class AnalyticArmIK:
    """Closed-form inverse kinematics for one SO-101 arm, as XLeRobot's own
    kinematics and phospho do it.

    The base turns about a vertical axis, and the shoulder, elbow and wrist
    tilt joints lie in one vertical plane through it, with parallel axes. So:

    1. The base turns to face the target.
    2. For a wanted gripper tilt, the wrist joint sits a fixed distance
       behind the grasp point; shoulder and elbow reach it as a two-link
       chain (law of cosines), elbow up, the only shape the joint limits allow.
    3. The wrist tilt completes the gripper's tilt, and the roll joint turns
       the jaws to the wanted closing direction.
    4. If no joint angles give the wanted tilt within the limits, the
       nearest tilt that works is used, so position wins. If no tilt works,
       the target is out of reach and moves toward the shoulder until it fits.

    It keeps no state except to prefer the roll nearest the last one, so it
    can't get stuck or fold the arm into an odd pose, unlike a solver that
    steps from the last answer. Angles are sim joint angles in radians.
    """

    TILT_STEPS = np.radians(np.concatenate([[0.0], np.repeat(np.arange(2.0, 182.0, 2.0), 2) * np.tile([1, -1], 90)]))

    def __init__(self, model: mujoco.MjModel, arm: ArmNames, low: np.ndarray, high: np.ndarray):
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        joints = [model.joint(n).id for n in arm.joints]
        anchors = [data.xanchor[j].copy() for j in joints]
        axes = [data.xaxis[j].copy() for j in joints]
        site = model.site(arm.grasp_site).id
        grasp = data.site_xpos[site].copy()
        # Check the layout this solver assumes.
        # (The repo rounds the cart's rotation, so allow a little slack.)
        assert np.allclose(np.abs(axes[0]), [0, 0, 1], atol=1e-3), "base axis must be vertical"
        assert all(np.allclose(np.abs(a), [1, 0, 0], atol=1e-3) for a in axes[1:4]), "pitch axes must be parallel to x"
        assert all(abs(p[0] - anchors[0][0]) < 1e-3 for p in anchors[1:] + [grasp]), "arm must lie in its base plane"
        self.base = anchors[0][:2]  # the base axis, in x and y
        self.pan_sign = -np.sign(axes[0][2])  # +1: a positive pan turns forward toward +x
        self.pitch_signs = np.array([np.sign(a[0]) for a in axes[1:4]])  # +1 raises the forward end
        # Plane coordinates: u forward (world y at pan 0), v up (world z).
        plane = lambda p: np.array([p[1], p[2]])  # noqa: E731
        self.shoulder = plane(anchors[1])
        self.upper = plane(anchors[2]) - plane(anchors[1])
        self.forearm = plane(anchors[3]) - plane(anchors[2])
        self.hand = plane(anchors[4]) - plane(anchors[3])  # wrist tilt joint to roll axis, along the gripper
        offset = grasp - anchors[4]  # roll axis point to grasp point, at roll 0
        self.reach_along = float(np.dot(offset, [0, 1, 0])) + float(np.linalg.norm(self.hand))
        self.offset_up = float(offset[2])  # the grasp point's offset from the roll axis (1 cm)
        self.roll_axis_sign = np.sign(axes[4][1])
        # The jaws' closing direction at roll 0: down (-z) or up in the plane.
        closing = data.xmat[model.body(arm.fixed_jaw_body).id].reshape(3, 3) @ CLOSE_AXIS
        self.closing_sign = 1.0 if closing[2] < 0 else -1.0
        self.low, self.high = low.copy(), high.copy()
        self._min_z = -math.inf
        key = (arm.shoulder_body, tuple(np.round(low, 6)), tuple(np.round(high, 6)))
        if key not in _COLLISION_TABLES:  # the same for every copy of the model, so build it once
            _COLLISION_TABLES[key] = CollisionTable(model, arm, low, high)
        self.collisions = _COLLISION_TABLES[key]

    def solve(self, target: np.ndarray, point_dir: np.ndarray | None, close_dir: np.ndarray | None,
              q_prev: np.ndarray, min_z: float | None = None) -> tuple[np.ndarray, bool]:
        """Joint angles for a grasp point target and wanted directions (robot frame).

        Returns the angles and whether the target had to move to be reachable.
        point_dir None keeps the last tilt; close_dir None keeps the last roll.
        min_z keeps the elbow and wrist joints above that height (the table),
        so the arm doesn't reach through it to get the grasp point there.
        """
        self._min_z = -math.inf if min_z is None else min_z + ARM_CLEARANCE
        roll = float(q_prev[4])
        for _ in range(2):  # the roll moves the grasp point a little, so solve twice
            q, limited = self._solve_arm(target, point_dir, roll, q_prev)
            if close_dir is not None:
                roll = self._roll_for(q, close_dir, q_prev[4])
            q[4] = roll
        return q, limited

    def _solve_arm(self, target, point_dir, roll, q_prev):
        lateral = self.offset_up * math.sin(roll) * self.roll_axis_sign  # sideways shift of the grasp point
        up_offset = self.offset_up * math.cos(roll)
        rel = target[:2] - self.base
        horizontal = math.hypot(rel[0], rel[1])
        if horizontal < 1e-4:
            pan = float(q_prev[0])
            forward = 0.0
        else:
            forward = math.sqrt(max(horizontal**2 - lateral**2, 0.0))
            azimuth = math.atan2(rel[0], rel[1])  # from +y toward +x
            pan = self.pan_sign * (azimuth - math.atan2(lateral, forward) * self.pan_sign)
        goal = np.array([self.base[1] + forward, target[2]])  # grasp point in plane coordinates
        if point_dir is None:
            wanted = float(self.tilt_of(q_prev))
        else:
            heading = np.array([math.sin(self.pan_sign * pan), math.cos(self.pan_sign * pan)])
            wanted = math.atan2(point_dir[2], float(np.dot(point_dir[:2], heading)))
        limited = False
        q = self._plane(goal, wanted, up_offset, q_prev)
        if q is None:
            # No tilt reaches the target: it is too far, or too close to fold
            # into. Use the nearest point on the line from the shoulder that
            # works, then home in on the edge.
            limited = True
            offset = goal - self.shoulder
            distance = float(np.linalg.norm(offset))
            direction = offset / max(distance, 1e-9)
            radii = np.arange(0.04, 0.46, 0.01)
            feasible = [r for r in radii if self._plane(self.shoulder + r * direction, wanted, up_offset, q_prev) is not None]
            if feasible:
                nearest = min(feasible, key=lambda r: abs(r - distance))
                inside, outside = nearest, distance
                for _ in range(12):  # bisect between the working radius and the goal's
                    mid = 0.5 * (inside + outside)
                    if self._plane(self.shoulder + mid * direction, wanted, up_offset, q_prev) is None:
                        outside = mid
                    else:
                        inside = mid
                q = self._plane(self.shoulder + inside * direction, wanted, up_offset, q_prev)
            if q is None:
                q = np.array(q_prev[1:4], dtype=float)
        result = np.array([np.clip(pan, self.low[0], self.high[0]), *q, roll])
        return result, limited or not (self.low[0] <= pan <= self.high[0])

    def tilt_of(self, q) -> float:
        """The gripper's tilt in its plane (0 = level, positive = up)."""
        return float(np.dot(self.pitch_signs, q[1:4]))

    def _plane(self, goal, wanted_tilt, up_offset, q_prev):
        """Shoulder, elbow and wrist tilt for a grasp point in the plane, at
        the tilt nearest wanted_tilt that the limits allow. None if none do."""
        tilts = wanted_tilt + self.TILT_STEPS
        c, s = np.cos(tilts), np.sin(tilts)
        # The gripper from the wrist tilt joint to the grasp point, rotated by each tilt.
        along, up = self.reach_along, up_offset
        wrists = goal[None, :] - np.stack([c * along - s * up, s * along + c * up], axis=1)
        d = wrists - self.shoulder
        dist = np.linalg.norm(d, axis=1)
        a, b = np.linalg.norm(self.upper), np.linalg.norm(self.forearm)
        cos_inner = (dist**2 - a * a - b * b) / (2 * a * b)
        ok = (np.abs(cos_inner) <= 1.0) & (wrists[:, 1] >= self._min_z)
        best, best_cost = None, math.inf
        angle_upper0 = math.atan2(self.upper[1], self.upper[0])
        angle_fore0 = math.atan2(self.forearm[1], self.forearm[0])
        for branch in (1.0, -1.0):
            delta = branch * np.arccos(np.clip(cos_inner, -1, 1))  # angle from upper arm to forearm
            link1 = np.arctan2(d[:, 1], d[:, 0]) - np.arctan2(b * np.sin(delta), a + b * np.cos(delta))
            link2 = link1 + delta
            elbow_height = self.shoulder[1] + a * np.sin(link1)
            lift = (link1 - angle_upper0) * self.pitch_signs[0]
            elbow = ((link2 - angle_fore0) - (link1 - angle_upper0)) * self.pitch_signs[1]
            # The tilt is the sum of the signed joint angles; the hand is level at zero.
            flex = (tilts - (lift * self.pitch_signs[0] + elbow * self.pitch_signs[1])) * self.pitch_signs[2]
            lift = _wrap(lift)
            elbow = _wrap(elbow)
            flex = _wrap(flex)
            valid = (ok & (elbow_height >= self._min_z) & (lift >= self.low[1]) & (lift <= self.high[1])
                     & (elbow >= self.low[2]) & (elbow <= self.high[2])
                     & (flex >= self.low[3]) & (flex <= self.high[3]))
            valid &= ~self.collisions.collides(lift, elbow, flex)
            if not valid.any():
                continue
            # Nearest the wanted tilt, but also near the last tilt and pose, and
            # never far from the last tilt in one step: when the wanted tilt
            # became unreachable, jumping to a distant reachable one swung the
            # arm through 120 degrees, and on the way it caught under the table.
            joints = np.stack([lift, elbow, flex], axis=1)
            change = np.abs(_wrap(tilts - self.tilt_of(q_prev)))
            costs = (np.abs(self.TILT_STEPS) + TILT_CONTINUITY * change
                     + 10.0 * np.maximum(change - MAX_TILT_STEP, 0.0)
                     + 0.05 * np.linalg.norm(joints - q_prev[1:4], axis=1))
            costs[~valid] = np.inf
            i = int(np.argmin(costs))
            if costs[i] < best_cost:
                best, best_cost = joints[i], costs[i]
        return best

    def _roll_for(self, q, close_dir, roll_prev) -> float:
        """The roll that turns the jaws' closing direction toward close_dir,
        among the equivalent angles, the one nearest the last roll."""
        pan = q[0] * self.pan_sign
        tilt = self.tilt_of(q)
        heading = np.array([math.sin(pan), math.cos(pan), 0.0])
        pointing = math.cos(tilt) * heading + np.array([0.0, 0.0, math.sin(tilt)])
        # In the model, at roll 0 the jaws close "down" in the arm's plane
        # (square to the gripper), and rolling turns that direction about
        # the gripper's axis.
        up = -math.sin(tilt) * heading + np.array([0.0, 0.0, math.cos(tilt)])
        closing0 = -up * self.closing_sign
        turned = np.cross(pointing, closing0) * self.roll_axis_sign  # closing0 after a quarter turn
        wanted = close_dir - np.dot(close_dir, pointing) * pointing
        if np.linalg.norm(wanted) < 1e-6:
            return float(roll_prev)
        angle = math.atan2(float(np.dot(wanted, turned)), float(np.dot(wanted, closing0)))
        candidates = [angle + k * 2 * math.pi for k in (-1, 0, 1)]
        candidates = [r for r in candidates if self.low[4] <= r <= self.high[4]] or [float(np.clip(angle, self.low[4], self.high[4]))]
        return min(candidates, key=lambda r: abs(r - roll_prev))


def _wrap(angles):
    return (angles + np.pi) % (2 * np.pi) - np.pi
