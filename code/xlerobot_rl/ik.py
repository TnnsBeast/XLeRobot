"""Inverse kinematics (IK) for one XLeRobot arm.

The solver finds joint angles that put the grasp point at a target position.
It can also point the gripper in a given direction (for example, straight
down) and turn the wrist so the jaws close along a given direction.

The arm has five joints, so it can meet a position (3 numbers) and a pointing
direction (2 numbers) at the same time. The wrist roll joint then sets which
way the jaws close. The grasp point is 1 cm off the roll axis, so turning the
wrist moves it slightly. After it sets the roll, the solver corrects the
position with the other four joints.
"""

import mujoco
import numpy as np

from xlerobot_rl.model import ArmNames

# In the fixed-jaw body frame, the gripper points along -y, which is also the
# wrist roll axis. The jaws open and close along x.
POINT_AXIS = np.array([0.0, -1.0, 0.0])
CLOSE_AXIS = np.array([1.0, 0.0, 0.0])

# A folded arm pose: shoulder raised, elbow bent down. Pointing the gripper
# down near table height needs a pose like this. From the straight-forward
# zero pose, the solver tends to get stuck at the shoulder's lower limit.
FOLDED_POSE = np.array([0.0, 1.2, 1.8, 0.5, 0.0])


class ArmIK:
    def __init__(self, model: mujoco.MjModel, arm: ArmNames):
        self.model = model
        self.data = mujoco.MjData(model)  # scratch data, so the caller's is untouched
        joint_ids = [model.joint(name).id for name in arm.joints]
        self.qpos_idx = np.array([model.jnt_qposadr[j] for j in joint_ids])
        self.dof_idx = np.array([model.jnt_dofadr[j] for j in joint_ids])
        self.low = model.jnt_range[joint_ids, 0]
        self.high = model.jnt_range[joint_ids, 1]
        self.site_id = model.site(arm.grasp_site).id
        self.jaw_body = model.body(arm.fixed_jaw_body).id
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def solve(
        self,
        qpos: np.ndarray,
        target: np.ndarray,
        point_dir: np.ndarray | None = None,
        close_dir: np.ndarray | None = None,
        restarts: int = 0,
        rng: np.random.Generator | None = None,
        tolerance: float = 0.002,
    ) -> tuple[np.ndarray, float]:
        """Return arm joint angles (5) that reach target, and the error left.

        qpos is a full MjData.qpos. The solver starts from its arm joints and
        changes only those. point_dir is the direction the gripper should
        point, in world coordinates. close_dir is the horizontal direction the
        jaws should close along; it only applies when point_dir is given.

        If the first try misses by more than tolerance (m, or rad for the
        pointing direction), the solver tries again from FOLDED_POSE and then
        from up to `restarts` random poses, and keeps the best answer.
        """
        start = qpos[self.qpos_idx]
        q, error = self._solve_from(qpos, start, target, point_dir)
        seeds = [FOLDED_POSE]
        if restarts:
            rng = rng or np.random.default_rng()
            seeds += list(rng.uniform(self.low, self.high, size=(restarts, len(self.low))))
        for seed in seeds:
            if error <= tolerance:
                break
            q2, error2 = self._solve_from(qpos, np.clip(seed, self.low, self.high), target, point_dir)
            if error2 < error:
                q, error = q2, error2

        if point_dir is not None and close_dir is not None:
            q[4] = self.roll_for_close_dir(q, close_dir)
            q, error = self._solve_from(qpos, q, target, point_dir, fixed_roll=True)
        return q, error

    def refine(self, qpos, q, target, point_dir=None, fixed_roll=False, iterations=10):
        """Move q toward a solution for target with a few solver steps.

        This suits a target that moves a little each control step. Starting
        from the last step's answer, a few iterations are enough. Returns the
        joint angles and the error left.
        """
        return self._solve_from(qpos, q, target, point_dir, fixed_roll=fixed_roll, iterations=iterations)

    def _solve_from(self, qpos, q, target, point_dir, fixed_roll=False,
                    iterations=60, damping=1e-3, max_step=0.2):
        d = self.data
        d.qpos[:] = qpos
        q = q.copy()
        joints = slice(0, 4) if fixed_roll else slice(0, 5)
        for _ in range(iterations):
            err, jac = self._error_and_jacobian(q, target, point_dir)
            if np.linalg.norm(err) < 1e-4:
                break
            jac = jac[:, joints]
            # Damped least squares: a stable version of the pseudo-inverse.
            step = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(len(err)), err)
            norm = np.linalg.norm(step)
            if norm > max_step:
                step *= max_step / norm
            q[joints] = np.clip(q[joints] + step, self.low[joints], self.high[joints])
        err, _ = self._error_and_jacobian(q, target, point_dir)
        return q, float(np.linalg.norm(err))

    def _error_and_jacobian(self, q, target, point_dir):
        d = self.data
        d.qpos[self.qpos_idx] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        err = target - d.site_xpos[self.site_id]
        mujoco.mj_jacSite(self.model, d, self._jacp, self._jacr, self.site_id)
        jac = self._jacp[:, self.dof_idx]
        if point_dir is not None:
            axis = d.xmat[self.jaw_body].reshape(3, 3) @ POINT_AXIS
            # The cross product is the rotation that turns axis toward point_dir.
            # The 0.3 weight trades about 1 degree of pointing for 5 mm of position.
            err = np.concatenate([err, 0.3 * np.cross(axis, point_dir)])
            jac = np.vstack([jac, 0.3 * self._jacr[:, self.dof_idx]])
        return err, jac

    def roll_for_close_dir(self, q: np.ndarray, close_dir: np.ndarray) -> float:
        """Return the wrist roll angle that makes the jaws close along close_dir.

        A cube's faces repeat every 90 degrees, so any of the four directions
        close_dir rotated by multiples of 90 degrees is fine. This picks the
        one that needs the smallest wrist turn.
        """
        d = self.data
        d.qpos[self.qpos_idx] = q
        mujoco.mj_kinematics(self.model, d)
        rot = d.xmat[self.jaw_body].reshape(3, 3)
        axis = rot @ POINT_AXIS
        current = rot @ CLOSE_AXIS
        # The signed angle from current to close_dir around the roll axis.
        # Rolling by +theta around the local roll axis (POINT_AXIS) turns the
        # jaws by +theta around axis.
        angle = np.arctan2(np.dot(np.cross(current, close_dir), axis), np.dot(current, close_dir))
        angle = (angle + np.pi / 4) % (np.pi / 2) - np.pi / 4
        return float(np.clip(q[4] + angle, self.low[4], self.high[4]))
