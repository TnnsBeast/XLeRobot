"""Scripted policies that use the simulator's true object positions.

They check that a task can be solved, show what a good episode looks like,
and can record demonstrations for imitation learning.
"""

import numpy as np

from xlerobot_rl.envs.pick_cube import XLeRobotPickCubeEnv


class PickCubeExpert:
    """A scripted policy for XLeRobotPickCube-v0.

    It moves above the cube with the jaws open, goes down, closes the jaws,
    and carries the cube to the goal. Call reset() at the start of each
    episode, then act() each step.
    """

    def __init__(self, env):
        self.env: XLeRobotPickCubeEnv = env.unwrapped
        self.reset()

    def reset(self):
        self.phase = "above"
        self.phase_steps = 0
        self.grasped_steps = 0

    def act(self) -> np.ndarray:
        e = self.env
        cube = e.cube_pos()
        grasp_height = cube + [0, 0, 0.004]
        gripper = 1.0
        roll = 0.0

        if self.phase == "above":
            target = cube + [0, 0, 0.06]
            roll_error = 0.0
            if e.ee_roll:
                # Turn the wrist so the jaws close on two opposite cube faces.
                wanted = e.ik.roll_for_close_dir(e.q_cmd, e.cube_face_direction())
                roll_error = wanted - e.q_cmd[4]
                roll = np.clip(roll_error / e.max_roll_delta, -1.0, 1.0)
            if np.linalg.norm(e.grasp_point() - target) < 0.01 and abs(roll_error) < 0.03:
                self._next("down")
        elif self.phase == "down":
            target = grasp_height
            if np.linalg.norm(e.grasp_point() - target) < 0.006:
                self._next("close")
        elif self.phase == "close":
            target, gripper = grasp_height, -1.0
            # Lift only once the jaws have held the cube for a few steps and
            # the jaw has stopped moving. Lifting while the jaw still
            # bounces lets the cube slip out.
            jaw_speed = abs(e.data.qvel[e.jaw_qvel_idx])
            self.grasped_steps = self.grasped_steps + 1 if e.is_grasped() and jaw_speed < 0.3 else 0
            if self.grasped_steps >= 4 or self.phase_steps >= 30:
                self._next("lift")
        else:  # lift
            target, gripper = e.goal_pos, -1.0

        self.phase_steps += 1
        move = np.clip((target - e.ee_target) / e.max_delta, -1.0, 1.0)
        action = [*move, gripper, roll] if e.ee_roll else [*move, gripper]
        return np.array(action, dtype=np.float32)

    def _next(self, phase: str):
        self.phase = phase
        self.phase_steps = 0
        self.grasped_steps = 0
