"""Shared setup for XLeRobot RL tasks: the model, arm lookups and rendering."""

import math
import time

import gymnasium as gym
import mujoco
import numpy as np

from xlerobot_rl.model import ARMS, CHASSIS_BODY, TARGET_BODY, build_model

# With randomize=True, these arm values are multiplied by a random factor in
# the given range at the start of every episode. Nobody has measured the real
# values, so a policy that works across these ranges has a better chance on
# the real robot.
ARM_RANDOMIZATION = {
    "stiffness": (0.8, 1.2),  # motor kp
    "armature": (0.7, 1.3),
    "frictionloss": (0.5, 1.5),
}


class XLeRobotEnv(gym.Env):
    """Base class for single-arm XLeRobot tasks.

    A subclass sets action_space and observation_space, and implements reset()
    and step(). This class builds the model, looks up the arm's joints and
    motors, and handles rendering. With randomize=True, a subclass should call
    randomize_physics() and then update_model_constants() at the start of
    each episode.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(
        self,
        arm: str = "left",
        control_hz: int = 20,
        episode_seconds: float = 5.0,
        render_mode: str | None = None,
        camera: str = "front",
        width: int = 640,
        height: int = 480,
        table: bool = False,
        cube: bool = False,
        randomize: bool = False,
    ):
        self.model = build_model(table=table, cube=cube)
        self.data = mujoco.MjData(self.model)
        m = self.model

        self.arm = ARMS[arm]
        substeps = 1.0 / (control_hz * m.opt.timestep)
        if abs(substeps - round(substeps)) > 1e-6:
            # Shrink the physics step slightly so a whole number of them fits in
            # each control step. At 30 Hz, the 2 ms step becomes 1.96 ms.
            m.opt.timestep = 1.0 / (control_hz * math.ceil(substeps))
        self.frame_skip = round(1.0 / (control_hz * m.opt.timestep))
        self.control_hz = control_hz
        self.max_steps = round(episode_seconds * control_hz)
        self.metadata = {**self.metadata, "render_fps": control_hz}

        joint_ids = [m.joint(name).id for name in self.arm.joints]
        self.qpos_idx = np.array([m.jnt_qposadr[j] for j in joint_ids])
        self.qvel_idx = np.array([m.jnt_dofadr[j] for j in joint_ids])
        self.act_idx = np.array([actuator_for_joint(m, j) for j in joint_ids])
        self.joint_low = m.jnt_range[joint_ids, 0]
        self.joint_high = m.jnt_range[joint_ids, 1]

        jaw = m.joint(self.arm.gripper).id
        self.jaw_qpos_idx = m.jnt_qposadr[jaw]
        self.jaw_qvel_idx = m.jnt_dofadr[jaw]
        self.jaw_act_idx = actuator_for_joint(m, jaw)

        self.site_id = m.site(self.arm.grasp_site).id
        self.shoulder_id = m.body(self.arm.shoulder_body).id
        self.chassis_id = m.body(CHASSIS_BODY).id
        self.mocap_id = m.body_mocapid[m.body(TARGET_BODY).id]
        self.arm_geoms = subtree_geoms(m, self.shoulder_id)

        # The nominal arm values, so randomize_physics() can scale from them.
        self.randomize = randomize
        self._rand_acts = np.append(self.act_idx, self.jaw_act_idx)
        self._rand_dofs = np.append(self.qvel_idx, self.jaw_qvel_idx)
        self._nominal_kp = m.actuator_gainprm[self._rand_acts, 0].copy()
        self._nominal_kv = -m.actuator_biasprm[self._rand_acts, 2].copy()
        self._nominal_armature = m.dof_armature[self._rand_dofs].copy()
        self._nominal_frictionloss = m.dof_frictionloss[self._rand_dofs].copy()
        self._const_data = None

        self.render_mode = render_mode
        self.camera = camera
        self.width, self.height = width, height
        self._renderer = None
        self._viewer = None
        self._last_frame_time = None
        self._warned_no_screen = False
        # Text shown in the top-right corner of the live window (render_mode="human").
        self.overlay = ""

    # Rendering

    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, self.height, self.width)
            self._renderer.update_scene(self.data, camera=self.camera)
            return self._renderer.render()
        if self.render_mode == "human":
            self._render_window()
        return None

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None and self._viewer.is_alive:
            self._viewer.close()
        self._viewer = None

    def _render_window(self):
        import glfw
        import mujoco_viewer

        if self._viewer is None:
            # With no screen (for example, while the displays sleep), the viewer
            # crashes the whole process. Run without a window instead.
            glfw.init()
            if not glfw.get_monitors():
                if not self._warned_no_screen:
                    print("No screen found (are the displays asleep?). Running without a window.")
                    self._warned_no_screen = True
                return
            from xlerobot_rl.viewer_compat import make_viewer_compatible

            make_viewer_compatible()
            self._viewer = mujoco_viewer.MujocoViewer(self.model, self.data, hide_menus=True)
            self._viewer.cam.lookat[:] = [0.0, 0.35, 0.85]
            self._viewer.cam.distance = 1.6
            self._viewer.cam.azimuth = 60.0
            self._viewer.cam.elevation = -25.0
        if self._viewer.is_alive:
            # Camera renderers (mujoco.Renderer) switch to their own graphics
            # context and the viewer doesn't switch back by itself. Without
            # this, it draws into a camera renderer's buffer and corrupts
            # some camera images.
            glfw.make_context_current(self._viewer.window)
            if self.overlay:
                # The viewer clears its text after each frame, so set it every time.
                self._viewer._overlay[mujoco.mjtGridPos.mjGRID_TOPRIGHT] = [self.overlay, ""]
            self._viewer.render()
        # Wait so the window plays at real speed.
        now = time.time()
        if self._last_frame_time is not None:
            wait = 1.0 / self.metadata["render_fps"] - (now - self._last_frame_time)
            if wait > 0:
                time.sleep(wait)
        self._last_frame_time = time.time()

    # Helpers for subclasses

    def randomize_physics(self):
        """Scale the arm's motor stiffness, armature and joint friction randomly.

        Each value gets its own factor from ARM_RANDOMIZATION. The motor
        damping scales with the square root of the stiffness factor, so the
        motors stay just as well damped.
        """
        m, rng, n = self.model, self.np_random, len(self._rand_acts)
        stiffness = rng.uniform(*ARM_RANDOMIZATION["stiffness"], size=n)
        m.actuator_gainprm[self._rand_acts, 0] = self._nominal_kp * stiffness
        m.actuator_biasprm[self._rand_acts, 1] = -self._nominal_kp * stiffness
        m.actuator_biasprm[self._rand_acts, 2] = -self._nominal_kv * np.sqrt(stiffness)
        m.dof_armature[self._rand_dofs] = self._nominal_armature * rng.uniform(
            *ARM_RANDOMIZATION["armature"], size=n
        )
        m.dof_frictionloss[self._rand_dofs] = self._nominal_frictionloss * rng.uniform(
            *ARM_RANDOMIZATION["frictionloss"], size=n
        )

    def update_model_constants(self):
        """Recompute values MuJoCo derives from masses and inertias.

        Call this after changing masses, inertias or armature in the model.
        Without it, a cube with a new mass can make the simulation unstable.
        mj_setConst overwrites the MjData it gets, so it uses a scratch one.
        """
        if self._const_data is None:
            self._const_data = mujoco.MjData(self.model)
        mujoco.mj_setConst(self.model, self._const_data)

    def grasp_point(self) -> np.ndarray:
        return self.data.site_xpos[self.site_id].copy()

    def to_robot_frame(self, point: np.ndarray) -> np.ndarray:
        """Express a world point in the robot's frame, relative to the arm's shoulder."""
        rot = self.data.xmat[self.chassis_id].reshape(3, 3)
        return rot.T @ (point - self.data.xpos[self.shoulder_id])


def actuator_for_joint(model: mujoco.MjModel, joint_id: int) -> int:
    for a in range(model.nu):
        if (
            model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
            and model.actuator_trnid[a, 0] == joint_id
        ):
            return a
    raise ValueError(f"No actuator drives joint {model.joint(joint_id).name}")


def subtree_geoms(model: mujoco.MjModel, root_body: int) -> set[int]:
    """Return the ids of all geoms on root_body and the bodies below it."""
    bodies = {root_body}
    # MuJoCo numbers each body after its parent, so one pass finds them all.
    for b in range(root_body + 1, model.nbody):
        if model.body_parentid[b] in bodies:
            bodies.add(b)
    return {g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies}
