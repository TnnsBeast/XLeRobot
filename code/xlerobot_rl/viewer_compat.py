"""Make the mujoco-python-viewer package work with MuJoCo 4.

The viewer (mujoco_viewer) moves the camera with mjv_moveCamera(model,
action, dx, dy, scene, camera), the MuJoCo 3 form. MuJoCo 4 dropped the
scene argument, so dragging or scrolling in a viewer window raised a
TypeError, and the error ended whatever program had the window open (the
teleop bridge, in a live session).

Call make_viewer_compatible() before opening a viewer. It's safe to call
more than once.
"""

import mujoco


def make_viewer_compatible() -> None:
    original = mujoco.mjv_moveCamera
    if getattr(original, "_accepts_scene", False):
        return

    def move_camera(model, action, reldx, reldy, *rest):
        # The camera is always last; MuJoCo 3 callers also pass the scene before it.
        return original(model, action, reldx, reldy, rest[-1])

    move_camera._accepts_scene = True
    mujoco.mjv_moveCamera = move_camera
