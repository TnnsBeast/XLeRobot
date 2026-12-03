"""Draws the pictures for the app's motor calibration page.

    cd ~/Developer/XLeRobot/control_app
    ~/Documents/XLeRobot/workspace.nosync/.venv/bin/python tools/make_calibration_images.py Resources/Calibration

It poses the simulated SO-101 arm at the real robot's calibration pose (every
joint at 0 degrees in the real robot's units, through lerobot_format's joint
convention) and renders:

- arm_pose.png: the arm in that pose from the side, with each joint numbered.
- joint_<n>.png: one picture per joint. The part that the joint moves is
  orange, with faint copies at both ends of its travel.

Pictures have a transparent background, so they suit light and dark mode.
"""

import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from xlerobot_rl.lerobot_format import SIM_JOINTS, real_to_sim_units
from xlerobot_rl.model import ARMS, build_model

OUT = Path(sys.argv[1])
SIZE = 900          # output pictures are SIZE x SIZE
SCALE = 3           # rendered larger, then cropped and reduced, for sharp, smooth edges
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
GREY = (0.78, 0.78, 0.80, 1)
ORANGE = (1.0, 0.55, 0.10, 1)
DARK = (0.30, 0.30, 0.33, 1)

ARM = ARMS["left"]  # the robot's left arm ("_R" in the repo model)
JOINTS = list(ARM.joints) + [ARM.gripper]
NAMES = ["Shoulder pan", "Shoulder lift", "Elbow", "Wrist flex", "Wrist roll", "Gripper"]
# How far each joint swings in its picture, in degrees either side of the pose.
SWING = [40, 40, 45, 55, 80, None]  # the gripper shows closed and open instead

model = build_model()
model.vis.global_.offwidth = model.vis.global_.offheight = SIZE * SCALE
data = mujoco.MjData(model)


def subtree(body):
    bodies = {body}
    for b in range(model.nbody):
        parent = b
        while parent and parent not in bodies:
            parent = model.body_parentid[parent]
        if parent in bodies:
            bodies.add(b)
    return bodies


def joint_body(name):
    return model.jnt_bodyid[model.joint(name).id]


ARM_ROOT = joint_body(JOINTS[0])  # the arm hangs straight off the chassis (the cart box)
ARM_GEOMS = [g for g in range(model.ngeom) if model.geom_bodyid[g] in subtree(ARM_ROOT)]
QADR = {name: model.jnt_qposadr[model.joint(name).id] for name in SIM_JOINTS}


def set_pose(overrides=None):
    real = np.zeros(14)
    real[5] = real[11] = 50  # grippers half open
    for name, value in zip(SIM_JOINTS, real_to_sim_units(real)):
        data.qpos[QADR[name]] = value
    for name, value in (overrides or {}).items():
        data.qpos[QADR[name]] = value
    mujoco.mj_forward(model, data)


def colour(highlight=()):
    for g in ARM_GEOMS:
        model.geom_matid[g] = -1
        model.geom_rgba[g] = ORANGE if model.geom_bodyid[g] in highlight else GREY


# Directions from the pose: forward is where the forearm points.
set_pose()
_elbow = data.xanchor[model.joint(ARM.joints[2]).id].copy()
_wrist = data.xanchor[model.joint(ARM.joints[3]).id].copy()
FORWARD = (_wrist - _elbow) * [1, 1, 0]
FORWARD /= np.linalg.norm(FORWARD)
LEFT = np.cross([0, 0, 1], FORWARD)
CENTRE = (data.xpos[ARM_ROOT] + _wrist) / 2 + [0, 0, 0.05]


def camera(view_dir, elevation, distance, lookat):
    """A free camera looking along view_dir (horizontal), tilted down by elevation degrees."""
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = np.degrees(np.arctan2(view_dir[1], view_dir[0]))
    cam.elevation = elevation
    return cam


def render(cam):
    """The arm alone as an RGBA picture (other geoms are cut out)."""
    renderer = mujoco.Renderer(model, SIZE * SCALE, SIZE * SCALE)
    renderer.update_scene(data, cam)
    rgb = renderer.render()
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, cam)
    seg = renderer.render()
    renderer.close()
    mask = (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(seg[..., 0], ARM_GEOMS)
    rgba = np.dstack([rgb, (mask * 255).astype(np.uint8)])
    return Image.fromarray(rgba, "RGBA")


def project(point, cam):
    """Pixel position of a world point in a render from cam (at output size)."""
    az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    pos = np.array(cam.lookat) - cam.distance * fwd
    right = np.cross(fwd, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    rel = point - pos
    f = (SIZE / 2) / np.tan(np.radians(model.vis.global_.fovy) / 2)
    z = rel @ fwd
    return SIZE / 2 + f * (rel @ right) / z, SIZE / 2 - f * (rel @ up) / z


def ghosted(main, ghosts, alpha=0.32):
    """Faint copies behind the main picture."""
    base = Image.new("RGBA", main.size, (0, 0, 0, 0))
    for ghost in ghosts:
        r, g, b, a = ghost.split()
        base = Image.alpha_composite(base, Image.merge("RGBA", (r, g, b, a.point(lambda v: int(v * alpha)))))
    return Image.alpha_composite(base, main)


def badge(draw, x, y, text, size=34):
    font = ImageFont.truetype(FONT, size)
    r = size * 0.78
    draw.ellipse((x - r, y - r, x + r, y + r), fill=(255, 140, 26, 255), outline=(40, 40, 40, 255), width=3)
    draw.text((x, y), text, font=font, fill=(25, 25, 25, 255), anchor="mm")


def label(draw, x, y, text, size=30):
    font = ImageFont.truetype(FONT, size)
    box = draw.textbbox((x, y), text, font=font, anchor="lm")
    pad = 10
    draw.rounded_rectangle((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), radius=10,
                           fill=(40, 40, 45, 235))
    draw.text((x, y), text, font=font, fill=(255, 255, 255, 255), anchor="lm")


def side_camera():
    # From the robot's left side, slightly behind and above, so the joints read clearly.
    view = -LEFT * 0.92 + FORWARD * 0.38
    return camera(view, -12, 0.9, CENTRE)


def fit(img, margin=0.10):
    """Crops a render to what it shows, squares it with a margin and reduces it to SIZE.

    Returns the picture and a function that maps render pixels to picture pixels."""
    left, top, right, bottom = img.getchannel("A").getbbox()
    side = max(right - left, bottom - top) * (1 + 2 * margin)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    x0, y0 = cx - side / 2, cy - side / 2
    canvas = Image.new("RGBA", (int(side), int(side)), (0, 0, 0, 0))
    canvas.paste(img, (int(-x0), int(-y0)))
    k = SIZE / side
    return canvas.resize((SIZE, SIZE), Image.LANCZOS), lambda x, y: ((x - x0) * k, (y - y0) * k)


def pose_picture():
    set_pose()
    colour()
    cam = side_camera()
    img, to_picture = fit(render(cam), margin=0.16)
    draw = ImageDraw.Draw(img)
    # Number each joint where it is.
    anchors = [data.xanchor[model.joint(j).id] for j in JOINTS[:5]]
    anchors.append(data.xpos[joint_body(ARM.gripper)] + FORWARD * 0.05)
    spots = [to_picture(*(np.array(project(p, cam)) * SCALE)) for p in anchors]
    spots[4] = (spots[4][0] - 10, spots[4][1] - 58)  # wrist roll sits just past wrist flex: lift its badge
    spots[5] = (spots[5][0] - 30, spots[5][1] + 50)  # gripper badge below the jaws
    for n, (x, y) in enumerate(spots, start=1):
        badge(draw, x, y, str(n))
    # The names, in the empty corner under the forearm.
    for n, name in enumerate(NAMES, start=1):
        y = SIZE - 70 - (len(NAMES) - n) * 60
        badge(draw, 50, y, str(n), size=26)
        label(draw, 86, y, name, size=28)
    img.save(OUT / "arm_pose.png")


def joint_picture(index):
    name = JOINTS[index]
    moving = subtree(joint_body(name))
    if index == 0:      # pan: seen from above
        cam = camera(-LEFT * 0.6 + FORWARD * 0.8, -62, 0.9, CENTRE)
    elif index == 4:    # wrist roll: looking back along the forearm
        cam = camera(-FORWARD * 0.85 - LEFT * 0.5, -25, 0.5, _wrist + FORWARD * 0.06)
    elif index == 5:    # gripper: close up
        cam = camera(-LEFT * 0.8 - FORWARD * 0.4, -30, 0.4, _wrist + FORWARD * 0.09)
    else:
        cam = side_camera()
    set_pose()
    middle = float(data.qpos[QADR[name]])
    if SWING[index] is None:
        lo, hi = model.jnt_range[model.joint(name).id]
        ends = [lo, hi]
    else:
        ends = [middle - np.radians(SWING[index]), middle + np.radians(SWING[index])]
    ghosts = []
    for value in ends:
        set_pose({name: value})
        colour(moving)
        ghosts.append(render(cam))
    set_pose()
    colour(moving)
    img, _ = fit(ghosted(render(cam), ghosts))
    img.save(OUT / f"joint_{index + 1}.png")



# The head has no shapes in the simulator model, so its pictures are drawings.
G = (199, 199, 204, 255)        # grey, like the arm renders
O = (255, 140, 26, 255)         # orange
EDGE = (70, 70, 76, 255)


def turned(points, degrees, pivot):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    px, py = pivot
    return [(px + (x - px) * c - (y - py) * s, py + (x - px) * s + (y - py) * c) for x, y in points]


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def shape(layer, points, fill, alpha=255):
    draw = ImageDraw.Draw(layer)
    draw.polygon(points, fill=fill[:3] + (alpha,), outline=EDGE[:3] + (alpha,), width=4)


def camera_side():
    """The camera seen from its left side, lens to the right (forward)."""
    return [rect(330, 250, 570, 400), rect(570, 290, 640, 360)]


def camera_top():
    """The camera seen from above, lens up (forward)."""
    return [rect(330, 360, 570, 500), rect(415, 300, 485, 360)]


def curved_arrow(draw, centre, radius, start, end):
    """An arc from start to end degrees (0 = right, clockwise), with a head at both ends."""
    cx, cy = centre
    draw.arc((cx - radius, cy - radius, cx + radius, cy + radius), start, end, fill=O, width=10)
    for angle, sign in ((start, -1), (end, 1)):
        a = np.radians(angle)
        tip = (cx + radius * np.cos(a), cy + radius * np.sin(a))
        tangent = np.array([-np.sin(a), np.cos(a)]) * sign
        normal = np.array([np.cos(a), np.sin(a)])
        base = np.array(tip) - tangent * 34
        draw.polygon([tip, tuple(base + normal * 20), tuple(base - normal * 20)], fill=O)


def head_body(layer):
    shape(layer, rect(410, 640, 490, 900), G)          # neck column
    shape(layer, rect(350, 520, 550, 640), G)          # servo 7
    shape(layer, rect(380, 440, 520, 520), G)          # bracket on servo 7


def head_pictures():
    # The pose: facing forward, level.
    img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    head_body(img)
    for part in camera_side():
        shape(img, part, G)
    draw = ImageDraw.Draw(img)
    draw.ellipse((420, 395, 480, 455), fill=G, outline=EDGE, width=4)  # servo 8's axle
    badge(draw, 300, 580, "7")
    badge(draw, 450, 425, "8", size=28)
    label(draw, 600, 580, "7  Head pan", size=30)
    label(draw, 600, 640, "8  Head tilt", size=30)
    draw.line((660, 325, 820, 325), fill=O, width=10)
    draw.polygon([(820, 300), (865, 325), (820, 350)], fill=O)
    label(draw, 640, 400, "Forward", size=30)
    img.save(OUT / "head_pose.png")

    # Head pan (7): from above, the camera turns left and right.
    img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    pivot = (450, 450)
    for angle in (-55, 55):
        for part in camera_top():
            shape(img, turned(part, angle, pivot), O, alpha=80)
    draw = ImageDraw.Draw(img)
    draw.ellipse((360, 360, 540, 540), fill=G, outline=EDGE, width=4)    # servo 7 under it
    for part in camera_top():
        shape(img, part, O)
    curved_arrow(draw, pivot, 250, 215, 325)
    label(draw, 300, 720, "Seen from above", size=30)
    img.save(OUT / "joint_7.png")

    # Head tilt (8): from the side, the camera nods up and down.
    img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    head_body(img)
    pivot = (450, 425)
    for angle in (-30, 30):
        for part in camera_side():
            shape(img, turned(part, angle, pivot), O, alpha=80)
    for part in camera_side():
        shape(img, part, O)
    draw = ImageDraw.Draw(img)
    draw.ellipse((420, 395, 480, 455), fill=G, outline=EDGE, width=4)
    curved_arrow(draw, pivot, 300, -40, 25)
    label(draw, 600, 760, "Seen from the side", size=30)
    img.save(OUT / "joint_8.png")


OUT.mkdir(parents=True, exist_ok=True)
head_pictures()
pose_picture()
for i in range(len(JOINTS)):
    joint_picture(i)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
