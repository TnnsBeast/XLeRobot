"""Describe the simulated scene for the app's 3D view (see the 3D view section of PROTOCOL.md).

The app draws the scene itself, so the Mac sends the shapes once and then
only the pose of each moving body every step. It sends:

- the robot's two arms (from the shoulder pan joint out), not the cart,
  wheels or head, because the user stands where they are;
- everything outside the robot: floor, table, bin and loose objects, but
  not the decorative walls;
- the towel's cloth, as a mesh whose vertices move.
"""

import json
import struct

import mujoco
import numpy as np

from xlerobot_rl.model import ARMS, CHASSIS_BODY
from xlerobot_rl.vr.protocol import KIND_MESH

# Keyed by plain ints: the model stores geom types as numbers, which don't
# match the enum members as dictionary keys.
GEOM_KINDS = {
    int(mujoco.mjtGeom.mjGEOM_BOX): "box",
    int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
    int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
}
MESH = int(mujoco.mjtGeom.mjGEOM_MESH)


def subtree(model: mujoco.MjModel, root: int) -> set[int]:
    bodies = {root}
    for b in range(root + 1, model.nbody):  # MuJoCo numbers each body after its parent
        if model.body_parentid[b] in bodies:
            bodies.add(b)
    return bodies


# Ghost grippers: see-through copies of each gripper drawn where it is
# commanded to be, so the user sees at once where the robot is going while
# the real (simulated) arm catches up. Their body ids are offset by this.
GHOST_ID = 10000
GHOST_RGBA = [0.45, 0.8, 1.0, 0.35]


class SceneExporter:
    def __init__(self, model: mujoco.MjModel, ghosts: bool = True):
        self.model = m = model
        robot = subtree(m, m.body(CHASSIS_BODY).id)
        arms = set().union(*(subtree(m, m.body(arm.shoulder_body).id) for arm in ARMS.values()))
        keep = (set(range(m.nbody)) - robot) | arms
        self.geoms = [
            g for g in range(m.ngeom)
            if m.geom_bodyid[g] in keep and int(m.geom_type[g]) in GEOM_KINDS and self._rgba(g)[3] > 0
            and not m.geom(g).name.startswith("wall_")
        ]
        self.meshes = sorted({_mesh_id(m, g) for g in self.geoms if int(m.geom_type[g]) == MESH})
        # Bodies that move: any body with a drawn geom, except the world.
        self.bodies = sorted({int(m.geom_bodyid[g]) for g in self.geoms} - {0})
        # The gripper bodies that get ghosts: wrist, fixed jaw, moving jaw.
        self.ghost_bodies = []
        if ghosts:
            for arm in ARMS.values():
                wrist = np.ravel(m.body(arm.fixed_jaw_body).parentid)[0]
                self.ghost_bodies += [int(wrist), m.body(arm.fixed_jaw_body).id, m.body(arm.moving_jaw_body).id]

    def _rgba(self, g: int) -> np.ndarray:
        m = self.model
        material = m.geom_matid[g]
        return m.mat_rgba[material] if material >= 0 else m.geom_rgba[g]

    def description(self) -> dict:
        m = self.model
        geoms = []
        for g in self.geoms:
            mesh = _mesh_id(m, g) if int(m.geom_type[g]) == MESH else None
            geoms.append({
                "body": int(m.geom_bodyid[g]),
                "kind": GEOM_KINDS[int(m.geom_type[g])],
                "mesh": mesh,
                "size": _round(m.geom_size[g]),
                "pos": _round(m.geom_pos[g]),
                "quat": _round(m.geom_quat[g]),
                "rgba": _round(self._rgba(g), 3),
            })
        for g in self.geoms:
            if int(m.geom_bodyid[g]) in self.ghost_bodies:
                geoms.append({**geoms[self.geoms.index(g)], "body": GHOST_ID + int(m.geom_bodyid[g]),
                              "rgba": GHOST_RGBA})
        flex = None
        if m.nflex:
            elements = m.flex_elem[m.flex_elemdataadr[0]: m.flex_elemdataadr[0] + 3 * m.flex_elemnum[0]]
            flex = {"nvert": int(m.flex_vertnum[0]), "faces": [int(v) for v in elements],
                    "rgba": _round(m.flex_rgba[0], 3)}
        return {
            "type": "scene", "active": True, "geoms": geoms, "flex": flex,
            "meshes": [{"id": i, "nvert": int(m.mesh_vertnum[i]), "nface": int(m.mesh_facenum[i])} for i in self.meshes],
        }

    def mesh_messages(self):
        """One kind-3 message per mesh: positions, smooth normals and triangles."""
        m = self.model
        for i in self.meshes:
            vertices = m.mesh_vert[m.mesh_vertadr[i]: m.mesh_vertadr[i] + m.mesh_vertnum[i]].astype(np.float32)
            faces = m.mesh_face[m.mesh_faceadr[i]: m.mesh_faceadr[i] + m.mesh_facenum[i]].astype(np.uint32)
            normals = vertex_normals(vertices, faces)
            header = json.dumps({"mesh": i, "nvert": len(vertices), "nface": len(faces)}, separators=(",", ":")).encode()
            payload = (struct.pack(">H", len(header)) + header + vertices.astype("<f4").tobytes()
                       + normals.astype("<f4").tobytes() + faces.astype("<u4").tobytes())
            yield struct.pack(">IB", len(payload) + 1, KIND_MESH) + payload

    def poses(self, data: mujoco.MjData, root: np.ndarray, ghosts: dict | None = None) -> dict:
        """The scene_pose message. ghosts maps a gripper body id to its
        commanded pose (position and quaternion, MuJoCo world coordinates)."""
        message = {
            "type": "scene_pose",
            "root": [round(float(v), 5) for v in np.asarray(root).T.reshape(16)],
            "bodies": {str(b): _round(np.concatenate([data.xpos[b], data.xquat[b]]), 4) for b in self.bodies},
        }
        for body, pose in (ghosts or {}).items():
            message["bodies"][str(GHOST_ID + body)] = _round(pose, 4)
        if self.model.nflex:
            message["flex"] = _round(data.flexvert_xpos.reshape(-1), 4)
        return message


def _mesh_id(model: mujoco.MjModel, geom: int) -> int:
    """A mesh geom's mesh id. (MuJoCo 4 stores geom_dataid as one-element rows.)"""
    return int(np.ravel(model.geom_dataid[geom])[0])


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Smooth normals: each vertex gets the area-weighted average of its faces' normals."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    face_normals = np.cross(b - a, c - a)  # length is twice the area, which weights it
    normals = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(normals, faces[:, k], face_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(lengths, 1e-12)


def _round(values, digits: int = 5) -> list[float]:
    return [round(float(v), digits) for v in np.asarray(values).reshape(-1)]
