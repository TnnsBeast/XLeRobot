"""Message framing for the Vision Pro teleop link (see code/vr/PROTOCOL.md).

Each message is a 4-byte big-endian length, a 1-byte kind, and a payload.
Kind 1 is a JSON object. Kind 2 is a video frame: a 2-byte header length, a
JSON header, and JPEG bytes. Kind 3 is mesh data for the 3D view.
"""

import asyncio
import json
import struct

import numpy as np

PORT = 8765
SERVICE_TYPE = "_xleteleop._tcp"
VERSION = 1

KIND_JSON = 1
KIND_VIDEO = 2
KIND_MESH = 3  # mesh data for the 3D view; see scene3d.py
MAX_MESSAGE = 8 * 1024 * 1024

# The 27 hand-skeleton joints, in the order the app sends them.
JOINT_NAMES = [
    "wrist",
    "thumbKnuckle", "thumbIntermediateBase", "thumbIntermediateTip", "thumbTip",
    "indexFingerMetacarpal", "indexFingerKnuckle", "indexFingerIntermediateBase",
    "indexFingerIntermediateTip", "indexFingerTip",
    "middleFingerMetacarpal", "middleFingerKnuckle", "middleFingerIntermediateBase",
    "middleFingerIntermediateTip", "middleFingerTip",
    "ringFingerMetacarpal", "ringFingerKnuckle", "ringFingerIntermediateBase",
    "ringFingerIntermediateTip", "ringFingerTip",
    "littleFingerMetacarpal", "littleFingerKnuckle", "littleFingerIntermediateBase",
    "littleFingerIntermediateTip", "littleFingerTip",
    "forearmWrist", "forearmArm",
]
JOINT = {name: i for i, name in enumerate(JOINT_NAMES)}


class ProtocolError(Exception):
    pass


def encode_json(message: dict) -> bytes:
    payload = json.dumps(message, separators=(",", ":")).encode()
    return struct.pack(">IB", len(payload) + 1, KIND_JSON) + payload


def encode_video(camera: str, seq: int, jpeg: bytes, width: int, height: int, t: float) -> bytes:
    header = json.dumps(
        {"camera": camera, "seq": seq, "w": width, "h": height, "t": round(t, 4)}, separators=(",", ":")
    ).encode()
    return struct.pack(">IBH", 1 + 2 + len(header) + len(jpeg), KIND_VIDEO, len(header)) + header + jpeg


def decode_video(payload: bytes) -> tuple[dict, bytes]:
    """Split a kind-2 payload into its header and JPEG bytes."""
    (header_length,) = struct.unpack(">H", payload[:2])
    header = json.loads(payload[2 : 2 + header_length])
    return header, payload[2 + header_length :]


async def read_message(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    """Read one message and return its kind and payload."""
    length, kind = struct.unpack(">IB", await reader.readexactly(5))
    if length < 1 or length > MAX_MESSAGE:
        raise ProtocolError(f"bad message length {length}")
    return kind, await reader.readexactly(length - 1)


def matrix_from_list(values) -> np.ndarray:
    """A 4x4 matrix from 16 numbers in column-major order."""
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (16,):
        raise ProtocolError(f"a matrix needs 16 numbers, got {values.shape}")
    return values.reshape(4, 4).T


def matrix_to_list(matrix: np.ndarray) -> list[float]:
    """16 numbers in column-major order, rounded to 4 decimal places."""
    return [round(float(v), 4) for v in np.asarray(matrix).T.reshape(16)]
