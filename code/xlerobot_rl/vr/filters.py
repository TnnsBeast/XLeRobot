"""Smoothing filters for hand tracking.

The One Euro filter (Casiez, Roussel and Vogel, CHI 2012) smooths strongly
when the hand is slow, which hides jitter, and lightly when it moves fast,
which keeps the delay low. It is the usual choice for VR hand input.
"""

import math

import numpy as np


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 6.0, d_cutoff: float = 1.0):
        """min_cutoff (Hz) sets the smoothing at rest. beta sets how fast the
        cutoff rises with speed (units per second)."""
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self):
        self._x = None
        self._dx = None
        self._t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x is None:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = t - self._t
        if dt <= 0:
            return self._x.copy()
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self._dx))
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        self._t = t
        return self._x.copy()


class RotationFilter:
    """A One Euro filter on a rotation, through its quaternion."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 1.0):
        self._filter = OneEuroFilter(min_cutoff, beta)
        self._last = None

    def reset(self):
        self._filter.reset()
        self._last = None

    def __call__(self, rotation: np.ndarray, t: float) -> np.ndarray:
        q = matrix_to_quat(rotation)
        # q and -q are the same rotation. Keep the sign continuous, or the
        # filter would average opposite quaternions.
        if self._last is not None and np.dot(q, self._last) < 0:
            q = -q
        self._last = q
        smooth = self._filter(q, t)
        return quat_to_matrix(smooth / np.linalg.norm(smooth))


def matrix_to_quat(m: np.ndarray) -> np.ndarray:
    """A unit quaternion (w, x, y, z) from a 3x3 rotation matrix."""
    w = math.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = math.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2
    y = math.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2
    z = math.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2
    x = math.copysign(x, m[2, 1] - m[1, 2])
    y = math.copysign(y, m[0, 2] - m[2, 0])
    z = math.copysign(z, m[1, 0] - m[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
