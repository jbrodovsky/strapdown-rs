"""The geometry of the Earth and of attitudes, for many points at once.

Points are rows. Frames are named: `ecef` is fixed to the Earth, `ned` points north, east and down, and `body` points
forward, right and down. A `Plane` is one NED frame for a whole log, which touches the ellipsoid (WGS 84) at its origin.
In a log that is nowhere on the Earth, `ecef` has the axes of a local plane, and `ned` has the same.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

SEMI_MAJOR_AXIS = 6_378_137.0
FLATTENING = 1.0 / 298.257223563
ECCENTRICITY_SQUARED = FLATTENING * (2.0 - FLATTENING)


def geodetic(ecef: Array) -> tuple[Array, Array, Array]:
    """The latitudes and longitudes in radians, and the heights above the ellipsoid in metres."""
    x, y, z = ecef.T
    from_axis = np.hypot(x, y)
    latitude = np.arctan2(z, from_axis * (1.0 - ECCENTRICITY_SQUARED))
    # Each round makes the error some hundred times smaller.
    for _ in range(6):
        sine = np.sin(latitude)
        normal = SEMI_MAJOR_AXIS / np.sqrt(1.0 - ECCENTRICITY_SQUARED * sine**2)
        latitude = np.arctan2(z + ECCENTRICITY_SQUARED * normal * sine, from_axis)
    sine, cosine = np.sin(latitude), np.cos(latitude)
    height = from_axis * cosine + z * sine - SEMI_MAJOR_AXIS * np.sqrt(1.0 - ECCENTRICITY_SQUARED * sine**2)
    return latitude, np.arctan2(y, x), height


def ned_axes(ecef: Array) -> Array:
    """The rotations from ECEF to the NED axes at each point."""
    latitude, longitude, _ = geodetic(ecef)
    sin_lat, cos_lat, sin_lon, cos_lon = np.sin(latitude), np.cos(latitude), np.sin(longitude), np.cos(longitude)
    zero = np.zeros_like(sin_lat)
    rows = [
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        [-sin_lon, cos_lon, zero],
        [-cos_lat * cos_lon, -cos_lat * sin_lon, -sin_lat],
    ]
    return np.moveaxis(np.array(rows), 2, 0)


def rotate(rotations: Array, vectors: Array) -> Array:
    """Each vector, turned by the rotation of its row."""
    return np.einsum("...ij,...j->...i", rotations, vectors)


def matrices(wxyz: Array) -> Array:
    """The rotation matrices of unit quaternions."""
    w, x, y, z = wxyz.T
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return np.moveaxis(np.array(rows), 2, 0)


def roll_pitch_heading(body_to_ned: Array) -> Array:
    """The three angles in degrees. The heading is between 0 and 360, from north towards east."""
    roll = np.arctan2(body_to_ned[:, 2, 1], body_to_ned[:, 2, 2])
    pitch = -np.arcsin(np.clip(body_to_ned[:, 2, 0], -1.0, 1.0))
    heading = np.arctan2(body_to_ned[:, 1, 0], body_to_ned[:, 0, 0])
    return np.degrees(np.stack([roll, pitch, heading % (2 * np.pi)], axis=1))


def small_rotation_vectors(rotations: Array) -> Array:
    """The rotation vectors in radians. This isn't exact near half a turn, where an estimate is lost anyway."""
    twice_sine_axis = np.stack(
        [
            rotations[:, 2, 1] - rotations[:, 1, 2],
            rotations[:, 0, 2] - rotations[:, 2, 0],
            rotations[:, 1, 0] - rotations[:, 0, 1],
        ],
        axis=1,
    )
    sine = np.linalg.norm(twice_sine_axis, axis=1) / 2.0
    cosine = (np.trace(rotations, axis1=1, axis2=2) - 1.0) / 2.0
    angle = np.arctan2(sine, cosine)
    scale = np.divide(angle, 2.0 * sine, out=np.full_like(sine, 0.5), where=sine > 1e-9)
    return twice_sine_axis * scale[:, None]


@dataclass(frozen=True)
class Plane:
    """The NED frame whose origin is a point on or above the Earth, or in a local frame that is nowhere on it."""

    origin: Array
    axes: Array
    is_local: bool = False

    @classmethod
    def at(cls, ecef: Array) -> "Plane":
        """The plane whose origin is at `ecef`."""
        return cls(ecef, ned_axes(ecef[None])[0])

    @classmethod
    def local_at(cls, origin: Array) -> "Plane":
        """The plane with its origin at `origin` in a local frame, whose axes it has."""
        return cls(origin, np.eye(3), is_local=True)

    def ned_axes(self, ecef: Array) -> Array:
        """The rotations to the axes north, east and down at each point. A local frame has them everywhere."""
        return np.broadcast_to(self.axes, (len(ecef), 3, 3)) if self.is_local else ned_axes(ecef)

    def heights(self, ecef: Array) -> Array:
        """How high each point is in metres: above the ellipsoid, or above the origin of the local frame."""
        return -ecef[:, 2] if self.is_local else geodetic(ecef)[2]

    def positions(self, ecef: Array) -> Array:
        """The points in metres north, east and down of the origin."""
        return (ecef - self.origin) @ self.axes.T

    def attitudes(self, body_to_ecef: Array) -> Array:
        """The rotations from the body to this plane."""
        return self.axes @ body_to_ecef


def ellipsoids(covariances: Array) -> tuple[Array, Array]:
    """The half axes (standard deviations) of covariances, and the rotations that turn the axes x, y, z into them."""
    variances, axes = np.linalg.eigh((covariances + np.swapaxes(covariances, 1, 2)) / 2.0)
    # A rotation, and not a reflection.
    axes = axes * np.where(np.linalg.det(axes) < 0.0, -1.0, 1.0)[:, None, None]
    return np.sqrt(np.maximum(variances, 0.0)), axes
