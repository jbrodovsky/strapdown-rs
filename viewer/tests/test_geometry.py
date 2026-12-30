import numpy as np
from helpers import LEVEL_NORTH, ORIGIN

from strapdown_viewer import geometry
from strapdown_viewer.geometry import Plane


def test_geodetic_coordinates_of_known_places():
    # The point at 45 degrees north and 90 degrees east, 1000 m high, worked out with the textbook formula.
    normal = geometry.SEMI_MAJOR_AXIS / np.sqrt(1.0 - geometry.ECCENTRICITY_SQUARED / 2.0)
    cosine = np.sqrt(0.5)
    height = 1000.0
    y = (normal + height) * cosine
    z = (normal * (1.0 - geometry.ECCENTRICITY_SQUARED) + height) * cosine
    points = np.array([[geometry.SEMI_MAJOR_AXIS + 50.0, 0.0, 0.0], [0.0, y, z], [0.0, 0.0, 6_356_752.314245 + 7.0]])
    latitude, longitude, heights = geometry.geodetic(points)
    np.testing.assert_allclose(np.degrees(latitude), [0.0, 45.0, 90.0], atol=1e-9)
    np.testing.assert_allclose(np.degrees(longitude[:2]), [0.0, 90.0], atol=1e-9)
    np.testing.assert_allclose(heights, [50.0, 1000.0, 7.0], atol=1e-5)


def test_a_plane_points_north_east_and_down():
    plane = Plane.at(ORIGIN)
    places = ORIGIN + np.array([[0.0, 0.0, 5.0], [0.0, 6.0, 0.0], [7.0, 0.0, 0.0]])
    np.testing.assert_allclose(plane.positions(places), [[5, 0, 0], [0, 6, 0], [0, 0, -7]], atol=1e-9)


def test_roll_pitch_and_heading_of_a_turned_vehicle():
    roll, pitch, heading = np.radians([20.0, -10.0, 230.0])
    about_x = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
    about_y = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
    about_z = np.array([[np.cos(heading), -np.sin(heading), 0], [np.sin(heading), np.cos(heading), 0], [0, 0, 1]])
    turned = about_z @ about_y @ about_x
    np.testing.assert_allclose(geometry.roll_pitch_heading(turned[None]), [[20.0, -10.0, 230.0]])


def test_a_level_vehicle_that_points_north():
    attitude = geometry.ned_axes(ORIGIN[None]) @ geometry.matrices(np.array([LEVEL_NORTH]))
    np.testing.assert_allclose(attitude, [np.eye(3)], atol=1e-12)


def test_rotation_vectors_keep_the_axis_and_the_angle():
    angle = 0.3
    about_z = [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    vectors = geometry.small_rotation_vectors(np.array([about_z, np.eye(3)]))
    np.testing.assert_allclose(vectors, [[0, 0, angle], [0, 0, 0]], atol=1e-12)


def test_an_ellipsoid_has_the_covariance_that_it_was_made_from():
    covariance = np.array([[[4.0, 1.0, 0.0], [1.0, 9.0, 0.5], [0.0, 0.5, 1.0]]])
    half_axes, rotations = geometry.ellipsoids(covariance)
    np.testing.assert_allclose(np.linalg.det(rotations), 1.0)
    again = rotations @ (half_axes[:, :, None] ** 2 * np.swapaxes(rotations, 1, 2))
    np.testing.assert_allclose(again, covariance, atol=1e-12)
