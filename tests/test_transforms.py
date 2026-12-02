import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from space_lidar_relative_navigation.transforms import invert_transform, make_transform, transform_points


class TransformTests(unittest.TestCase):
    def test_inverse_round_trip(self):
        rotation = Rotation.from_euler("xyz", [12.0, -5.0, 30.0], degrees=True).as_matrix()
        transform = make_transform(rotation, np.array([1.0, -2.0, 0.3]))

        identity = invert_transform(transform) @ transform

        np.testing.assert_allclose(identity, np.eye(4), atol=1e-10)

    def test_transform_points(self):
        transform = make_transform(np.eye(3), np.array([1.0, 2.0, 3.0]))
        points = np.array([[0.0, 0.0, 0.0], [1.0, -1.0, 2.0]])

        actual = transform_points(points, transform)

        np.testing.assert_allclose(actual, np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 5.0]]))


if __name__ == "__main__":
    unittest.main()

