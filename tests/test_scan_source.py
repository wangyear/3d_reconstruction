import unittest
from types import SimpleNamespace

import numpy as np

from space_lidar_relative_navigation.config import InputConfig, Ros2InputConfig, load_config
from space_lidar_relative_navigation.io.scan_source import FileScanSource, LivoxRos2ScanSource, create_scan_source


class ScanSourceTests(unittest.TestCase):
    def test_default_config_keeps_file_replay(self):
        config = load_config("configs/default.yaml")

        self.assertEqual(config.input.source, "file")
        self.assertIsInstance(create_scan_source(config.input), FileScanSource)

    def test_livox_source_does_not_import_ros_until_started(self):
        source = create_scan_source(
            InputConfig(
                source="livox_ros2",
                ros2=Ros2InputConfig(lidar_topic="/test/lidar", imu_topic="/test/imu"),
            )
        )

        self.assertIsInstance(source, LivoxRos2ScanSource)
        self.assertEqual(source.config.lidar_topic, "/test/lidar")
        self.assertEqual(source.config.imu_topic, "/test/imu")

    def test_livox_source_rejects_time_losing_message_format(self):
        with self.assertRaisesRegex(ValueError, "livox_custom"):
            LivoxRos2ScanSource(Ros2InputConfig(point_message_type="pointcloud2"))

    def test_livox_source_preserves_point_times_and_bracketing_imu(self):
        source = LivoxRos2ScanSource(Ros2InputConfig())
        for timestamp_s in (0.99, 1.0, 1.1, 1.11):
            source._on_imu(
                SimpleNamespace(
                    header=SimpleNamespace(
                        stamp=SimpleNamespace(sec=int(timestamp_s), nanosec=round((timestamp_s % 1) * 1e9))
                    ),
                    angular_velocity=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                    linear_acceleration=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                )
            )
        source._on_lidar(
            SimpleNamespace(
                timebase=1_000_000_000,
                points=[
                    SimpleNamespace(x=1.0, y=2.0, z=3.0, offset_time=0),
                    SimpleNamespace(x=4.0, y=5.0, z=6.0, offset_time=100_000_000),
                ],
            )
        )

        frame, imu_samples, imu_covered = source._next_frame()

        self.assertIsNotNone(frame)
        self.assertAlmostEqual(frame.timestamp_s, 1.0)
        np.testing.assert_allclose(frame.point_time_offsets_s, [0.0, 0.1])
        self.assertTrue(imu_covered)
        self.assertEqual(len(imu_samples), 4)


if __name__ == "__main__":
    unittest.main()
