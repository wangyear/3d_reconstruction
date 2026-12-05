import unittest
from types import SimpleNamespace

import numpy as np

from space_lidar_relative_navigation.config import InputConfig, Ros2InputConfig, load_config
from space_lidar_relative_navigation.io.scan_source import (
    FileScanSource,
    LivoxRos2ScanSource,
    PointCloud2Ros2ScanSource,
    create_scan_source,
)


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

    def test_pointcloud2_source_does_not_import_ros_until_started(self):
        source = create_scan_source(
            InputConfig(
                source="pointcloud2_ros2",
                ros2=Ros2InputConfig(
                    lidar_topic="/sensors/lidar/points_raw",
                    point_message_type="pointcloud2",
                    point_time_unit="s",
                    point_time_reference="absolute",
                    ros_domain_id=14,
                ),
            )
        )

        self.assertIsInstance(source, PointCloud2Ros2ScanSource)
        self.assertEqual(source.config.ros_domain_id, 14)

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

    def test_pointcloud2_source_preserves_hap_absolute_point_times(self):
        source = PointCloud2Ros2ScanSource(
            Ros2InputConfig(
                point_message_type="pointcloud2",
                point_time_unit="s",
                point_time_reference="absolute",
                use_imu=False,
            )
        )
        dtype = np.dtype(
            {
                "names": ["x", "y", "z", "intensity", "tag", "timestamp"],
                "formats": ["<f4", "<f4", "<f4", "<f4", "u1", "<f8"],
                "offsets": [0, 4, 8, 12, 16, 17],
                "itemsize": 25,
            }
        )
        payload = np.zeros(2, dtype=dtype)
        payload["x"] = [1.0, 4.0]
        payload["y"] = [2.0, 5.0]
        payload["z"] = [3.0, 6.0]
        payload["timestamp"] = [10.0, 10.1]
        fields = [
            SimpleNamespace(name="x", offset=0, datatype=7),
            SimpleNamespace(name="y", offset=4, datatype=7),
            SimpleNamespace(name="z", offset=8, datatype=7),
            SimpleNamespace(name="intensity", offset=12, datatype=7),
            SimpleNamespace(name="tag", offset=16, datatype=2),
            SimpleNamespace(name="timestamp", offset=17, datatype=8),
        ]
        source._on_lidar(
            SimpleNamespace(
                width=2,
                height=1,
                point_step=25,
                is_bigendian=False,
                fields=fields,
                data=payload.tobytes(),
                header=SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=0)),
            )
        )

        frame, _, imu_covered = source._next_frame()

        self.assertIsNotNone(frame)
        self.assertAlmostEqual(frame.timestamp_s, 10.0)
        np.testing.assert_allclose(frame.point_time_offsets_s, [0.0, 0.1])
        self.assertFalse(imu_covered)


if __name__ == "__main__":
    unittest.main()
