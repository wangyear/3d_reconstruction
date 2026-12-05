from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Thread
from typing import TYPE_CHECKING, Protocol

import numpy as np

from space_lidar_relative_navigation.data_types import ImuSample, PointCloudFrame
from space_lidar_relative_navigation.io.open3d_io import discover_scans, import_open3d, read_point_cloud

if TYPE_CHECKING:
    from space_lidar_relative_navigation.config import InputConfig, Ros2InputConfig


class ScanSource(Protocol):
    """Stream local LiDAR point clouds from files, simulators, or a live sensor."""

    def __iter__(self) -> Iterator[PointCloudFrame]:
        ...


class FileScanSource:
    def __init__(self, scan_dir: Path, pattern: str):
        self.records = discover_scans(scan_dir, pattern)

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[PointCloudFrame]:
        for record in self.records:
            yield PointCloudFrame(
                frame_id=record.frame_id,
                cloud=read_point_cloud(record.path),
                source_id=str(record.path),
            )


@dataclass(slots=True)
class _PendingLivoxFrame:
    frame_id: int
    timestamp_s: float
    scan_end_s: float
    source_id: str
    points: np.ndarray
    point_time_offsets_s: np.ndarray


class LivoxRos2ScanSource:
    """Latest-frame Livox CustomMsg source with optional synchronized IMU buffering.

    The source retains Livox per-point timing and IMU samples but does not
    deskew yet. Deskew belongs in a later relative-motion front end because
    standard terrestrial LIO assumes a static world.
    """

    _TIME_SCALES = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}
    _MESSAGE_TYPE = "livox_custom"
    _SOURCE_NAME = "Livox CustomMsg"

    def __init__(self, config: "Ros2InputConfig"):
        self.config = config
        self._condition = Condition()
        self._pending: deque[_PendingLivoxFrame] = deque()
        self._imu_buffer: deque[ImuSample] = deque()
        self._next_frame_id = 0
        self._closed = False
        self._started = False
        self._error: RuntimeError | None = None
        self._latest_imu_timestamp_s: float | None = None
        self._received_frames = 0
        self._dropped_frames = 0
        self._received_imu_samples = 0
        self._rclpy = None
        self._node = None
        self._executor = None
        self._spin_thread: Thread | None = None
        self._owns_rclpy_context = False

        if config.queue_size < 1:
            raise ValueError("input.ros2.queue_size must be at least 1.")
        if config.timestamp_unit not in self._TIME_SCALES:
            raise ValueError(f"Unsupported ROS 2 timestamp unit: {config.timestamp_unit}")
        if config.point_time_unit not in self._TIME_SCALES:
            raise ValueError(f"Unsupported ROS 2 point time unit: {config.point_time_unit}")
        if config.point_message_type != self._MESSAGE_TYPE:
            raise ValueError(
                f"{self._SOURCE_NAME} input requires "
                f"input.ros2.point_message_type={self._MESSAGE_TYPE}."
            )
        if config.point_time_reference not in {"offset", "absolute"}:
            raise ValueError("input.ros2.point_time_reference must be 'offset' or 'absolute'.")
        if config.ros_domain_id is not None and config.ros_domain_id < 0:
            raise ValueError("input.ros2.ros_domain_id must be non-negative when configured.")

    def __iter__(self) -> Iterator[PointCloudFrame]:
        self.start()
        while True:
            pending, imu_samples, imu_covered = self._next_frame()
            if pending is None:
                return
            o3d = import_open3d()
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(pending.points)
            yield PointCloudFrame(
                frame_id=pending.frame_id,
                cloud=cloud,
                source_id=pending.source_id,
                timestamp_s=pending.timestamp_s,
                point_time_offsets_s=pending.point_time_offsets_s,
                imu_samples=imu_samples,
                imu_covered=imu_covered,
            )

    def start(self) -> None:
        if self._started:
            return
        try:
            import rclpy
            from livox_ros_driver2.msg import CustomMsg
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import Imu
        except ImportError as exc:
            raise RuntimeError(
                "Livox ROS 2 input requires rclpy, sensor_msgs, and livox_ros_driver2. "
                "Install/source the ROS 2 workspace on Jetson before using input.source=livox_ros2."
            ) from exc

        self._start_ros_input(
            rclpy,
            SingleThreadedExecutor,
            qos_profile_sensor_data,
            Imu,
            CustomMsg,
            self._on_lidar,
            "livox-ros2-input",
            "Livox CustomMsg",
        )

    def _start_ros_input(
        self,
        rclpy,
        executor_type,
        qos_profile,
        imu_type,
        point_message_type,
        point_callback,
        thread_name: str,
        source_label: str,
    ) -> None:
        self._rclpy = rclpy
        self._owns_rclpy_context = not rclpy.ok()
        if self._owns_rclpy_context:
            init_kwargs = {}
            if self.config.ros_domain_id is not None:
                init_kwargs["domain_id"] = self.config.ros_domain_id
            rclpy.init(**init_kwargs)
        self._node = rclpy.create_node(self.config.node_name)
        self._node.create_subscription(point_message_type, self.config.lidar_topic, point_callback, qos_profile)
        if self.config.use_imu and self.config.imu_topic:
            self._node.create_subscription(imu_type, self.config.imu_topic, self._on_imu, qos_profile)
        self._executor = executor_type()
        self._executor.add_node(self._node)
        self._spin_thread = Thread(target=self._spin, name=thread_name, daemon=True)
        self._spin_thread.start()
        self._started = True
        print(
            f"[ros2] {source_label} input started: "
            f"lidar={self.config.lidar_topic}, "
            f"imu={self.config.imu_topic if self.config.use_imu else 'disabled'}, "
            f"domain={self.config.ros_domain_id if self.config.ros_domain_id is not None else 'environment'}"
        )

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()
        if self._executor is not None:
            self._executor.shutdown(timeout_sec=1.0)
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=1.0)
        if self._node is not None:
            self._node.destroy_node()
        if self._rclpy is not None and self._owns_rclpy_context and self._rclpy.ok():
            self._rclpy.shutdown()

    @property
    def stats(self) -> dict[str, int | float | None]:
        with self._condition:
            return {
                "received_frames": self._received_frames,
                "dropped_frames": self._dropped_frames,
                "queued_frames": len(self._pending),
                "received_imu_samples": self._received_imu_samples,
                "latest_imu_timestamp_s": self._latest_imu_timestamp_s,
            }

    def _spin(self) -> None:
        try:
            assert self._executor is not None
            self._executor.spin()
        except Exception as exc:  # pragma: no cover - depends on a ROS runtime.
            with self._condition:
                self._error = RuntimeError(f"Livox ROS 2 executor stopped: {exc}")
                self._condition.notify_all()

    def _on_lidar(self, message) -> None:
        point_count = len(message.points)
        if point_count == 0:
            return
        points = np.empty((point_count, 3), dtype=np.float64)
        offsets = np.empty(point_count, dtype=np.float64)
        point_scale = self._TIME_SCALES[self.config.point_time_unit]
        for index, point in enumerate(message.points):
            points[index] = (point.x, point.y, point.z)
            offsets[index] = float(point.offset_time) * point_scale

        valid = np.isfinite(points).all(axis=1)
        if not np.any(valid):
            return
        points = points[valid]
        offsets = offsets[valid]
        timestamp_s = float(message.timebase) * self._TIME_SCALES[self.config.timestamp_unit]
        self._enqueue_frame(points, offsets, timestamp_s)

    def _enqueue_frame(self, points: np.ndarray, offsets: np.ndarray, timestamp_s: float) -> None:
        scan_end_s = timestamp_s + float(offsets.max(initial=0.0))
        with self._condition:
            frame_id = self._next_frame_id
            self._next_frame_id += 1
            if len(self._pending) >= self.config.queue_size:
                self._pending.popleft()
                self._dropped_frames += 1
            self._pending.append(
                _PendingLivoxFrame(
                    frame_id=frame_id,
                    timestamp_s=timestamp_s,
                    scan_end_s=scan_end_s,
                    source_id=f"ros2:{self.config.lidar_topic}:{frame_id}",
                    points=points,
                    point_time_offsets_s=offsets,
                )
            )
            self._received_frames += 1
            self._condition.notify_all()

    def _on_imu(self, message) -> None:
        timestamp_s = float(message.header.stamp.sec) + float(message.header.stamp.nanosec) * 1e-9
        sample = ImuSample(
            timestamp_s=timestamp_s,
            angular_velocity_rps=np.array(
                [message.angular_velocity.x, message.angular_velocity.y, message.angular_velocity.z],
                dtype=float,
            ),
            linear_acceleration_mps2=np.array(
                [message.linear_acceleration.x, message.linear_acceleration.y, message.linear_acceleration.z],
                dtype=float,
            ),
        )
        with self._condition:
            self._imu_buffer.append(sample)
            self._latest_imu_timestamp_s = timestamp_s
            cutoff = timestamp_s - self.config.imu_buffer_seconds
            while self._imu_buffer and self._imu_buffer[0].timestamp_s < cutoff:
                self._imu_buffer.popleft()
            self._received_imu_samples += 1
            self._condition.notify_all()

    def _next_frame(self) -> tuple[_PendingLivoxFrame | None, tuple[ImuSample, ...], bool]:
        with self._condition:
            while not self._pending and not self._closed and self._error is None:
                self._condition.wait(timeout=0.5)
            if self._error is not None:
                raise self._error
            if self._closed:
                return None, (), False
            frame = self._pending.popleft()
            if not self.config.use_imu:
                return frame, (), False
            buffered_samples = tuple(self._imu_buffer)
            samples = [
                sample
                for sample in buffered_samples
                if frame.timestamp_s <= sample.timestamp_s <= frame.scan_end_s
            ]
            previous_sample = next(
                (sample for sample in reversed(buffered_samples) if sample.timestamp_s < frame.timestamp_s),
                None,
            )
            following_sample = next(
                (sample for sample in buffered_samples if sample.timestamp_s > frame.scan_end_s),
                None,
            )
            if previous_sample is not None:
                samples.insert(0, previous_sample)
            if following_sample is not None:
                samples.append(following_sample)
            imu_covered = bool(
                samples
                and samples[0].timestamp_s <= frame.timestamp_s
                and samples[-1].timestamp_s >= frame.scan_end_s
            )
            return frame, tuple(samples), imu_covered


class PointCloud2Ros2ScanSource(LivoxRos2ScanSource):
    """Live standard ROS 2 PointCloud2 source retaining a per-point time field."""

    _MESSAGE_TYPE = "pointcloud2"
    _SOURCE_NAME = "ROS 2 PointCloud2"
    _POINT_FIELD_DTYPES = {
        1: "i1",  # INT8
        2: "u1",  # UINT8
        3: "i2",  # INT16
        4: "u2",  # UINT16
        5: "i4",  # INT32
        6: "u4",  # UINT32
        7: "f4",  # FLOAT32
        8: "f8",  # FLOAT64
    }

    def start(self) -> None:
        if self._started:
            return
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import Imu, PointCloud2
        except ImportError as exc:
            raise RuntimeError(
                "PointCloud2 ROS 2 input requires rclpy and sensor_msgs. "
                "Source /opt/ros/<distro>/setup.bash before using input.source=pointcloud2_ros2."
            ) from exc

        self._start_ros_input(
            rclpy,
            SingleThreadedExecutor,
            qos_profile_sensor_data,
            Imu,
            PointCloud2,
            self._on_lidar,
            "pointcloud2-ros2-input",
            "PointCloud2",
        )

    def _on_lidar(self, message) -> None:
        try:
            points, point_times_s = self._decode_points(message)
        except ValueError as exc:
            with self._condition:
                self._error = RuntimeError(f"Invalid PointCloud2 message on {self.config.lidar_topic}: {exc}")
                self._condition.notify_all()
            return

        valid = np.isfinite(points).all(axis=1) & np.isfinite(point_times_s)
        if not np.any(valid):
            return
        points = points[valid]
        point_times_s = point_times_s[valid]
        if self.config.point_time_reference == "absolute":
            timestamp_s = float(point_times_s.min())
            offsets = point_times_s - timestamp_s
        else:
            timestamp_s = float(message.header.stamp.sec) + float(message.header.stamp.nanosec) * 1e-9
            offsets = point_times_s
        self._enqueue_frame(points, offsets, timestamp_s)

    def _decode_points(self, message) -> tuple[np.ndarray, np.ndarray]:
        point_count = int(message.width) * int(message.height)
        if point_count < 1:
            raise ValueError("message has no points")
        if int(message.point_step) < 1:
            raise ValueError("message point_step must be positive")
        required = {"x", "y", "z", self.config.point_timestamp_field}
        fields = {field.name: field for field in message.fields}
        missing = sorted(required.difference(fields))
        if missing:
            raise ValueError(f"missing required fields: {', '.join(missing)}")

        byte_order = ">" if bool(message.is_bigendian) else "<"
        names = []
        formats = []
        offsets = []
        for name, field in fields.items():
            if field.datatype not in self._POINT_FIELD_DTYPES:
                continue
            names.append(name)
            formats.append(byte_order + self._POINT_FIELD_DTYPES[field.datatype])
            offsets.append(int(field.offset))
        if not names:
            raise ValueError("message contains no supported PointField datatypes")
        dtype = np.dtype(
            {"names": names, "formats": formats, "offsets": offsets, "itemsize": int(message.point_step)}
        )
        required_bytes = point_count * int(message.point_step)
        if len(message.data) < required_bytes:
            raise ValueError(f"data is {len(message.data)} bytes; expected at least {required_bytes}")
        cloud = np.frombuffer(message.data, dtype=dtype, count=point_count)
        points = np.column_stack((cloud["x"], cloud["y"], cloud["z"])).astype(np.float64, copy=False)
        # PointCloud2.data is an immutable ROS byte buffer, so retain a writable copy
        # before applying the configured time-unit conversion.
        point_times_s = np.asarray(cloud[self.config.point_timestamp_field], dtype=np.float64).copy()
        point_times_s *= self._TIME_SCALES[self.config.point_time_unit]
        return points, point_times_s


def create_scan_source(input_config: "InputConfig") -> ScanSource:
    source_name = input_config.source.strip().lower()
    if source_name == "file":
        return FileScanSource(input_config.scan_dir, input_config.scan_glob)
    if source_name == "livox_ros2":
        return LivoxRos2ScanSource(input_config.ros2)
    if source_name == "pointcloud2_ros2":
        return PointCloud2Ros2ScanSource(input_config.ros2)
    raise ValueError("input.source must be 'file', 'livox_ros2', or 'pointcloud2_ros2'.")


def close_scan_source(source: ScanSource) -> None:
    close = getattr(source, "close", None)
    if callable(close):
        close()


def scan_source_stats(source: ScanSource) -> dict[str, int | float | None]:
    stats = getattr(source, "stats", None)
    return dict(stats) if isinstance(stats, dict) else {}


def scan_source_total(source: ScanSource, max_frames: int | None) -> int | None:
    try:
        total = len(source)  # type: ignore[arg-type]
    except TypeError:
        total = None
    if total is None:
        return max_frames
    if max_frames is None:
        return total
    return min(total, max(0, max_frames))


def iter_scan_source(source: ScanSource, max_frames: int | None = None) -> Iterator[tuple[int, PointCloudFrame]]:
    for index, frame in enumerate(source):
        if max_frames is not None and index >= max(0, max_frames):
            break
        yield index, frame
