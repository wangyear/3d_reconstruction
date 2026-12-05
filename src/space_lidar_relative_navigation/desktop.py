from __future__ import annotations

import argparse
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import tempfile
from threading import Thread
from typing import Any

import yaml


PACKAGE_MODULE = "space_lidar_relative_navigation.cli"


def build_cli_command(config_path: Path, mode: str, map_path: str = "") -> list[str]:
    command = [sys.executable, "-m", PACKAGE_MODULE, mode, "--config", str(config_path)]
    if mode == "localize":
        if not map_path.strip():
            raise ValueError("Localization requires a target map path.")
        command.extend(["--map", map_path.strip()])
    return command


def build_child_environment(base_environment: dict[str, str] | None = None) -> dict[str, str]:
    """Keep Conda runtime DLLs visible to a GUI-launched CLI child process."""
    environment = (base_environment or os.environ).copy()
    environment["PYTHONUNBUFFERED"] = "1"
    if os.name == "nt":
        prefix = Path(sys.executable).resolve().parent
        conda_paths = (prefix / "Library" / "bin", prefix / "Scripts", prefix)
        environment["PATH"] = os.pathsep.join(
            [str(path) for path in conda_paths] + [environment.get("PATH", "")]
        )
    return environment


class DesktopApp:
    def __init__(self, initial_config: str = "configs/default.yaml"):
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.root = tk.Tk()
        self.root.title("Space LiDAR Relative Navigation")
        self.root.geometry("1180x780")
        self.root.minsize(980, 650)
        self.process: subprocess.Popen[str] | None = None
        self._config_snapshot: Path | None = None
        self._logs: queue.Queue[str] = queue.Queue()
        self._raw_config: dict[str, Any] = {}

        self.config_path = tk.StringVar(value=initial_config)
        self.mode = tk.StringVar(value="map")
        self.source = tk.StringVar(value="file")
        self.scan_dir = tk.StringVar()
        self.map_path = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.lidar_topic = tk.StringVar(value="/livox/lidar")
        self.imu_topic = tk.StringVar(value="/livox/imu")
        self.ros_domain_id = tk.StringVar()
        self.max_frames = tk.StringVar()
        self.voxel_size = tk.StringVar(value="0.08")
        self.max_correspondence = tk.StringVar(value="0.35")
        self.max_iterations = tk.StringVar(value="60")
        self.min_fitness = tk.StringVar(value="0.18")
        self.max_rmse = tk.StringVar(value="0.45")
        self.map_voxel_size = tk.StringVar(value="0.05")
        self.keyframe_translation = tk.StringVar(value="0.15")
        self.keyframe_rotation = tk.StringVar(value="4.0")
        self.queue_size = tk.StringVar(value="2")
        self.use_imu = tk.BooleanVar(value=True)
        self.live_visualization = tk.BooleanVar(value=True)
        self.save_process_html = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Idle")

        self._build()
        self.load_config()
        self.root.after(100, self._drain_logs)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def run(self) -> None:
        self.root.mainloop()

    def _build(self) -> None:
        ttk = self.ttk
        root = self.root
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(root, padding=10)
        toolbar.grid(row=0, column=0, sticky="ew")
        toolbar.columnconfigure(1, weight=1)
        ttk.Label(toolbar, text="Config").grid(row=0, column=0, sticky="w")
        ttk.Entry(toolbar, textvariable=self.config_path).grid(row=0, column=1, sticky="ew", padx=(6, 4))
        ttk.Button(toolbar, text="Browse", command=self._browse_config).grid(row=0, column=2, padx=2)
        ttk.Button(toolbar, text="Load", command=self.load_config).grid(row=0, column=3, padx=2)
        ttk.Button(toolbar, text="Save", command=self.save_config).grid(row=0, column=4, padx=2)
        ttk.Label(toolbar, text="Mode").grid(row=0, column=5, padx=(18, 4))
        ttk.Combobox(toolbar, textvariable=self.mode, values=("map", "localize"), state="readonly", width=11).grid(
            row=0, column=6, padx=2
        )
        ttk.Label(toolbar, text="Input").grid(row=0, column=7, padx=(14, 4))
        ttk.Combobox(
            toolbar,
            textvariable=self.source,
            values=("file", "livox_ros2", "pointcloud2_ros2"),
            state="readonly",
            width=17,
        ).grid(
            row=0, column=8, padx=2
        )

        content = ttk.PanedWindow(root, orient="horizontal")
        content.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 8))
        left = ttk.Frame(content, padding=4)
        right = ttk.Frame(content, padding=4)
        content.add(left, weight=1)
        content.add(right, weight=2)

        self._build_input_panel(left)
        self._build_parameter_panel(right)

        footer = ttk.Frame(root, padding=(10, 0, 10, 10))
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(2, weight=1)
        self.start_button = ttk.Button(footer, text="Start", command=self.start)
        self.start_button.grid(row=0, column=0, padx=(0, 6))
        self.stop_button = ttk.Button(footer, text="Stop", command=self.stop, state="disabled")
        self.stop_button.grid(row=0, column=1)
        ttk.Label(footer, textvariable=self.status).grid(row=0, column=2, sticky="w", padx=12)
        ttk.Button(footer, text="Open Output", command=self._open_output).grid(row=0, column=3)

    def _build_input_panel(self, parent) -> None:
        ttk = self.ttk
        parent.columnconfigure(1, weight=1)
        row = 0
        ttk.Label(parent, text="Input and Runtime", font=("Segoe UI", 11, "bold")).grid(
            row=row, column=0, columnspan=3, sticky="w", pady=(0, 8)
        )
        row += 1
        row = self._path_row(parent, row, "Scan directory", self.scan_dir, directory=True)
        row = self._path_row(parent, row, "Target map", self.map_path)
        row = self._path_row(parent, row, "Output directory", self.output_dir, directory=True)
        row = self._entry_row(parent, row, "LiDAR topic", self.lidar_topic)
        row = self._entry_row(parent, row, "IMU topic", self.imu_topic)
        row = self._entry_row(parent, row, "ROS domain ID", self.ros_domain_id)
        row = self._entry_row(parent, row, "Max frames", self.max_frames)
        ttk.Checkbutton(parent, text="Use HAP IMU buffer", variable=self.use_imu).grid(
            row=row, column=0, columnspan=3, sticky="w", pady=(4, 2)
        )
        row += 1
        ttk.Checkbutton(parent, text="Open native Open3D viewer", variable=self.live_visualization).grid(
            row=row, column=0, columnspan=3, sticky="w", pady=2
        )
        row += 1
        ttk.Checkbutton(parent, text="Save mapping-process HTML", variable=self.save_process_html).grid(
            row=row, column=0, columnspan=3, sticky="w", pady=2
        )
        row += 1
        ttk.Separator(parent).grid(row=row, column=0, columnspan=3, sticky="ew", pady=10)
        row += 1
        ttk.Label(parent, text="Run log", font=("Segoe UI", 11, "bold")).grid(row=row, column=0, columnspan=3, sticky="w")
        row += 1
        self.log_text = self.tk.Text(parent, height=19, wrap="word", state="disabled", background="#171a1f", foreground="#d7dde8")
        self.log_text.grid(row=row, column=0, columnspan=3, sticky="nsew", pady=(5, 0))
        parent.rowconfigure(row, weight=1)

    def _build_parameter_panel(self, parent) -> None:
        ttk = self.ttk
        parent.columnconfigure(0, weight=1)
        notebook = ttk.Notebook(parent)
        notebook.grid(row=0, column=0, sticky="nsew")
        parent.rowconfigure(0, weight=1)
        registration = ttk.Frame(notebook, padding=12)
        mapping = ttk.Frame(notebook, padding=12)
        notebook.add(registration, text="Registration")
        notebook.add(mapping, text="Mapping")
        for panel in (registration, mapping):
            panel.columnconfigure(1, weight=1)

        row = 0
        row = self._entry_row(registration, row, "Voxel size / m", self.voxel_size)
        row = self._entry_row(registration, row, "ICP correspondence / m", self.max_correspondence)
        row = self._entry_row(registration, row, "ICP max iterations", self.max_iterations)
        row = self._entry_row(registration, row, "Minimum fitness", self.min_fitness)
        self._entry_row(registration, row, "Maximum RMSE / m", self.max_rmse)

        row = 0
        row = self._entry_row(mapping, row, "Map voxel size / m", self.map_voxel_size)
        row = self._entry_row(mapping, row, "Keyframe translation / m", self.keyframe_translation)
        row = self._entry_row(mapping, row, "Keyframe rotation / deg", self.keyframe_rotation)
        self._entry_row(mapping, row, "Live queue size", self.queue_size)

    def _entry_row(self, parent, row: int, label: str, variable) -> int:
        self.ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)
        self.ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=(10, 0), pady=4)
        return row + 1

    def _path_row(self, parent, row: int, label: str, variable, directory: bool = False) -> int:
        self.ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)
        self.ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=(10, 4), pady=4)
        self.ttk.Button(parent, text="...", width=3, command=lambda: self._browse_path(variable, directory)).grid(
            row=row, column=2, pady=4
        )
        return row + 1

    def load_config(self) -> None:
        path = Path(self.config_path.get())
        try:
            with path.open("r", encoding="utf-8") as handle:
                self._raw_config = yaml.safe_load(handle) or {}
            self._populate_from_config(self._raw_config)
            self.status.set(f"Loaded {path}")
        except Exception as exc:
            self._append_log(f"[ui] Could not load config: {exc}")
            self.status.set("Config load failed")

    def save_config(self) -> None:
        from tkinter import filedialog

        current = self.config_path.get().strip() or "configs/desktop_session.yaml"
        path = filedialog.asksaveasfilename(initialfile=Path(current).name, defaultextension=".yaml", filetypes=[("YAML", "*.yaml")])
        if not path:
            return
        self.config_path.set(path)
        self._write_config(Path(path))
        self.status.set(f"Saved {path}")

    def start(self) -> None:
        if self.process is not None:
            return
        try:
            snapshot = self._create_snapshot()
            command = build_cli_command(snapshot, self.mode.get(), self.map_path.get())
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
            environment = build_child_environment()
            self.process = subprocess.Popen(
                command,
                cwd=Path.cwd(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                creationflags=creationflags,
                env=environment,
            )
            self._config_snapshot = snapshot
            Thread(target=self._read_process_output, daemon=True).start()
            self.start_button.configure(state="disabled")
            self.stop_button.configure(state="normal")
            self.status.set(f"Running {self.mode.get()}...")
            self._append_log("[ui] " + " ".join(command))
        except Exception as exc:
            self._append_log(f"[ui] Could not start task: {exc}")
            self.status.set("Start failed")

    def stop(self) -> None:
        if self.process is None:
            return
        self._append_log("[ui] Stop requested. Saving completed frames...")
        if os.name == "nt":
            self.process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            self.process.send_signal(signal.SIGINT)
        self.status.set("Stopping...")

    def _create_snapshot(self) -> Path:
        temporary = tempfile.NamedTemporaryFile(prefix="space_lidar_ui_", suffix=".yaml", delete=False, mode="w", encoding="utf-8")
        temporary.close()
        path = Path(temporary.name)
        self._write_config(path)
        return path

    def _write_config(self, path: Path) -> None:
        data = dict(self._raw_config)
        input_data = dict(data.get("input") or {})
        input_data.update(
            {
                "source": self.source.get(),
                "scan_dir": self.scan_dir.get(),
                "ground_truth_csv": input_data.get("ground_truth_csv") if self.source.get() == "file" else None,
            }
        )
        ros2_data = dict(input_data.get("ros2") or {})
        is_pointcloud2 = self.source.get() == "pointcloud2_ros2"
        ros2_data.update(
            {
                "lidar_topic": self.lidar_topic.get(),
                "imu_topic": self.imu_topic.get(),
                "point_message_type": "pointcloud2" if is_pointcloud2 else "livox_custom",
                "point_timestamp_field": "timestamp" if is_pointcloud2 else ros2_data.get("point_timestamp_field", "timestamp"),
                "point_time_reference": "absolute" if is_pointcloud2 else "offset",
                "point_time_unit": "s" if is_pointcloud2 else ros2_data.get("point_time_unit", "ns"),
                "ros_domain_id": self._optional_int(self.ros_domain_id.get(), "ROS domain ID"),
                "queue_size": self._as_int(self.queue_size.get(), "Live queue size"),
                "use_imu": bool(self.use_imu.get()),
            }
        )
        input_data["ros2"] = ros2_data
        data["input"] = input_data

        output = dict(data.get("output") or {})
        output["directory"] = self.output_dir.get()
        data["output"] = output
        preprocess = dict(data.get("preprocess") or {})
        preprocess["voxel_size"] = self._as_float(self.voxel_size.get(), "Voxel size")
        data["preprocess"] = preprocess
        registration = dict(data.get("registration") or {})
        registration.update(
            {
                "max_correspondence_distance": self._as_float(self.max_correspondence.get(), "ICP correspondence"),
                "max_iteration": self._as_int(self.max_iterations.get(), "ICP max iterations"),
                "min_fitness": self._as_float(self.min_fitness.get(), "Minimum fitness"),
                "max_rmse": self._as_float(self.max_rmse.get(), "Maximum RMSE"),
            }
        )
        data["registration"] = registration
        mapping = dict(data.get("mapping") or {})
        mapping.update(
            {
                "map_voxel_size": self._as_float(self.map_voxel_size.get(), "Map voxel size"),
                "keyframe_translation_m": self._as_float(self.keyframe_translation.get(), "Keyframe translation"),
                "keyframe_rotation_deg": self._as_float(self.keyframe_rotation.get(), "Keyframe rotation"),
            }
        )
        data["mapping"] = mapping
        runtime = dict(data.get("runtime") or {})
        runtime.update(
            {
                "max_frames": self._optional_int(self.max_frames.get(), "Max frames"),
                "live_visualization": bool(self.live_visualization.get()),
                "hold_live_visualization": False,
                "save_process_html": bool(self.save_process_html.get()),
                "open_process_html": False,
            }
        )
        data["runtime"] = runtime
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    def _populate_from_config(self, data: dict[str, Any]) -> None:
        input_data = data.get("input") or {}
        ros2_data = input_data.get("ros2") or {}
        output = data.get("output") or {}
        preprocess = data.get("preprocess") or {}
        registration = data.get("registration") or {}
        mapping = data.get("mapping") or {}
        runtime = data.get("runtime") or {}
        self.source.set(str(input_data.get("source", "file")))
        self.scan_dir.set(str(input_data.get("scan_dir", "")))
        self.output_dir.set(str(output.get("directory", "outputs/demo")))
        self.lidar_topic.set(str(ros2_data.get("lidar_topic", "/livox/lidar")))
        self.imu_topic.set(str(ros2_data.get("imu_topic", "/livox/imu")))
        self.ros_domain_id.set("" if ros2_data.get("ros_domain_id") is None else str(ros2_data["ros_domain_id"]))
        self.queue_size.set(str(ros2_data.get("queue_size", 2)))
        self.use_imu.set(bool(ros2_data.get("use_imu", True)))
        self.max_frames.set("" if runtime.get("max_frames") is None else str(runtime.get("max_frames")))
        self.live_visualization.set(bool(runtime.get("live_visualization", True)))
        self.save_process_html.set(bool(runtime.get("save_process_html", False)))
        self.voxel_size.set(str(preprocess.get("voxel_size", 0.08)))
        self.max_correspondence.set(str(registration.get("max_correspondence_distance", 0.35)))
        self.max_iterations.set(str(registration.get("max_iteration", 60)))
        self.min_fitness.set(str(registration.get("min_fitness", 0.18)))
        self.max_rmse.set(str(registration.get("max_rmse", 0.45)))
        self.map_voxel_size.set(str(mapping.get("map_voxel_size", 0.05)))
        self.keyframe_translation.set(str(mapping.get("keyframe_translation_m", 0.15)))
        self.keyframe_rotation.set(str(mapping.get("keyframe_rotation_deg", 4.0)))

    def _browse_config(self) -> None:
        from tkinter import filedialog

        path = filedialog.askopenfilename(filetypes=[("YAML", "*.yaml *.yml")])
        if path:
            self.config_path.set(path)

    def _browse_path(self, variable, directory: bool) -> None:
        from tkinter import filedialog

        path = filedialog.askdirectory() if directory else filedialog.askopenfilename()
        if path:
            variable.set(path)

    def _open_output(self) -> None:
        path = Path(self.output_dir.get())
        path.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])

    def _read_process_output(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        for line in self.process.stdout:
            self._logs.put(line.rstrip())

    def _drain_logs(self) -> None:
        while not self._logs.empty():
            self._append_log(self._logs.get())
        if self.process is not None and self.process.poll() is not None:
            return_code = self.process.returncode
            self._append_log(f"[ui] Process finished with exit code {return_code}.")
            self.process = None
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")
            self.status.set("Finished" if return_code == 0 else f"Stopped with code {return_code}")
            if self._config_snapshot is not None:
                self._config_snapshot.unlink(missing_ok=True)
                self._config_snapshot = None
        self.root.after(100, self._drain_logs)

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _on_close(self) -> None:
        if self.process is not None:
            self.stop()
        self.root.destroy()

    @staticmethod
    def _as_float(value: str, label: str) -> float:
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(f"{label} must be a number.") from exc

    @staticmethod
    def _as_int(value: str, label: str) -> int:
        try:
            return int(value)
        except ValueError as exc:
            raise ValueError(f"{label} must be an integer.") from exc

    def _optional_int(self, value: str, label: str) -> int | None:
        return None if not value.strip() else self._as_int(value, label)


def main(initial_config: str = "configs/default.yaml") -> None:
    DesktopApp(initial_config).run()


def cli_main(args: argparse.Namespace) -> None:
    main(args.config)
