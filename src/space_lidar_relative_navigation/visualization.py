from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from space_lidar_relative_navigation.io.open3d_io import import_open3d


class LiveMappingVisualizer:
    def __init__(
        self,
        window_name: str = "LiDAR SLAM live mapping",
        auto_fit_camera: bool = False,
        max_map_points: int = 50000,
        map_voxel_size: float = 0.10,
    ):
        self.o3d = import_open3d()
        self.window_name = window_name
        self.auto_fit_camera = auto_fit_camera
        self.max_map_points = max_map_points
        self.map_voxel_size = map_voxel_size
        self.visualizer = self.o3d.visualization.VisualizerWithKeyCallback()
        self.is_running = False
        self.show_aligned_scan = True
        self._latest_aligned_scan_points = np.empty((0, 3))
        self.map_cloud = self.o3d.geometry.PointCloud()
        self.aligned_scan_cloud = self.o3d.geometry.PointCloud()
        self.lidar_scan_cloud = self.o3d.geometry.PointCloud()
        self.backend_status_cloud = self.o3d.geometry.PointCloud()
        self.frame = self.o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.8)
        self._camera_initialized = False
        self._last_scene_center = np.zeros(3, dtype=float)
        self._last_scene_extent = 1.0

    def start(self) -> None:
        if not self.visualizer.create_window(window_name=self.window_name, width=1280, height=760, visible=True):
            print("Open3D live visualization window could not be created; continuing without live view.")
            return
        render_option = self.visualizer.get_render_option()
        render_option.background_color = np.array([0.02, 0.025, 0.03])
        render_option.point_size = 2.0
        self._set_points(self.map_cloud, np.empty((0, 3)), [0.45, 0.48, 0.52])
        self._set_points(self.aligned_scan_cloud, np.empty((0, 3)), [1.0, 0.75, 0.20])
        self._set_points(self.lidar_scan_cloud, np.empty((0, 3)), [0.05, 0.72, 1.0])
        self._set_points(self.backend_status_cloud, np.empty((0, 3)), [0.8, 0.3, 1.0])
        self.visualizer.add_geometry(self.map_cloud)
        self.visualizer.add_geometry(self.aligned_scan_cloud)
        self.visualizer.add_geometry(self.lidar_scan_cloud)
        self.visualizer.add_geometry(self.backend_status_cloud)
        self.visualizer.add_geometry(self.frame)
        self.visualizer.register_key_callback(ord("Y"), self._toggle_aligned_scan)
        self.is_running = True
        print("[Open3D] Press Y to show/hide the yellow aligned scan points.")
        self._pump_events(30)

    def update(
        self,
        scan_lidar_points: np.ndarray,
        aligned_scan_points: np.ndarray,
        map_points: np.ndarray,
    ) -> None:
        if not self.is_running:
            return
        aligned_scan_points = np.asarray(aligned_scan_points, dtype=float).reshape(-1, 3)
        self._latest_aligned_scan_points = aligned_scan_points
        map_points = self._prepare_map_points(map_points)
        lidar_inset_points = self._make_lidar_inset(scan_lidar_points, aligned_scan_points, map_points)
        self._set_points(self.lidar_scan_cloud, lidar_inset_points, [0.05, 0.72, 1.0])
        self._set_points(
            self.aligned_scan_cloud,
            aligned_scan_points if self.show_aligned_scan else np.empty((0, 3)),
            [1.0, 0.75, 0.20],
        )
        self._set_points(self.map_cloud, map_points, [0.45, 0.48, 0.52])
        self.visualizer.update_geometry(self.lidar_scan_cloud)
        self.visualizer.update_geometry(self.aligned_scan_cloud)
        self.visualizer.update_geometry(self.map_cloud)
        if self.auto_fit_camera or not self._camera_initialized:
            self._fit_camera(aligned_scan_points, map_points, lidar_inset_points)
        self._pump_events(3)

    def _toggle_aligned_scan(self, visualizer) -> bool:
        self.show_aligned_scan = not self.show_aligned_scan
        points = self._latest_aligned_scan_points if self.show_aligned_scan else np.empty((0, 3))
        self._set_points(self.aligned_scan_cloud, points, [1.0, 0.75, 0.20])
        visualizer.update_geometry(self.aligned_scan_cloud)
        state = "shown" if self.show_aligned_scan else "hidden"
        print(f"[Open3D] Yellow aligned scan points {state}.")
        return False

    def show_backend_event(self, event: str, index: int = 0) -> None:
        if not self.is_running:
            return
        colors = {
            "loop_candidate": [1.0, 0.45, 0.05],
            "loop_accepted": [0.1, 0.95, 0.25],
            "registration_rejected": [1.0, 0.1, 0.1],
            "fusion_rejected": [1.0, 0.65, 0.0],
            "optimizing": [0.9, 0.2, 1.0],
            "optimized": [0.2, 0.55, 1.0],
            "no_loops": [0.8, 0.8, 0.8],
        }
        color = colors.get(event, [0.8, 0.3, 1.0])
        marker = self._last_scene_center + np.array(
            [
                -0.45 * self._last_scene_extent + 0.08 * self._last_scene_extent * (index % 8),
                0.52 * self._last_scene_extent,
                0.30 * self._last_scene_extent,
            ]
        )
        self._set_points(self.backend_status_cloud, np.asarray([marker]), color)
        self.visualizer.update_geometry(self.backend_status_cloud)
        self._pump_events(12)

    def refresh(self) -> None:
        if not self.is_running:
            return
        still_open = self.visualizer.poll_events()
        self.visualizer.update_renderer()
        if not still_open:
            self.is_running = False

    def wait_until_closed(self) -> None:
        while self.is_running:
            self.refresh()
            time.sleep(0.03)

    def close(self) -> None:
        if self.is_running:
            self.visualizer.destroy_window()
            self.is_running = False

    def _set_points(self, cloud, points: np.ndarray, color: list[float]) -> None:
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        cloud.points = self.o3d.utility.Vector3dVector(points)
        if len(points) > 0:
            cloud.paint_uniform_color(color)

    def _pump_events(self, count: int) -> None:
        for _ in range(count):
            self.refresh()
            time.sleep(0.01)

    def _make_lidar_inset(
        self,
        scan_lidar_points: np.ndarray,
        aligned_scan_points: np.ndarray,
        map_points: np.ndarray,
    ) -> np.ndarray:
        scan = np.asarray(scan_lidar_points, dtype=float).reshape(-1, 3)
        if len(scan) == 0:
            return scan

        map_like = np.vstack([points for points in [map_points, aligned_scan_points] if len(points) > 0])
        if len(map_like) == 0:
            return scan

        scan_center = scan.mean(axis=0)
        scan_extent = np.ptp(scan, axis=0).max()
        map_center = map_like.mean(axis=0)
        map_extent = np.ptp(map_like, axis=0).max()
        scale = 0.28 * max(map_extent, 1e-6) / max(scan_extent, 1e-6)
        inset_offset = np.array([-0.85 * max(map_extent, 1.0), 0.0, 0.0])
        return (scan - scan_center) * scale + map_center + inset_offset

    def _prepare_map_points(self, map_points: np.ndarray) -> np.ndarray:
        points = np.asarray(map_points, dtype=float).reshape(-1, 3)
        if len(points) == 0:
            return points
        if self.map_voxel_size > 0:
            cloud = self.o3d.geometry.PointCloud()
            cloud.points = self.o3d.utility.Vector3dVector(points)
            cloud = cloud.voxel_down_sample(self.map_voxel_size)
            points = np.asarray(cloud.points)
        if self.max_map_points > 0 and len(points) > self.max_map_points:
            indices = np.linspace(0, len(points) - 1, self.max_map_points, dtype=int)
            points = points[indices]
        return points

    def _fit_camera(
        self,
        aligned_scan_points: np.ndarray,
        map_points: np.ndarray,
        lidar_inset_points: np.ndarray,
    ) -> None:
        candidates = [candidate for candidate in [map_points, aligned_scan_points, lidar_inset_points] if len(candidate) > 0]
        if not candidates:
            return
        points = np.vstack(candidates)
        center = points.mean(axis=0)
        self._last_scene_center = center
        self._last_scene_extent = max(float(np.ptp(points, axis=0).max()), 1.0)
        view = self.visualizer.get_view_control()
        view.set_lookat(center.tolist())
        view.set_front([-0.7, -0.45, -0.55])
        view.set_up([0.0, 0.0, 1.0])
        view.set_zoom(0.62 if self._camera_initialized else 0.72)
        self._camera_initialized = True


def save_trajectory_plot(poses_csv: Path, output_png: Path) -> None:
    dataframe = pd.read_csv(poses_csv)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 6))
    plt.plot(dataframe["tx_m"], dataframe["ty_m"], marker="o", linewidth=1.5, markersize=3)
    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.xlabel("Target x in LiDAR frame / m")
    plt.ylabel("Target y in LiDAR frame / m")
    plt.title("Estimated T_L_T translation trajectory")
    plt.tight_layout()
    plt.savefig(output_png, dpi=160)
    plt.close()


def save_registration_quality_plot(process_csv: Path, output_png: Path) -> None:
    dataframe = pd.read_csv(process_csv)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(dataframe["frame_id"], dataframe["fitness"], marker="o", linewidth=1.5, markersize=3)
    axes[0].set_ylabel("Fitness")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(dataframe["frame_id"], dataframe["inlier_rmse"], marker="o", linewidth=1.5, markersize=3)
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("Inlier RMSE / m")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Registration quality by frame")
    fig.tight_layout()
    fig.savefig(output_png, dpi=160)
    plt.close(fig)


def _sample_points(points: np.ndarray, max_points: int) -> list[list[float]]:
    if len(points) == 0:
        return []
    if len(points) > max_points:
        indices = np.linspace(0, len(points) - 1, max_points, dtype=int)
        points = points[indices]
    rounded = np.round(np.asarray(points, dtype=float), 3)
    return rounded.tolist()


def save_mapping_process_html(
    output_html: Path,
    frames: list[dict[str, Any]],
    optimization_rows: list[dict[str, Any]],
    max_points_per_cloud: int = 700,
) -> None:
    output_html.parent.mkdir(parents=True, exist_ok=True)
    optimization_by_frame: dict[int, list[dict[str, Any]]] = {}
    for row in optimization_rows:
        optimization_by_frame.setdefault(int(row["frame_id"]), []).append(row)

    payload = []
    for frame in frames:
        frame_id = int(frame["frame_id"])
        payload.append(
            {
                "frame_id": frame_id,
                "accepted": bool(frame["accepted"]),
                "used_as_keyframe": bool(frame["used_as_keyframe"]),
                "fitness": float(frame["fitness"]),
                "inlier_rmse": float(frame["inlier_rmse"]),
                "raw_points": int(frame["raw_points"]),
                "processed_points": int(frame["processed_points"]),
                "map_points": int(frame["map_points"]),
                "scan_lidar": _sample_points(frame["scan_lidar"], max_points_per_cloud),
                "aligned_scan": _sample_points(frame["aligned_scan"], max_points_per_cloud),
                "map": _sample_points(frame["map"], max_points_per_cloud),
                "optimization": [
                    {
                        "iteration": int(row["iteration"]),
                        "fitness": float(row["fitness"]),
                        "inlier_rmse": float(row["inlier_rmse"]),
                    }
                    for row in optimization_by_frame.get(frame_id, [])
                ],
            }
        )

    json_payload = json.dumps(payload, separators=(",", ":"))
    output_html.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>LiDAR registration and mapping process</title>
  <style>
    :root {{
      color-scheme: light dark;
      --bg: #10131a;
      --panel: #171c25;
      --text: #e8eef7;
      --muted: #9aa7b8;
      --grid: #344050;
      --map: #687789;
      --scan: #57d6ff;
      --aligned: #ffd166;
      --good: #70e000;
      --bad: #ff5d73;
    }}
    body {{
      margin: 0;
      font-family: Segoe UI, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    main {{
      padding: 18px;
      max-width: 1180px;
      margin: 0 auto;
    }}
    h1 {{
      font-size: 22px;
      font-weight: 500;
      margin: 0 0 12px;
    }}
    .controls, .stats, .views, .charts {{
      display: grid;
      gap: 12px;
    }}
    .controls {{
      grid-template-columns: auto 1fr auto;
      align-items: center;
      margin-bottom: 12px;
    }}
    button {{
      border: 1px solid var(--grid);
      background: var(--panel);
      color: var(--text);
      padding: 8px 12px;
      border-radius: 6px;
      cursor: pointer;
    }}
    input[type="range"] {{
      width: 100%;
    }}
    .stats {{
      grid-template-columns: repeat(5, minmax(120px, 1fr));
      margin-bottom: 12px;
    }}
    .stat, .plot {{
      background: var(--panel);
      border: 1px solid var(--grid);
      border-radius: 8px;
      padding: 10px;
    }}
    .label {{
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 4px;
    }}
    .value {{
      font-size: 18px;
      font-variant-numeric: tabular-nums;
    }}
    .views {{
      grid-template-columns: 1fr 1fr;
    }}
    .view-title {{
      display: flex;
      justify-content: space-between;
      color: var(--muted);
      font-size: 13px;
      margin-bottom: 8px;
    }}
    canvas {{
      display: block;
      width: 100%;
      height: 360px;
      background: #0b0e14;
      border-radius: 6px;
    }}
    .charts {{
      grid-template-columns: 1fr 1fr;
      margin-top: 12px;
    }}
    @media (max-width: 820px) {{
      .controls, .views, .charts, .stats {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
<main>
  <h1>LiDAR scan registration, mapping, and ICP optimization</h1>
  <div class="controls">
    <button id="play">Play</button>
    <input id="frame" type="range" min="0" max="{max(len(payload) - 1, 0)}" value="0">
    <span id="frameLabel">Frame 0</span>
  </div>
  <section class="stats">
    <div class="stat"><div class="label">Accepted</div><div class="value" id="accepted">-</div></div>
    <div class="stat"><div class="label">Keyframe</div><div class="value" id="keyframe">-</div></div>
    <div class="stat"><div class="label">Fitness</div><div class="value" id="fitness">-</div></div>
    <div class="stat"><div class="label">RMSE</div><div class="value" id="rmse">-</div></div>
    <div class="stat"><div class="label">Map points</div><div class="value" id="mapPoints">-</div></div>
  </section>
  <section class="views">
    <div class="plot">
      <div class="view-title"><span>Current local scan in LiDAR frame</span><span id="scanCount"></span></div>
      <canvas id="scanCanvas"></canvas>
    </div>
    <div class="plot">
      <div class="view-title"><span>Aligned scan over accumulated target map</span><span id="mapCount"></span></div>
      <canvas id="mapCanvas"></canvas>
    </div>
  </section>
  <section class="charts">
    <div class="plot">
      <div class="view-title"><span>Frame registration quality</span><span>fitness / RMSE</span></div>
      <canvas id="qualityCanvas"></canvas>
    </div>
    <div class="plot">
      <div class="view-title"><span>Current frame ICP optimization</span><span>iteration trace</span></div>
      <canvas id="optCanvas"></canvas>
    </div>
  </section>
</main>
<script>
const frames = {json_payload};
const state = {{ index: 0, playing: false, timer: null }};
const byId = (id) => document.getElementById(id);
function resizeCanvas(canvas) {{
  const ratio = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.floor(rect.width * ratio));
  canvas.height = Math.max(1, Math.floor(rect.height * ratio));
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return {{ ctx, width: rect.width, height: rect.height }};
}}
function bounds(groups) {{
  const values = groups.flat().filter(Boolean);
  if (!values.length) return {{ cx: 0, cy: 0, cz: 0, scale: 1 }};
  let minX=Infinity,minY=Infinity,minZ=Infinity,maxX=-Infinity,maxY=-Infinity,maxZ=-Infinity;
  for (const p of values) {{
    minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]);
    minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]);
    minZ = Math.min(minZ, p[2]); maxZ = Math.max(maxZ, p[2]);
  }}
  return {{
    cx: (minX + maxX) / 2,
    cy: (minY + maxY) / 2,
    cz: (minZ + maxZ) / 2,
    scale: Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-6)
  }};
}}
function project(point, box, width, height) {{
  const x = point[0] - box.cx;
  const y = point[1] - box.cy;
  const z = point[2] - box.cz;
  const yaw = -0.72;
  const pitch = 0.48;
  const x1 = Math.cos(yaw) * x - Math.sin(yaw) * y;
  const y1 = Math.sin(yaw) * x + Math.cos(yaw) * y;
  const z1 = z;
  const y2 = Math.cos(pitch) * y1 - Math.sin(pitch) * z1;
  const s = Math.min(width, height) * 0.78 / box.scale;
  return [width / 2 + x1 * s, height / 2 - y2 * s];
}}
function drawPoints(canvas, groups) {{
  const {{ ctx, width, height }} = resizeCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "#344050";
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {{
    const x = (width * i) / 4;
    const y = (height * i) / 4;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, height); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(width, y); ctx.stroke();
  }}
  const box = bounds(groups.map((g) => g.points));
  for (const group of groups) {{
    ctx.fillStyle = group.color;
    ctx.globalAlpha = group.alpha;
    for (const point of group.points) {{
      const p = project(point, box, width, height);
      ctx.fillRect(p[0], p[1], group.size, group.size);
    }}
  }}
  ctx.globalAlpha = 1;
}}
function drawLineChart(canvas, series, activeIndex) {{
  const {{ ctx, width, height }} = resizeCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const pad = {{ l: 42, r: 16, t: 16, b: 30 }};
  ctx.strokeStyle = "#344050";
  ctx.lineWidth = 1;
  ctx.strokeRect(pad.l, pad.t, width - pad.l - pad.r, height - pad.t - pad.b);
  const allY = series.flatMap((s) => s.values.map((d) => d.y)).filter(Number.isFinite);
  const minY = Math.min(...allY, 0);
  const maxY = Math.max(...allY, 1);
  const xMax = Math.max(...series.flatMap((s) => s.values.map((d) => d.x)), 1);
  const sx = (x) => pad.l + (x / xMax) * (width - pad.l - pad.r);
  const sy = (y) => height - pad.b - ((y - minY) / Math.max(maxY - minY, 1e-9)) * (height - pad.t - pad.b);
  for (const s of series) {{
    if (!s.values.length) continue;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    s.values.forEach((d, i) => {{
      const x = sx(d.x), y = sy(d.y);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }});
    ctx.stroke();
  }}
  if (Number.isFinite(activeIndex)) {{
    ctx.strokeStyle = "#ffd166";
    const x = sx(activeIndex);
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, height - pad.b); ctx.stroke();
  }}
  ctx.fillStyle = "#9aa7b8";
  ctx.font = "12px Segoe UI, Arial";
  ctx.fillText("0", pad.l - 16, height - pad.b + 4);
  ctx.fillText(maxY.toFixed(2), 6, pad.t + 4);
}}
function render() {{
  if (!frames.length) return;
  const frame = frames[state.index];
  byId("frame").value = state.index;
  byId("frameLabel").textContent = `Frame ${{frame.frame_id}} / ${{frames[frames.length - 1].frame_id}}`;
  byId("accepted").textContent = frame.accepted ? "yes" : "no";
  byId("keyframe").textContent = frame.used_as_keyframe ? "yes" : "no";
  byId("fitness").textContent = frame.fitness.toFixed(3);
  byId("rmse").textContent = frame.inlier_rmse.toFixed(3);
  byId("mapPoints").textContent = frame.map_points.toLocaleString();
  byId("scanCount").textContent = `${{frame.processed_points.toLocaleString()}} pts`;
  byId("mapCount").textContent = `${{frame.map_points.toLocaleString()}} pts`;
  drawPoints(byId("scanCanvas"), [{{ points: frame.scan_lidar, color: "#57d6ff", alpha: 0.9, size: 2 }}]);
  drawPoints(byId("mapCanvas"), [
    {{ points: frame.map, color: "#687789", alpha: 0.42, size: 1.5 }},
    {{ points: frame.aligned_scan, color: "#ffd166", alpha: 0.9, size: 2 }}
  ]);
  drawLineChart(byId("qualityCanvas"), [
    {{ color: "#57d6ff", values: frames.map((f, i) => ({{ x: i, y: f.fitness }})) }},
    {{ color: "#ff5d73", values: frames.map((f, i) => ({{ x: i, y: f.inlier_rmse }})) }}
  ], state.index);
  drawLineChart(byId("optCanvas"), [
    {{ color: "#57d6ff", values: frame.optimization.map((d) => ({{ x: d.iteration, y: d.fitness }})) }},
    {{ color: "#ff5d73", values: frame.optimization.map((d) => ({{ x: d.iteration, y: d.inlier_rmse }})) }}
  ], undefined);
}}
function tick() {{
  state.index = (state.index + 1) % frames.length;
  render();
}}
byId("play").addEventListener("click", () => {{
  state.playing = !state.playing;
  byId("play").textContent = state.playing ? "Pause" : "Play";
  if (state.playing) state.timer = setInterval(tick, 750);
  else clearInterval(state.timer);
}});
byId("frame").addEventListener("input", (event) => {{
  state.index = Number(event.target.value);
  render();
}});
window.addEventListener("resize", render);
render();
</script>
</body>
</html>
""",
        encoding="utf-8",
    )
