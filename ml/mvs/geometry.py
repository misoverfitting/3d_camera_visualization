"""Cameras, the table frame and scan loading, in the app's conventions (Geometry.swift):

- camera axes are ARKit's: +X right, +Y up, -Z forward;
- pixel centers sit at integer coordinates, +y down;
- worldFromCamera is stored column-major (16 numbers);
- LiDAR depth is along the viewing axis, not the ray.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    world_from_camera: np.ndarray  # 4x4

    @staticmethod
    def from_json(k: dict, matrix: list[float]) -> "Camera":
        return Camera(k["fx"], k["fy"], k["cx"], k["cy"], int(k["width"]), int(k["height"]),
                      np.asarray(matrix, np.float64).reshape(4, 4, order="F"))

    def scaled(self, width: int, height: int) -> "Camera":
        sx, sy = width / self.width, height / self.height
        return Camera(self.fx * sx, self.fy * sy, (self.cx + 0.5) * sx - 0.5, (self.cy + 0.5) * sy - 0.5,
                      width, height, self.world_from_camera)

    @property
    def center(self) -> np.ndarray:
        return self.world_from_camera[:3, 3]

    @property
    def rotation(self) -> np.ndarray:
        return self.world_from_camera[:3, :3]

    @property
    def forward(self) -> np.ndarray:
        return -self.rotation[:, 2]

    def rays(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """World directions (unnormalized, unit depth) through pixels; shape (..., 3)."""
        d = np.stack([(xs - self.cx) / self.fx, -(ys - self.cy) / self.fy, -np.ones_like(xs, dtype=np.float64)], -1)
        return d @ self.rotation.T

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (..., 3) to pixels (..., 2) and depth along the view axis."""
        c = (points - self.center) @ self.rotation
        depth = -c[..., 2]
        safe = np.where(depth > 1e-9, depth, np.nan)
        return np.stack([self.cx + self.fx * c[..., 0] / safe, self.cy - self.fy * c[..., 1] / safe], -1), depth


@dataclass
class Table:
    point: np.ndarray
    normal: np.ndarray

    def __post_init__(self):
        self.normal = self.normal / np.linalg.norm(self.normal)
        a = np.array([1.0, 0, 0]) if abs(self.normal[0]) < 0.9 else np.array([0, 0, 1.0])
        self.u = np.cross(self.normal, a); self.u /= np.linalg.norm(self.u)
        self.v = np.cross(self.normal, self.u)

    def height(self, points: np.ndarray) -> np.ndarray:
        return (points - self.point) @ self.normal

    def coords(self, points: np.ndarray) -> np.ndarray:
        d = points - self.point
        return np.stack([d @ self.u, d @ self.v], -1)

    def world(self, xy: np.ndarray, h: np.ndarray | float = 0.0) -> np.ndarray:
        return self.point + xy[..., :1] * self.u + xy[..., 1:2] * self.v + np.asarray(h)[..., None] * self.normal


@dataclass
class Frame:
    camera: Camera
    image: np.ndarray | None = None          # H x W x 3 uint8, sensor orientation
    depth: np.ndarray | None = None          # h x w float32 meters (LiDAR)
    confidence: np.ndarray | None = None     # h x w uint8 0..2
    depth_camera: Camera | None = None
    name: str = ""


@dataclass
class Scan:
    folder: Path
    table: Table
    rim_center: np.ndarray
    rim_radius: float
    surface_height: float
    photo: Frame | None
    orbit: list[Frame] = field(default_factory=list)
    lidar_rim: dict | None = None
    crop: dict | None = None
    grid: tuple[int, int] | None = None

    def item_masks(self) -> dict[int, np.ndarray]:
        """Region masks on the analysis grid over the photo crop (region-<i>-mask.png)."""
        out = {}
        for path in sorted(self.folder.glob("region-*-mask.png")):
            out[int(path.stem.split("-")[1])] = np.asarray(Image.open(path)) > 127
        return out

    def photo_pixels_to_grid(self, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sensor pixels of the photo to (column, row) on the analysis grid (ImageCrop.normalized)."""
        c, (gw, gh) = self.crop, self.grid
        ex, ey = xs + 0.5, ys + 0.5
        if c["rotatedClockwise"]:
            nx, ny = 1 - (ey - c["y0"]) / c["height"], (ex - c["x0"]) / c["width"]
        else:
            nx, ny = (ex - c["x0"]) / c["width"], (ey - c["y0"]) / c["height"]
        return np.floor(nx * gw).astype(int), np.floor(ny * gh).astype(int)


def _depth(folder: Path, spec: dict, conf_file: str | None, pose: list[float]):
    w, h = int(spec["width"]), int(spec["height"])
    depth = np.fromfile(folder / spec["file"], "<f4").reshape(h, w)
    conf = np.fromfile(folder / conf_file, np.uint8).reshape(h, w) if conf_file and (folder / conf_file).exists() else None
    return depth, conf, Camera.from_json(spec["intrinsics"], pose)


def load(folder: Path, images: bool = True) -> Scan:
    """A saved food scan with its orbit (FoodScanLog.saveGeometry / saveOrbit)."""
    folder = Path(folder)
    geo = json.loads((folder / "geometry.json").read_text())
    table = Table(np.asarray(geo["table"]["point"], float), np.asarray(geo["table"]["normal"], float))
    photo_cam = Camera.from_json(geo["photo"]["intrinsics"], geo["photo"]["worldFromCamera"])
    photo = Frame(photo_cam, name="photo")
    if images and (folder / "frame.jpg").exists():
        photo.image = np.asarray(Image.open(folder / "frame.jpg").convert("RGB"))
    if "depth" in geo and (folder / "depth.f32").exists():
        d = geo["depth"]
        photo.depth, photo.confidence, photo.depth_camera = _depth(
            folder, {"file": "depth.f32", **d}, "depth-confidence.u8", d["worldFromCamera"])
    scan = Scan(folder, table, np.asarray(geo["rim"]["center"], float), geo["rim"]["radiusM"], geo["surfaceHeightM"],
                photo, crop=geo.get("crop"), grid=(geo["grid"]["width"], geo["grid"]["height"]) if "grid" in geo else None)
    orbit_dir = folder / "orbit"
    if (orbit_dir / "orbit.json").exists():
        o = json.loads((orbit_dir / "orbit.json").read_text())
        scan.lidar_rim = o.get("lidarRim")
        for row in o["frames"]:
            f = Frame(Camera.from_json(row["intrinsics"], row["worldFromCamera"]), name=f"orbit-{row['index']}")
            if images and row.get("image"):
                f.image = np.asarray(Image.open(orbit_dir / row["image"]).convert("RGB"))
            if row.get("depth"):
                f.depth, f.confidence, f.depth_camera = _depth(orbit_dir, row["depth"], row.get("confidence"), row["worldFromCamera"])
            scan.orbit.append(f)
    return scan
