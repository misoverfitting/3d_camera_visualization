"""Height maps on the table: world points binned into square cells, median height per cell.

Both depth sources end up here so they can be compared cell by cell:
- LiDAR: every high-confidence depth pixel of every frame (the photo and the orbit);
- camera-only: the plane-sweep points (sweep.points).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Frame, Table


@dataclass
class HeightMap:
    origin: np.ndarray       # table (u, v) of cell (0, 0)'s corner
    cell: float
    height: np.ndarray       # rows (v) x cols (u), meters; nan = no data
    count: np.ndarray

    def centers(self) -> np.ndarray:
        rows, cols = self.height.shape
        v, u = np.mgrid[0:rows, 0:cols]
        return self.origin + (np.stack([u, v], -1) + 0.5) * self.cell


def grid_for(table: Table, center_world: np.ndarray, radius: float, cell: float) -> tuple[np.ndarray, int]:
    c = table.coords(center_world[None])[0]
    n = int(np.ceil(2 * radius / cell))
    return c - radius, n


def bin_points(points: np.ndarray, table: Table, origin: np.ndarray, n: int, cell: float, min_count: int = 1) -> HeightMap:
    xy = table.coords(points)
    h = table.height(points)
    ij = np.floor((xy - origin) / cell).astype(int)
    ok = (ij >= 0).all(1) & (ij < n).all(1) & np.isfinite(h)
    ij, h = ij[ok], h[ok]
    key = ij[:, 1] * n + ij[:, 0]
    order = np.argsort(key, kind="stable")
    key, h = key[order], h[order]
    height = np.full(n * n, np.nan); count = np.zeros(n * n, int)
    if len(key):
        starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        ends = np.r_[starts[1:], len(key)]
        for s, e in zip(starts, ends):
            count[key[s]] = e - s
            if e - s >= min_count:
                height[key[s]] = np.median(h[s:e])
    return HeightMap(origin, cell, height.reshape(n, n), count.reshape(n, n))


def lidar_points(frames: list[Frame], min_confidence: int = 2, max_depth: float = 1.5) -> np.ndarray:
    out = []
    for f in frames:
        if f.depth is None:
            continue
        cam = f.depth_camera
        ys, xs = np.mgrid[0:f.depth.shape[0], 0:f.depth.shape[1]]
        d = f.depth
        ok = (d > 0.05) & (d < max_depth) & np.isfinite(d)
        if f.confidence is not None:
            ok &= f.confidence >= min_confidence
        rays = cam.rays(xs[ok].astype(float), ys[ok].astype(float))
        out.append(cam.center + rays * d[ok][:, None])
    return np.concatenate(out) if out else np.zeros((0, 3))
