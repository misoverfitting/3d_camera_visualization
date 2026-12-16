"""Camera-only depth against LiDAR on the same capture, or against the truth of a rendered plate.

    python -m mvs.evaluate data/field-scans/morgan/FoodScans/<scan> [...]   # needs orbit/ (app build of 2026-12-14+)
    python -m mvs.evaluate --synthetic [--pose-noise-mm 1 --pose-noise-deg 0.2]

Both depth sources become height maps on the table (2 mm cells, median per cell):
- LiDAR: every high-confidence depth pixel of the photo and all orbit frames;
- camera-only: plane-sweep stereo from the food photo against up to 12 orbit frames.

Reported, inside the rim and per food item:
- height error per cell (median, 90th percentile, bias), camera-only minus reference;
- coverage: the share of reference cells camera-only measured;
- item volume above the plate surface, with gaps filled from the nearest measured cell.
LiDAR is the reference on real scans, but it is not the truth: it blurs edges over a few
millimeters and has millimeter noise, so small differences are not all camera-only error.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from . import heightmap, sweep, synth
from .geometry import Scan, load

CELL = 0.002


def fill(height: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Nearest measured cell for every unmeasured cell of `region`."""
    known = np.isfinite(height)
    if not known.any():
        return height
    _, (ri, ci) = ndimage.distance_transform_edt(~known, return_indices=True)
    out = height.copy()
    out[region & ~known] = height[ri, ci][region & ~known]
    return out


def volume_cm3(height: np.ndarray, cells: np.ndarray, surface: float | np.ndarray) -> float:
    base = surface[cells] if isinstance(surface, np.ndarray) else surface
    return float(np.clip(height[cells] - base, 0, None).sum() * CELL * CELL * 1e6)


def local_surface(height: np.ndarray, cells: np.ndarray, allowed: np.ndarray,
                  inner: int = 2, outer: int = 6) -> np.ndarray | None:
    """The plate surface under an item, measured from the same height map around it.

    Fits a plane to the measured cells in a ring `inner`..`outer` cells outside the item
    (inside `allowed`: the plate interior minus every item), dropping outliers twice.
    Any height bias or tilt the camera-only map has, from tracking error, is shared by the
    item and its ring, so it cancels out of the volume. None when the ring is too sparse.
    """
    ring = ndimage.binary_dilation(cells, iterations=outer) & ~ndimage.binary_dilation(cells, iterations=inner)
    ring &= allowed & np.isfinite(height)
    if ring.sum() < 30:
        return None
    rows, cols = np.nonzero(ring)
    a = np.stack([np.ones(len(rows)), cols, rows], 1).astype(float)
    z = height[ring]
    keep = np.ones(len(z), bool)
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(a[keep], z[keep], rcond=None)
        res = z - a @ coef
        mad = np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-4
        keep = np.abs(res) < 3 * 1.4826 * mad
        if keep.sum() < 20:
            return None
    r, c = np.mgrid[0:height.shape[0], 0:height.shape[1]]
    return coef[0] + coef[1] * c + coef[2] * r


def stats(est: np.ndarray, ref: np.ndarray, region: np.ndarray) -> dict:
    both = region & np.isfinite(est) & np.isfinite(ref)
    measured_ref = region & np.isfinite(ref)
    if not both.any():
        return {"cells": 0, "coverage": 0.0}
    e = est[both] - ref[both]
    return {"cells": int(both.sum()), "coverage": round(float(both.sum() / max(1, measured_ref.sum())), 3),
            "medianAbsMm": round(1000 * float(np.median(np.abs(e))), 2),
            "p90AbsMm": round(1000 * float(np.percentile(np.abs(e), 90)), 2),
            "biasMm": round(1000 * float(np.median(e)), 2)}


def camera_heights(scan: Scan, config: sweep.SweepConfig, device: str = "cpu", refine: int = 2) -> tuple[heightmap.HeightMap, sweep.SweepResult]:
    ref = scan.photo
    sources = sweep.pick_sources(ref, scan.orbit, scan.rim_center, config)
    result = sweep.sweep(ref, sources, scan.table, config, device=device)
    for _ in range(refine):
        sources = sweep.refine_sources(ref, sources, scan.table, result, config)
        result = sweep.sweep(ref, sources, scan.table, config, device=device)
    pts, _ = sweep.points(result, scan.table)
    origin, n = heightmap.grid_for(scan.table, scan.rim_center, scan.rim_radius * 1.5, CELL)
    return heightmap.bin_points(pts, scan.table, origin, n, CELL), result


def picture(path: Path, ref: np.ndarray, est: np.ndarray, region: np.ndarray) -> None:
    """Reference | camera-only | difference (+-5 mm), heights 0-60 mm as gray."""
    def gray(h):
        g = np.clip(np.nan_to_num(h, nan=-1) / 0.06, 0, 1)
        rgb = np.stack([g * 255] * 3, -1)
        rgb[~np.isfinite(h)] = (60, 0, 60)
        return rgb
    d = est - ref
    diff = np.zeros(d.shape + (3,))
    diff[..., 0] = np.clip(d / 0.005, 0, 1) * 255
    diff[..., 2] = np.clip(-d / 0.005, 0, 1) * 255
    diff[~np.isfinite(d)] = (60, 0, 60)
    for img in (gray(ref), gray(est), diff):
        img[~region] *= 0.4
    Image.fromarray(np.concatenate([gray(ref), gray(est), diff], 1).astype(np.uint8)[::-1]).resize(
        (3 * ref.shape[1] * 2, ref.shape[0] * 2), Image.Resampling.NEAREST).save(path)


def evaluate_real(folder: Path, config: sweep.SweepConfig, device: str) -> dict:
    scan = load(folder)
    if not scan.orbit:
        return {"scan": str(folder), "skipped": "no orbit recording (scanned before the 2026-12-14 build)"}
    t = time.time()
    cam, result = camera_heights(scan, config, device)
    seconds = time.time() - t
    lidar_pts = heightmap.lidar_points([scan.photo] + scan.orbit)
    lidar = heightmap.bin_points(lidar_pts, scan.table, cam.origin, cam.height.shape[0], CELL, min_count=3)
    centers = scan.table.world(cam.centers())
    rim_xy = scan.table.coords(scan.rim_center[None])[0]
    r = np.linalg.norm(cam.centers() - rim_xy, axis=-1)
    plate = r <= scan.rim_radius
    out = {"scan": str(folder), "sources": result.sources, "seconds": round(seconds, 1),
           "inside rim": stats(cam.height, lidar.height, plate), "items": {}}
    if scan.lidar_rim:
        out["rimCameraMinusLidar"] = {k: round(scan.lidar_rim[k], 1) for k in ("diameterErrorMm", "heightErrorMm")}
    masks = scan.item_masks()
    if masks and scan.grid:
        # A cell belongs to an item when its top (LiDAR height, else the plate surface) projects into the item's mask.
        h = np.where(np.isfinite(lidar.height), lidar.height, scan.surface_height)
        pts = scan.table.world(cam.centers(), h)
        px, depth = scan.photo.camera.project(pts.reshape(-1, 3))
        col, row = scan.photo_pixels_to_grid(np.nan_to_num(px[:, 0], nan=-1e6), np.nan_to_num(px[:, 1], nan=-1e6))
        gw, gh = scan.grid
        ok = (col >= 0) & (row >= 0) & (col < gw) & (row < gh) & (depth > 0)
        item_cells = {}
        for i, mask in masks.items():
            cells = np.zeros(len(col), bool)
            cells[ok] = mask[row[ok], col[ok]]
            cells = cells.reshape(cam.height.shape)
            if cells.sum() >= 10:
                item_cells[i] = cells
        any_item = np.zeros_like(plate)
        for cells in item_cells.values():
            any_item |= cells
        # The plate well, not the sloped rim: the inner 80% of the rim radius.
        allowed = (r <= 0.8 * scan.rim_radius) & ~ndimage.binary_dilation(any_item, iterations=2)
        for i, cells in item_cells.items():
            ref_v = volume_cm3(fill(lidar.height, cells), cells, scan.surface_height)
            est_v = volume_cm3(fill(cam.height, cells), cells, scan.surface_height)
            local = local_surface(cam.height, cells, allowed)
            est_local = volume_cm3(fill(cam.height, cells), cells, local) if local is not None else None
            out["items"][i] = stats(cam.height, lidar.height, cells) | {
                "volumeLidarCm3": round(ref_v, 1), "volumeCameraCm3": round(est_v, 1),
                "volumeErrorPct": round(100 * (est_v - ref_v) / ref_v, 1) if ref_v > 1 else None,
                "volumeCameraLocalCm3": round(est_local, 1) if est_local is not None else None,
                "volumeLocalErrorPct": round(100 * (est_local - ref_v) / ref_v, 1) if ref_v > 1 and est_local is not None else None}
    picture(folder / "mvs-heights.png", lidar.height, cam.height, plate)
    return out


def evaluate_synthetic(config: sweep.SweepConfig, device: str, pose_noise_mm: float, pose_noise_deg: float,
                       cache: Path | None = None) -> dict:
    scan, truth_fn = synth.scene(pose_noise_m=pose_noise_mm / 1000, pose_noise_deg=pose_noise_deg)
    t = time.time()
    cam, _ = camera_heights(scan, config, device)
    seconds = time.time() - t
    world = scan.table.world(cam.centers())
    truth = truth_fn(world[..., 0], -world[..., 2])
    r = np.hypot(world[..., 0], world[..., 2])
    plate, food = r <= 0.12, (r < 0.09) & (truth > 0.006)
    block = food & (np.hypot((world[..., 0] + 0.03) / 0.04, (-world[..., 2] - 0.02) / 0.03) < 1.5) & ~(
        np.hypot(world[..., 0] - 0.045, -world[..., 2] + 0.025) < 0.035)
    mound = food & ~block
    out = {"poseNoise": {"mm": pose_noise_mm, "deg": pose_noise_deg}, "seconds": round(seconds, 1),
           "inside rim": stats(cam.height, truth, plate), "food": stats(cam.height, truth, food), "items": {}}
    allowed = (r < 0.09) & ~ndimage.binary_dilation(food, iterations=2)
    for name, cells in (("block", block), ("mound", mound)):
        ref_v = volume_cm3(truth, cells, 0.004)
        est_v = volume_cm3(fill(cam.height, cells), cells, 0.004)
        local = local_surface(cam.height, cells, allowed)
        est_local = volume_cm3(fill(cam.height, cells), cells, local) if local is not None else float("nan")
        out["items"][name] = {"volumeTrueCm3": round(ref_v, 1), "volumeCameraCm3": round(est_v, 1),
                              "volumeErrorPct": round(100 * (est_v - ref_v) / ref_v, 1),
                              "volumeCameraLocalCm3": round(est_local, 1),
                              "volumeLocalErrorPct": round(100 * (est_local - ref_v) / ref_v, 1),
                              "surfaceUnderItemMm": round(1000 * float(np.median(local[cells])), 2) if local is not None else None}
    if cache:
        picture(cache, truth, cam.height, plate)
    return out


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m mvs.evaluate")
    p.add_argument("scans", nargs="*", type=Path)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--pose-noise-mm", type=float, default=0.0)
    p.add_argument("--pose-noise-deg", type=float, default=0.0)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--device", default="cpu")
    p.add_argument("--picture", type=Path)
    args = p.parse_args()
    config = sweep.SweepConfig(width=args.width)
    if args.synthetic:
        print(json.dumps(evaluate_synthetic(config, args.device, args.pose_noise_mm, args.pose_noise_deg, args.picture), indent=1))
    for folder in args.scans:
        print(json.dumps(evaluate_real(folder, config, args.device), indent=1))


if __name__ == "__main__":
    main()
