"""Camera-only depth: plane-sweep stereo over planes parallel to the table.

The phone's motion tracking gives every orbit frame's pose in meters, so depth needs no
learned scale. For each candidate height h above the table, every reference pixel's ray is
cut by the plane at h, the hit point is projected into each source frame and sampled, and
the patch around it is compared with the reference patch (zero-mean normalized
cross-correlation, ZNCC). Sweeping planes parallel to the table, not to the camera, makes
the warp right for food and plate surfaces, which mostly face up, even from oblique views.

Per pixel, the height whose sources agree best wins (mean of the best half of the sources,
so a source that can't see the spot doesn't veto it), refined to sub-step by a parabola.
Pixels without texture or without a clear peak are left empty rather than guessed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .geometry import Camera, Frame, Table


@dataclass
class SweepConfig:
    width: int = 640                 # reference working width (px); sources are scaled alike
    h_min: float = -0.01             # heights above the table to try (m)
    h_max: float = 0.10
    h_step: float = 0.0005
    window: int = 7                  # ZNCC window (px, odd)
    max_sources: int = 12
    min_angle_deg: float = 3.0       # source vs reference view direction, seen from the target
    max_angle_deg: float = 60.0
    min_score: float = 0.5           # keep pixels whose best aggregated ZNCC reaches this
    min_texture: float = 0.012       # min std of the reference patch (luma 0..1)
    min_valid_sources: int = 2


@dataclass
class SweepResult:
    height: np.ndarray       # H x W, meters above the table; nan where rejected
    score: np.ndarray        # H x W best aggregated ZNCC
    camera: Camera           # reference camera at working resolution
    sources: list[str]


def gray(image: np.ndarray, width: int) -> tuple[torch.Tensor, float]:
    """uint8 RGB -> 1x1xHxW float luma at `width`, and the scale applied."""
    t = torch.from_numpy(image).float().permute(2, 0, 1)[None] / 255
    luma = (0.299 * t[:, :1] + 0.587 * t[:, 1:2] + 0.114 * t[:, 2:3])
    scale = width / image.shape[1]
    h = round(image.shape[0] * scale)
    return F.interpolate(luma, size=(h, width), mode="area"), scale


def pick_sources(ref: Frame, frames: list[Frame], target: np.ndarray, config: SweepConfig) -> list[Frame]:
    """Sources seen at a useful angle from the target, spread out, at most `max_sources`."""
    to_ref = ref.camera.center - target; to_ref /= np.linalg.norm(to_ref)
    scored = []
    for f in frames:
        if f.image is None or f is ref:
            continue
        d = f.camera.center - target; d /= np.linalg.norm(d)
        angle = np.degrees(np.arccos(np.clip(d @ to_ref, -1, 1)))
        if config.min_angle_deg <= angle <= config.max_angle_deg:
            scored.append((angle, d, f))
    # Greedy spread: repeatedly take the frame farthest (in view direction) from those taken.
    chosen: list[tuple[float, np.ndarray, Frame]] = []
    while scored and len(chosen) < config.max_sources:
        if not chosen:
            best = min(scored, key=lambda s: abs(s[0] - 25))
        else:
            best = max(scored, key=lambda s: min(np.arccos(np.clip(s[1] @ c[1], -1, 1)) for c in chosen))
        chosen.append(best); scored.remove(best)
    return [c[2] for c in chosen]


def _box(x: torch.Tensor, k: int) -> torch.Tensor:
    return F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)


def sweep(ref: Frame, sources: list[Frame], table: Table, config: SweepConfig = SweepConfig(),
          device: torch.device | str = "cpu") -> SweepResult:
    dev = torch.device(device)
    r_img, _ = gray(ref.image, config.width)
    H, W = r_img.shape[-2:]
    cam = ref.camera.scaled(W, H)
    r_img = r_img.to(dev)
    k = config.window
    r_mean = _box(r_img, k)
    r_var = (_box(r_img * r_img, k) - r_mean ** 2).clamp_min(0)
    textured = r_var.sqrt() >= config.min_texture

    src = []
    for s in sources:
        img, _ = gray(s.image, config.width)
        src.append((img.to(dev), s.camera.scaled(img.shape[-1], img.shape[-2])))

    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    rays = cam.rays(xs, ys)                                  # H x W x 3
    n, c0 = table.normal, table.normal @ table.point
    denom = rays @ n
    heights = np.arange(config.h_min, config.h_max + 1e-9, config.h_step)
    volume = torch.full((len(heights), H, W), -1.0, device=dev)
    for hi, h in enumerate(heights):
        t = (c0 + h - cam.center @ n) / np.where(np.abs(denom) > 1e-9, denom, np.nan)
        pts = cam.center + rays * t[..., None]
        scores = []
        for img, scam in src:
            px, depth = scam.project(pts)
            gx = px[..., 0] / (scam.width - 1) * 2 - 1
            gy = px[..., 1] / (scam.height - 1) * 2 - 1
            ok = (depth > 0) & (np.abs(gx) <= 1) & (np.abs(gy) <= 1) & np.isfinite(gx) & np.isfinite(gy)
            grid = torch.from_numpy(np.stack([np.nan_to_num(gx, nan=2.0), np.nan_to_num(gy, nan=2.0)], -1)).float()[None].to(dev)
            warped = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            s_mean = _box(warped, k)
            s_var = (_box(warped * warped, k) - s_mean ** 2).clamp_min(0)
            cov = _box(r_img * warped, k) - r_mean * s_mean
            zncc = cov / (r_var * s_var + 1e-8).sqrt()
            valid = torch.from_numpy(ok)[None, None].to(dev) & (s_var.sqrt() >= config.min_texture * 0.5)
            scores.append(torch.where(valid, zncc, torch.full_like(zncc, float("nan")))[0, 0])
        stack = torch.stack(scores)                          # S x H x W
        n_valid = (~stack.isnan()).sum(0)
        keep = max(1, len(src) // 2)
        top = torch.nan_to_num(stack, nan=-2.0).topk(keep, dim=0).values
        weight = (top > -1.5).float()
        agg = (top * weight).sum(0) / weight.sum(0).clamp_min(1)
        agg = torch.where(n_valid >= config.min_valid_sources, agg, torch.full_like(agg, -1.0))
        volume[hi] = agg

    best, idx = volume.max(0)
    # Sub-step refinement: parabola through the neighbours of the best height.
    i0 = idx.clamp(1, len(heights) - 2)
    s_m = volume.gather(0, (i0 - 1)[None])[0]
    s_0 = volume.gather(0, i0[None])[0]
    s_p = volume.gather(0, (i0 + 1)[None])[0]
    curv = s_m - 2 * s_0 + s_p
    offset = torch.where(curv < -1e-6, 0.5 * (s_m - s_p) / curv, torch.zeros_like(curv)).clamp(-0.5, 0.5)
    h_best = torch.from_numpy(heights).float().to(dev)[i0] + offset * config.h_step
    good = (best >= config.min_score) & textured[0, 0] & (idx > 0) & (idx < len(heights) - 1)
    height = torch.where(good, h_best, torch.full_like(h_best, float("nan")))
    return SweepResult(height.cpu().numpy(), best.cpu().numpy(), cam, [s.name for s in sources])


def points(result: SweepResult, table: Table) -> tuple[np.ndarray, np.ndarray]:
    """World points of the kept pixels and their (x, y) reference pixels."""
    ys, xs = np.nonzero(np.isfinite(result.height))
    rays = result.camera.rays(xs.astype(float), ys.astype(float))
    h = result.height[ys, xs]
    n = table.normal
    t = (n @ table.point + h - result.camera.center @ n) / (rays @ n)
    return result.camera.center + rays * t[:, None], np.stack([xs, ys], -1)


def _rodrigues(w: torch.Tensor) -> torch.Tensor:
    theta = w.norm() + 1e-12
    k = w / theta
    K = torch.zeros(3, 3, dtype=w.dtype)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3, dtype=w.dtype) + torch.sin(theta) * K + (1 - torch.cos(theta)) * K @ K


def refine_sources(ref: Frame, sources: list[Frame], table: Table, first: SweepResult, config: SweepConfig = SweepConfig(),
                   min_score: float = 0.7, iterations: int = 80) -> list[Frame]:
    """Corrects each source's orientation against the reference using the first sweep.

    Tracking error between frames of an orbit is mostly a small rotation; 0.2 degrees at
    30 cm moves the image by about a millimeter, which the sweep reads as several
    millimeters of height. Holding the confident first-pass surface fixed, each source is
    rotated about its own center to maximize ZNCC with the reference. Rotation alone, as
    rotation and translation are nearly interchangeable over a scene this flat; residual
    translation error only scales heights by its share of the baseline (about 1% per mm).
    """
    r_img, _ = gray(ref.image, config.width)
    H, W = r_img.shape[-2:]
    keep = np.isfinite(first.height) & (first.score >= min_score)
    if keep.sum() < 500:
        return sources
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    rays = first.camera.rays(xs, ys)
    n = table.normal
    h = np.where(keep, first.height, 0.0)
    t = (n @ table.point + h - first.camera.center @ n) / (rays @ n)
    pts = torch.from_numpy((first.camera.center + rays * t[..., None]).reshape(-1, 3))
    mask = torch.from_numpy(keep)[None, None]
    k = config.window
    r_mean = _box(r_img, k)
    r_var = (_box(r_img * r_img, k) - r_mean ** 2).clamp_min(0)
    out = []
    for s in sources:
        img, _ = gray(s.image, config.width)
        cam = s.camera.scaled(img.shape[-1], img.shape[-2])
        R0 = torch.from_numpy(cam.rotation)
        C = torch.from_numpy(cam.center)
        w = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([w], lr=4e-4)

        def loss_fn() -> torch.Tensor:
            R = _rodrigues(w) @ R0
            c = (pts - C) @ R
            z = (-c[:, 2]).clamp_min(1e-6)
            u = cam.cx + cam.fx * c[:, 0] / z
            v = cam.cy - cam.fy * c[:, 1] / z
            grid = torch.stack([u / (cam.width - 1) * 2 - 1, v / (cam.height - 1) * 2 - 1], -1).reshape(1, H, W, 2).float()
            warped = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            s_mean = _box(warped, k)
            s_var = (_box(warped * warped, k) - s_mean ** 2).clamp_min(0)
            zncc = (_box(r_img * warped, k) - r_mean * s_mean) / (r_var * s_var + 1e-8).sqrt()
            inside = mask & (grid.abs() < 1).all(-1)[:, None]
            return -(zncc * inside).sum() / inside.sum().clamp_min(1)

        before = float(loss_fn())
        for _ in range(iterations):
            opt.zero_grad()
            loss = loss_fn()
            loss.backward()
            opt.step()
        after = float(loss_fn())
        fixed = s.camera.world_from_camera.copy()
        if after < before:
            fixed[:3, :3] = (_rodrigues(w.detach()) @ R0).numpy()
        out.append(Frame(type(s.camera)(s.camera.fx, s.camera.fy, s.camera.cx, s.camera.cy, s.camera.width, s.camera.height, fixed),
                         image=s.image, name=s.name))
    return out
