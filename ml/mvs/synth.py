"""A rendered plate of food with known heights, to check the sweep before real orbits exist.

Table at world y = 0 (ARKit: +Y up). A 24 cm plate with a 4 mm well and a 15 mm rim, a
2.5 cm steak-like block and a 4 cm mound. Texture is multi-scale value noise, weak on the
plate (real plates are nearly blank) and strong on the food; Lambertian shading under one
fixed light, so it looks the same from every view, as matte food roughly does.
"""
from __future__ import annotations

import numpy as np

from .geometry import Camera, Frame, Scan, Table


def heights(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    r = np.hypot(u, v)
    plate = np.where(r < 0.09, 0.004, np.where(r < 0.11, 0.004 + (r - 0.09) / 0.02 * 0.011, np.where(r < 0.12, 0.015, 0.0)))
    # Steak: a rounded block, 8 x 6 cm, 2.5 cm tall.
    du, dv = (u + 0.03) / 0.04, (v - 0.02) / 0.03
    block = 0.025 * np.clip(1 - np.maximum(np.abs(du), np.abs(dv)) ** 8, 0, 1) ** 0.25
    # Mound: a 4 cm gaussian pile.
    mound = 0.04 * np.exp(-(((u - 0.045) ** 2 + (v + 0.025) ** 2) / (2 * 0.022 ** 2)))
    food = np.maximum(block, mound)
    return np.where(r < 0.09, plate + food, plate)


def _noise(u: np.ndarray, v: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros_like(u)
    for scale, amp in ((0.02, 0.5), (0.007, 0.3), (0.0025, 0.2)):
        n = 64
        grid = rng.random((n, n))
        x, y = (u / scale) % (n - 1), (v / scale) % (n - 1)
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - x0, y - y0
        fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        out += amp * ((grid[y0, x0] * (1 - fx) + grid[y0, x0 + 1] * fx) * (1 - fy)
                      + (grid[y0 + 1, x0] * (1 - fx) + grid[y0 + 1, x0 + 1] * fx) * fy)
    return out


def albedo(u: np.ndarray, v: np.ndarray, h: np.ndarray) -> np.ndarray:
    r = np.hypot(u, v)
    n = _noise(u, v, 1)
    table = np.stack([0.45 + 0.25 * n, 0.32 + 0.2 * n, 0.2 + 0.1 * n], -1)
    plate = np.stack([0.88 + 0.04 * n] * 3, -1)
    food_mask = (r < 0.09) & (h > 0.006)
    food = np.stack([0.35 + 0.5 * n, 0.2 + 0.35 * _noise(u, v, 2), 0.1 + 0.2 * n], -1)
    out = np.where((r < 0.12)[..., None], plate, table)
    return np.where(food_mask[..., None], food, out)


def look_at(eye: np.ndarray, target: np.ndarray, f: float, w: int, h: int) -> Camera:
    fwd = target - eye; fwd /= np.linalg.norm(fwd)
    up = np.array([0, 1.0, 0]) if abs(fwd[1]) < 0.95 else np.array([0, 0, -1.0])
    x = np.cross(fwd, up); x /= np.linalg.norm(x)
    y = np.cross(x, fwd)
    m = np.eye(4); m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, -fwd, eye
    return Camera(f, f, (w - 1) / 2, (h - 1) / 2, w, h, m)


def render(cam: Camera, steps: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """RGB uint8 image and true depth along the view axis."""
    ys, xs = np.mgrid[0:cam.height, 0:cam.width].astype(float)
    d = cam.rays(xs, ys).reshape(-1, 3)
    o = cam.center
    # March from the plane y = 0.06 down to y = -0.001 and find the first crossing.
    t0 = (0.06 - o[1]) / d[:, 1]; t1 = (-0.001 - o[1]) / d[:, 1]
    ts = np.linspace(0, 1, steps)[None] * (t1 - t0)[:, None] + t0[:, None]
    hit_t = np.full(len(d), np.nan)
    prev = None
    for i in range(steps):
        p = o + d * ts[:, i:i + 1]
        g = p[:, 1] - heights(p[:, 0], -p[:, 2])
        if prev is not None:
            cross = np.isnan(hit_t) & (prev > 0) & (g <= 0)
            a = prev[cross] / (prev[cross] - g[cross])
            hit_t[cross] = ts[cross, i - 1] + a * (ts[cross, i] - ts[cross, i - 1])
        prev = g
    p = o + d * hit_t[:, None]
    u, v = p[:, 0], -p[:, 2]
    h = heights(u, v)
    e = 5e-4
    gu = (heights(u + e, v) - heights(u - e, v)) / (2 * e)
    gv = (heights(u, v + e) - heights(u, v - e)) / (2 * e)
    normal = np.stack([-gu, np.ones_like(gu), gv], -1)  # world (x, y, z) with v = -z
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    light = np.array([0.3, 1.0, 0.2]); light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.clip(normal @ light, 0, 1)
    rgb = np.clip(albedo(u, v, h) * shade[:, None], 0, 1)
    rgb = np.nan_to_num(rgb, nan=0.0)
    return (rgb.reshape(cam.height, cam.width, 3) * 255 + 0.5).astype(np.uint8), hit_t.reshape(cam.height, cam.width)


def scene(width: int = 640, height: int = 480, ring: int = 12, seed: int = 0, pose_noise_m: float = 0.0,
          pose_noise_deg: float = 0.0) -> tuple[Scan, callable]:
    """A Scan whose photo is near-overhead and whose orbit circles the plate; also the
    true height function of table (u, v). Pose noise perturbs the cameras the sweep is
    given (not the ones rendered), like tracking error."""
    rng = np.random.default_rng(seed)
    f = 1450 * width / 1920
    target = np.zeros(3)
    photo_cam = look_at(np.array([0.03, 0.36, 0.05]), target, f, width, height)
    cams = []
    for i in range(ring):
        a = 2 * np.pi * i / ring
        cams.append(look_at(np.array([0.28 * np.cos(a), 0.26, 0.28 * np.sin(a)]), target, f, width, height))
    for i in range(ring // 2):
        a = 2 * np.pi * (i + 0.5) / (ring // 2)
        cams.append(look_at(np.array([0.14 * np.cos(a), 0.34, 0.14 * np.sin(a)]), target, f, width, height))

    def perturbed(c: Camera) -> Camera:
        if not pose_noise_m and not pose_noise_deg:
            return c
        m = c.world_from_camera.copy()
        axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
        ang = np.radians(rng.normal() * pose_noise_deg)
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        rot = np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * k @ k
        m[:3, :3] = rot @ m[:3, :3]
        m[:3, 3] += rng.normal(size=3) * pose_noise_m
        return Camera(c.fx, c.fy, c.cx, c.cy, c.width, c.height, m)

    def frame(c: Camera, name: str) -> Frame:
        img, depth = render(c)
        return Frame(perturbed(c), image=img, name=name)

    table = Table(np.zeros(3), np.array([0, 1.0, 0]))
    scan = Scan(folder=None, table=table, rim_center=np.zeros(3), rim_radius=0.12, surface_height=0.004,
                photo=frame(photo_cam, "photo"), orbit=[frame(c, f"orbit-{i}") for i, c in enumerate(cams)])
    return scan, heights
