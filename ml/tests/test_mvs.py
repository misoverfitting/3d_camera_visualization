import numpy as np

from mvs import evaluate, geometry, heightmap, sweep, synth


def test_camera_projection_round_trip():
    cam = synth.look_at(np.array([0.1, 0.3, 0.05]), np.zeros(3), 480.0, 640, 480)
    xs, ys = np.array([10.0, 320.0, 600.0]), np.array([20.0, 240.0, 400.0])
    pts = cam.center + cam.rays(xs, ys) * 0.3
    px, depth = cam.project(pts)
    assert np.allclose(px, np.stack([xs, ys], -1)) and np.allclose(depth, 0.3)


def test_heightmap_median_per_cell():
    table = geometry.Table(np.zeros(3), np.array([0, 1.0, 0]))
    pts = np.array([[0.001, 0.010, 0.001], [0.001, 0.012, 0.001], [0.001, 0.030, 0.001]])
    hm = heightmap.bin_points(pts, table, np.array([-0.01, -0.01]), 10, 0.002)
    assert np.nanmax(hm.height) == 0.012 and np.isfinite(hm.height).sum() == 1


def test_sweep_recovers_rendered_heights():
    scan, truth = synth.scene(width=240, height=180, ring=8)
    config = sweep.SweepConfig(width=240, h_step=0.001, window=5)
    cam, _ = evaluate.camera_heights(scan, config, refine=0)
    world = scan.table.world(cam.centers())
    t = truth(world[..., 0], -world[..., 2])
    food = (np.hypot(world[..., 0], world[..., 2]) < 0.09) & (t > 0.006)
    s = evaluate.stats(cam.height, t, food)
    assert s["coverage"] > 0.5 and s["medianAbsMm"] < 1.5, s
