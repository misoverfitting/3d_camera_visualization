# Camera-only depth (non-LiDAR phones)

Plane-sweep stereo between the overhead food photo and the orbit frames. The phone's motion tracking supplies every frame's pose in metres, so no model has to guess scale (tare_impl.md §1).

- `sweep.py`:
  - tries heights from −1 to +10 cm above the table in 0.5 mm steps;
  - scores each by patch agreement (ZNCC) across up to 12 orbit frames, keeping the best half;
  - refines the winner to below one step.
  - Pixels without texture or a clear winner are left empty.
  - `refine_sources` then corrects each orbit frame's orientation against the photo, and the sweep runs again (two rounds).
- `heightmap.py`: turns world points into 2 mm cells on the table, taking the median height per cell. Also fuses LiDAR from all frames.
- `evaluate.py`: compares camera-only heights with LiDAR on the same capture, or with the truth on a rendered plate. Item volumes use the app's region masks.
- `synth.py`: the rendered test plate. It has a 24 cm plate, a 2.5 cm steak-like block and a 4 cm mound, with a weakly textured plate and textured food.

```sh
python -m mvs.evaluate data/field-scans/morgan/FoodScans/<scan>    # needs orbit/, saved by app builds from 2026-12-14
python -m mvs.evaluate --synthetic --pose-noise-mm 1 --pose-noise-deg 0.2
python -m pytest -q tests/test_mvs.py
```

## Results on the rendered plate (2026-12-14)

The simulated tracking error is added to every camera given to the sweep: 1 mm / 0.2° and 3 mm / 0.5° per frame.

| Tracking error | Refinement | Food height error, median / 90th pct | Food measured | Block volume | Mound volume |
| --- | --- | --- | --- | --- | --- |
| none | none | 0.3 / 1.7 mm | 73% | −3.0% | −1.6% |
| 1 mm, 0.2° | none | 3.2 / 6.9 mm | 70% | −14.8% | +6.0% |
| 1 mm, 0.2° | 1 round | 0.8 / 2.6 mm | 73% | −3.8% | −5.4% |
| 3 mm, 0.5° | 1 round | 1.8 / 8.2 mm | 72% | −7.6% | +4.5% |
| 3 mm, 0.5° | 2 rounds | 1.7 / 5.7 mm | 73% | −4.0% | +1.1% |

What it says:
- **The matching itself is precise:** under a third of a millimetre with perfect poses.
- **Tracking error between frames is what limits it.** Correcting each frame's orientation recovers most of the loss.
- **Rendered food is easier than real food.** It is matte, evenly textured and still. Real scans will be worse. How much worse is what the LiDAR comparison measures.
- **Speed:** about 3.5 minutes on a laptop CPU at 640 px. An on-phone version needs Metal and a coarse-to-fine sweep.

The app's coordinate conventions are checked against its own LiDAR volumes on field scan 20261201-202745. Potato is 16.0 vs 15.1 cm³, and the steak's two regions together are 167 vs 162 cm³.

## Next

- Run on real orbits from LiDAR phones and compare with LiDAR.
- Plate surface measured around each item (`local_surface` in evaluate.py, reported as `volumeCameraLocalCm3`). On the rendered plate it does worse than the known surface height: the weakly textured plate often leaves too few cells around an item (no estimate on 3 of 6 items), and where there is one it sits about 1 mm high (4.9–5.3 mm vs 4.0 mm true), giving −7 to −10% volume instead of −4 to +1%. It stays a reported column only, until real scans show whether their global surface height is biased.
- Fill texture-less patches (white plate, smooth purée) with a monocular depth model scaled to these heights.
- Port to Metal once the real-scan numbers justify it.
