# GPU training run 1 (RunPod, 2026-11-23)

Branch `feat/gpu-training`.
- **Hardware:** one A100-SXM4 80GB pod with 16 vCPUs, in US-MO-1.
- **Driver:** `ml/cloud/pod_run.sh`, run unattended. It works on the pod's local disk, saves results and logs to the network volume `tare-train` (`wpn6abgntl`, 50 GB), and the pod deletes itself at the end.
- **Results downloaded to:** `ml/data/gpu-run-1/` (gitignored).

## Cost

| Item | Cost |
| --- | --- |
| A100 pod, 10.0 h at $2.19/h | ≈ $22 |
| A failed first pod, a self-delete test pod and a CPU pod to fetch results | < $0.50 |
| Network volume, 50 GB at about $0.07/GB-month | ≈ $3.50/month until deleted |

The run hit its 10 h cap partway through the last stage, the EfficientNetV2-S classifier (20 of 30 epochs).

## Results (FoodSeg103 val unless noted)

### Segmenter (`python -m foodseg`), 80 epochs

| | mIoU | food-mask IoU | items found (IoU ≥ 0.5) | ... with the right class |
| --- | --- | --- | --- | --- |
| LR-ASPP MobileNetV3 (shipped, 6 MB) | 29.2% | 90.4% | 67.3% | 50.0% |
| DeepLabV3 MobileNetV3 | 29.7% | 90.6% | 68.8% | 50.7% |

For reference, the old colour/texture PlateItems found 47% of items at IoU 0.5 on 120 FoodSeg103 val photos. That earlier test used Vision's plate mask as the interior, so it isn't the same setup, but the gap is large.

### Classifier (`python -m foodclass`), dataset crops, top-1

| | Food-101 (dish) | FoodSeg103 (item) | Nutrition5k (item, pseudo-labels) |
| --- | --- | --- | --- |
| v1: MobileNetV3, one softmax, 6 epochs at 192 px, frozen half | 85.2 | 69.2 | 71.3 |
| Two-head MobileNetV3, 30 epochs, full fine-tune | 85.2 | 68.7 | 72.3 |
| Two-head EfficientNetV2-S, 20 of 30 epochs (run 1) | 87.3 | 71.7 | 72.7 |
| Two-head EfficientNetV2-S, full 30 epochs (run 2, shipped, 39 MB) | 88.6 | 72.0 | 73.2 |

### End to end (`python -m foodclass.endtoend`, all 7,462 FoodSeg103 val items)

Pipeline: segmenter, then app-style crops of the proposed regions, then classifier.

| Classifier | named correctly, end to end | named when found | noisy-mask crops | clean crops |
| --- | --- | --- | --- | --- |
| v1 | 48.8% | 72.5% | 61.8% | 69.4% |
| Two-head MobileNetV3 | 50.1% | 74.4% | 66.9% | 69.0% |
| Two-head EfficientNetV2-S, run 1 (20 epochs) | 51.6% | 76.6% | 70.2% | 72.1% |
| Two-head EfficientNetV2-S, run 2 (30 epochs, shipped) | 51.9% | 77.1% | 71.4% | 72.6% |

What the numbers say:
- **The segmenter is the big gain.**
- **The new training makes the classifier robust to messy masks:** +5 to +8 points on noisy crops. On clean crops it barely moves.
- **The bigger backbone adds a few points everywhere.**
- **These are dataset numbers.** Real phone plates still need Ilya's FoodScans.

## Lessons for run 2

- **Classifier training was CPU-bound,** at about 180 img/s on 16 vCPUs, because fresh crops with PIL mask filters are slow. The GPU sat mostly idle. Fixes, any one of which would help:
  - pre-generate several roughened crops per item;
  - do the mask morphology on the GPU;
  - pick a pod with more vCPUs.
- **The segmenter trained fast:** 25 s per epoch.
- **The image's system Python needs `--break-system-packages`.** Install torchvision with `--no-deps`, matched to the image's torch.
- **Results on the network volume can be read without a GPU:** start a CPU pod (`--compute-type cpu`, about $0.06/h) with the volume attached.

## Next

- **Real-plate evaluation:** collect FoodScans from the phone and compare old vs new on real plates.
- **Finish the EfficientNetV2-S run** once the data loading is fixed, or train a teacher and distill it.
- **Generated training plates and a learned "not food / unsure" option.**

# GPU training run 2 (RunPod, 2026-11-28)

- **Hardware:** one A100 PCIe pod with 12 vCPUs, in US-MO-1, at $2.09/h, for about 3 h.
- **Cost:** about $6.50, plus a few cents for the CPU pod that fetched the results.
- **What changed:** crop morphology now uses a distance transform (`crops._morph`), which made training about 3x faster (≈ 570 img/s instead of ≈ 180). EfficientNetV2-S finished all 30 epochs in 81 min.
- **Outcome:**
  - EfficientNetV2-S got its full 30 epochs and is now shipped.
  - Two-head MobileNetV3 was retrained; its scores match run 1.
  - ConvNeXt-Tiny never ran because the pod's budget stop fired first.
- **Where things are:**
  - Results: `ml/data/gpu-run-2/` (gitignored).
  - End to end: `ml/foodclass/endtoend-gpu-run-2.json`.
  - The volume and pods are deleted.

**What it says:** the extra epochs bought only +0.3 points end to end, and +1.2 on noisy masks. The classifier has plateaued on this data. The bottleneck is now the segmenter, which finds 67% of items, and the gap between dataset photos and real plates. More epochs or a bigger backbone on the same data won't move it much.

# GPU training run 3 (RunPod, 2026-12-02): restaurant-light augmentation

- **What:** EfficientNetV2-S two-head classifier, 30 epochs, with `--restaurant-light 0.5`. The augmentation (`foodclass/lowlight.py`) simulates a dim, warm, noisy, motion-blurred phone photo.
- **Hardware:** one A100 SXM 80GB pod with 16 vCPUs, in US-MO-1, at $2.19/h. Training took 76 min, about 1.4 h in total.
- **Cost:** about $3, plus cents for the CPU fetch pod. The volume and pods are deleted.
- **Results:** in `ml/data/gpu-run-3/` (gitignored).

| | Run 2 (shipped) | Run 3 (restaurant light) |
| --- | --- | --- |
| Food-101 dish top-1 (dataset crops) | 88.6 | 87.8 |
| FoodSeg103 item top-1 (dataset crops) | 72.0 | 72.5 |
| End to end, FoodSeg103 val | 51.9% | 51.6% |
| ... named when found | 77.0% | 76.7% |
| ... with item fusion (alpha 1, beta 0.3) | 78.1% | 78.3% |
| End to end, val photos dimmed with `--dim` | 41.5% | 44.2% |
| ... named when found, dimmed | 69.0% | 73.5% |
| Field scans: items right with fusion (19 labeled) | 8 | 8 |
| Field scans: dish right (7 labeled) | 3 | 2 (lost the club sandwich, which became "hamburger") |

**Decision: not shipped.**
- It helps a lot on dimmed photos.
- But that test uses the same simulated degradation it was trained on, so the gain is likely overstated.
- On real scans it ties on items and is one dish worse.
- On clean photos it is level, except for a slightly weaker dish head.

Re-run `python -m foodclass.field_eval --cls data/gpu-run-3/foodclass-effv2.pt` as more labeled scans come in. Ship it (`python -m foodclass --work data/gpu-run-3 export --checkpoint foodclass-effv2.pt`) if it pulls ahead on real plates.
