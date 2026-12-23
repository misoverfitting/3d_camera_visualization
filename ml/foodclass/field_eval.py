"""Accuracy on real phone scans (ml/data/field-scans), where it counts.

Each scan folder holds what the app saw (scan.json, region-<i>.jpg classifier inputs,
plate-input.jpg, and for newer scans plate.jpg plus region-<i>-mask.png) and, once
someone said what was really there, labels.json:

    {"dish": {"truth": "beef tartare", "accept": ["beef tartare"]},
     "regions": {"2": {"truth": "raw minced beef", "accept": ["ground meat", "beef", "steak"]}},
     "skip": false}

`accept` lists the classifier labels that count as right; empty means the food has no
label in the model (counted as out of vocabulary, never right). Regions without an entry
are not scored.

Scores, per scan and in total:
- shipped: what the phone said (scan.json), i.e. the model and logic of that build;
- replay: the given classifier checkpoint on the same crops;
- +seg / +dish / both: replay fused with the segmenter's class probabilities over the
  region and the dish prior (foodclass.fusion), with --alpha / --beta.

    python -m foodclass.field_eval --cls data/gpu-run-2/foodclass-effv2.pt \\
        --seg data/gpu-run-1/checkpoint.pt --alpha 1 --beta 0.3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import fusion
from .endtoend import Classifier
from .labels import normalize
from .train import device

ML = Path(__file__).resolve().parents[1]


def scans(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.rglob("scan.json"))


class SegProbs:
    """Mean segmenter class probabilities over a region, mapped to the item labels."""

    def __init__(self, path: Path, items: list[str], dev: torch.device):
        from foodseg.train import load, to_tensor
        self.model, config, _ = load(path)
        self.model = self.model.to(dev).eval()
        self.size, self.to_tensor, self.dev = config["size"], to_tensor, dev
        names = {int(k): normalize(v) for k, v in json.loads((ML / "data" / "FoodSeg103" / "id2label.json").read_text()).items()}
        index = {n: i for i, n in enumerate(items)}
        self.items = items
        self.map = np.zeros((len(names) - 1, len(items)), np.float32)
        for j in range(self.map.shape[0]):
            if names.get(j + 1) in index:
                self.map[j, index[names[j + 1]]] = 1

    @torch.no_grad()
    def __call__(self, plate: Image.Image, mask: np.ndarray) -> np.ndarray:
        x = self.to_tensor(plate.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR))[None].to(self.dev)
        probs = self.model(x).float()[0, 1:].softmax(0)
        h, w = mask.shape
        probs = torch.nn.functional.interpolate(probs[None], size=(h, w), mode="bilinear", align_corners=False)[0]
        mean = probs[:, torch.from_numpy(mask).to(probs.device)].mean(1).cpu().numpy() @ self.map
        return mean / max(mean.sum(), 1e-9)

    def onehot(self, label: str | None) -> np.ndarray | None:
        """Older scans kept only the segmenter's top class."""
        if label is None or normalize(label) not in self.items:
            return None
        out = np.full(len(self.items), 0.1 / len(self.items), np.float32)
        out[self.items.index(normalize(label))] += 0.9
        return out


def evaluate(root: Path, cls_path: Path, seg_path: Path | None, alpha: float, beta: float) -> dict:
    dev = device()
    model = Classifier(cls_path, dev)
    assert model.two_head, "field_eval needs a two-head classifier"
    dishes = [normalize(d) for d in torch.load(cls_path, map_location="cpu")["config"]["dishes"]]
    table = fusion.dish_table(dishes, model.labels)
    seg = SegProbs(seg_path, model.labels, dev) if seg_path else None
    variants = ["shipped", "replay", "+seg", "+dish", "both"]
    totals = {v: 0 for v in variants} | {"regions": 0, "outOfVocab": 0, "dishes": 0, "dishShipped": 0, "dishReplay": 0}
    per_scan = []
    for folder in scans(root):
        labels_path = folder / "labels.json"
        if not labels_path.exists():
            continue
        truth = json.loads(labels_path.read_text())
        if truth.get("skip"):
            continue
        scan = json.loads((folder / "scan.json").read_text())
        row: dict = {"scan": str(folder.relative_to(root)), "regions": []}
        p_dish = None
        if (folder / "plate-input.jpg").exists():
            p_dish = model.probs([Image.open(folder / "plate-input.jpg")])[0][0]
        if "dish" in truth:
            accept = set(truth["dish"]["accept"])
            shipped = scan["dish"][0]["label"] if scan.get("dish") else None
            replay = dishes[int(p_dish.argmax())] if p_dish is not None else None
            totals["dishes"] += 1
            totals["dishShipped"] += shipped in accept
            totals["dishReplay"] += replay in accept
            row["dish"] = {"truth": truth["dish"]["truth"], "shipped": shipped, "replay": replay}
        prior = fusion.prior(p_dish[None], table)[0] if p_dish is not None else None
        plate = Image.open(folder / "plate.jpg") if (folder / "plate.jpg").exists() else None
        for key, entry in truth.get("regions", {}).items():
            i = int(key)
            region = scan["regions"][i]
            accept = set(entry["accept"])
            totals["regions"] += 1
            totals["outOfVocab"] += not accept
            p_item = model.probs([Image.open(folder / f"region-{i}.jpg")])[1][0]
            mask_path = folder / f"region-{i}-mask.png"
            if seg and plate is not None and mask_path.exists():
                p_seg = seg(plate, np.asarray(Image.open(mask_path)) > 127)
            else:
                p_seg = seg.onehot(region.get("segmenterClass")) if seg else None
            guesses = {
                "shipped": region["top"][0]["label"],
                "replay": model.labels[int(p_item.argmax())],
                "+seg": model.labels[int(fusion.fuse(p_item[None], None if p_seg is None else p_seg[None], None, 0, beta).argmax())],
                "+dish": model.labels[int(fusion.fuse(p_item[None], None, None if prior is None else prior[None], alpha, 0).argmax())],
                "both": model.labels[int(fusion.fuse(p_item[None], None if p_seg is None else p_seg[None],
                                                     None if prior is None else prior[None], alpha, beta).argmax())],
            }
            for v in variants:
                totals[v] += guesses[v] in accept
            row["regions"].append({"region": i, "truth": entry["truth"], **guesses})
        per_scan.append(row)
    n = max(1, totals["regions"])
    return {
        "settings": {"classifier": str(cls_path), "segmenter": str(seg_path) if seg_path else None, "alpha": alpha, "beta": beta},
        "dishRight": {"scored": totals["dishes"], "shipped": totals["dishShipped"], "replay": totals["dishReplay"]},
        "itemsRight": {"scored": totals["regions"], "outOfVocab": totals["outOfVocab"],
                       **{v: f"{totals[v]}/{totals['regions']} ({100 * totals[v] / n:.0f}%)" for v in variants}},
        "scans": per_scan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m foodclass.field_eval")
    parser.add_argument("--root", type=Path, default=ML / "data" / "field-scans")
    parser.add_argument("--cls", type=Path, default=ML / "data" / "gpu-run-2" / "foodclass-effv2.pt")
    parser.add_argument("--seg", type=Path, default=ML / "data" / "gpu-run-1" / "checkpoint.pt")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.3)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root, args.cls, args.seg, args.alpha, args.beta), indent=1))


if __name__ == "__main__":
    main()
