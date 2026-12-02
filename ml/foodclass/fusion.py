"""Naming items with more than the item classifier's crop: the dish the whole plate looks
like (dish_items.json, a hand-written prior) and the segmenter's own class probabilities
for the region. Same arithmetic as the app (LocalFoodID.swift, `ItemFusion`).

    fused ∝ ((1 - beta) * p_item + beta * p_seg) * (1 + alpha * prior)
    prior[item] = sum over the top dishes d of p_dish[d] * [item usually on d]

`python -m foodclass.fusion tune data/gpu-run-2/fusion-dump.npz` grid-searches alpha and
beta on half the FoodSeg103 val items (dumped by `foodclass.endtoend --dump`) and reports
the other half.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TABLE = Path(__file__).with_name("dish_items.json")
TOP_DISHES = 3


def dish_table(dishes: list[str], items: list[str], path: Path = TABLE) -> np.ndarray:
    """(dishes x items) 0/1 matrix: item usually seen on the dish."""
    table = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("_")}
    index = {name: i for i, name in enumerate(items)}
    out = np.zeros((len(dishes), len(items)), np.float32)
    for d, name in enumerate(dishes):
        for item in table.get(name, []):
            out[d, index[item]] = 1
    return out


def prior(p_dish: np.ndarray, table: np.ndarray, top: int = TOP_DISHES) -> np.ndarray:
    """(N x dishes) dish probabilities -> (N x items) prior in 0...1."""
    p = np.array(p_dish, np.float32, copy=True)
    if top < p.shape[1]:
        cut = np.sort(p, axis=1)[:, -top][:, None]
        p[p < cut] = 0
    return p @ table


def fuse(p_item: np.ndarray, p_seg: np.ndarray | None, item_prior: np.ndarray | None, alpha: float, beta: float) -> np.ndarray:
    p = p_item if p_seg is None or beta == 0 else (1 - beta) * p_item + beta * p_seg
    if item_prior is not None and alpha:
        p = p * (1 + alpha * item_prior)
    return p / p.sum(axis=1, keepdims=True)


def tune(dump: Path) -> dict:
    d = np.load(dump, allow_pickle=True)
    items, dishes = list(d["items"]), list(d["dishes"])
    p_item, p_seg, p_dish, truth = d["p_item"], d["p_seg"], d["p_dish"], d["truth"]
    item_prior = prior(p_dish, dish_table(dishes, items))
    n = len(truth)
    order = np.random.default_rng(0).permutation(n)
    fit, test = order[: n // 2], order[n // 2:]

    def acc(idx: np.ndarray, alpha: float, beta: float) -> float:
        return float((fuse(p_item[idx], p_seg[idx], item_prior[idx], alpha, beta).argmax(1) == truth[idx]).mean())

    grid = [(a, b) for a in (0, 0.25, 0.5, 1, 2, 4) for b in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)]
    scores = {(a, b): acc(fit, a, b) for a, b in grid}
    best_a, best_b = max(scores, key=scores.get)
    best_seg = max((b for _, b in grid), key=lambda b: scores[(0, b)])
    best_dish = max((a for a, _ in grid), key=lambda a: scores[(a, 0)])
    return {
        "items": n, "tuneHalf": len(fit), "testHalf": len(test),
        "test": {
            "classifierOnly": acc(test, 0, 0),
            "segmenterOnly": float((p_seg[test].argmax(1) == truth[test]).mean()),
            f"plusSegmenter(beta={best_seg})": acc(test, 0, best_seg),
            f"plusDish(alpha={best_dish})": acc(test, best_dish, 0),
            f"both(alpha={best_a},beta={best_b})": acc(test, best_a, best_b),
        },
        "best": {"alpha": best_a, "beta": best_b},
        "grid": {f"{a},{b}": round(s, 4) for (a, b), s in scores.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m foodclass.fusion")
    parser.add_argument("command", choices=["tune"])
    parser.add_argument("dump", type=Path)
    args = parser.parse_args()
    print(json.dumps(tune(args.dump), indent=1))


if __name__ == "__main__":
    main()
