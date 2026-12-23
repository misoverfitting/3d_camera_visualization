"""Per-100 g nutrition for every classifier item label, for the app's before-eating markers.

    python -m foodclass.nutrition_table      # writes mobile/.../Assets/nutrition_per100g.json

Values come from Nutrition5k's ingredient table (data/nutrition5k/metadata/ingredients_metadata.csv,
per gram, from USDA data; Nutrition5k is CC BY 4.0). Each label maps to the Nutrition5k entries
for the ways that food is usually served (chicken -> breast, thigh, fried, roast ...):
  - calories: the range across those entries (lowest to highest). A label with one entry, or
    entries within 10% of each other, gets +-10% around their mean, flagged "assumedRange".
  - fat, protein, carbs: medians across the entries.
Labels with no real equivalent use the nearest food and are flagged "proxy". Entries that are the
dry or raw form of a cooked food (macaroni, kidney beans, chow mein noodles, broth concentrate in this
table) are left out of the cooked labels.
Every Nutrition5k ingredient is also written on its own, so a name the user types can be looked up.
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "ml/data/nutrition5k/metadata/ingredients_metadata.csv"
LABELS = ROOT / "mobile/modules/tare-capture/ios/Assets/FoodClassifier.labels.json"
OUT = ROOT / "mobile/modules/tare-capture/ios/Assets/nutrition_per100g.json"

CHEESES = ["cheese", "cheddar cheese", "mozzarella cheese", "swiss cheese", "parmesan cheese", "american cheese",
           "feta cheese", "brie cheese", "provolone cheese", "gouda cheese"]
MUSHROOM = ["mushroom"]
MAP: dict[str, list[str]] = {
    "almond": ["almonds"], "apple": ["apple"], "apricot": ["apricots"], "artichoke": ["artichokes"],
    "arugula": ["arugula"], "asparagus": ["asparagus"], "avocado": ["avocado"], "bacon": ["bacon", "turkey bacon"],
    "bagel": ["bagels"], "banana": ["banana"], "bean sprouts": ["bean sprouts"],
    "beans": ["black beans", "pinto beans", "white beans", "baked beans", "refried beans"],
    "beef": ["beef", "roast beef", "brisket", "ground beef", "steak"],
    "berries": ["berries", "blueberries", "raspberries", "blackberries", "strawberries"],
    "biscuit": ["biscuits"], "blueberry": ["blueberries"], "bok choy": ["bok choy"],
    "bread": ["bread", "white bread", "wheat bread", "whole wheat bread", "multigrain bread", "sourdough bread", "rye bread"],
    "broccoli": ["broccoli"], "brown rice": ["brown rice"], "brussels sprouts": ["brussels sprouts"],
    "cabbage": ["cabbage"], "caesar salad": ["caesar salad"],
    "cake": ["cakes", "chocolate cake", "carrot cake", "cheesecake", "cupcakes"], "candy": ["candies"],
    "carrot": ["carrot", "baby carrots"], "cashew": ["cashews"], "cauliflower": ["cauliflower"], "celery": ["celery"],
    "cheese": CHEESES, "cherry": ["cherries"],
    "chicken": ["chicken", "chicken breast", "chicken thighs", "grilled chicken", "roast chicken", "fried chicken",
                "chicken drumsticks", "chicken wings"],
    "chickpeas": ["chickpeas"], "chocolate": ["chocolate", "dark chocolate"], "coffee": ["coffee", "latte", "cappuccino"],
    "corn": ["corn", "corn on the cob"], "cottage cheese": ["cottage cheese"], "couscous": ["couscous"], "crab": ["crab"],
    "cucumber": ["cucumbers"], "date": ["dates"], "dumplings": ["dumplings"],
    "egg": ["eggs", "hard boiled eggs", "fried eggs", "poached eggs"], "eggplant": ["eggplant"],
    "enoki mushroom": MUSHROOM, "fig": ["figs"],
    "fish": ["fish", "salmon", "cod", "tilapia", "tuna", "halibut", "trout"], "french fries": ["french fries"],
    "garlic": ["garlic"], "ginger": ["ginger"], "granola": ["granola"], "grape": ["grapes"], "green beans": ["green beans"],
    "ground meat": ["ground beef", "ground pork", "ground turkey", "ground chicken"],
    "hamburger": ["hamburgers", "burgers", "cheeseburgers"], "hash browns": ["hash browns"],
    "herbs": ["basil", "cilantro", "parsley", "rosemary", "thyme"], "ice cream": ["ice creams"],
    "juice": ["orange juice", "apple juice", "grape juice", "cranberry juice"], "kale": ["kale"], "kelp": ["seaweed"],
    "kimchi": ["kimchi"], "king oyster mushroom": MUSHROOM, "kiwi": ["kiwi"], "lamb": ["lamb", "lamb chops"],
    "lemon": ["lemon"], "lentils": ["lentils"], "lettuce": ["lettuce", "mixed greens"], "mango": ["mangos"],
    "mashed potatoes": ["mashed potatoes"], "melon": ["cantaloupe", "honeydew melons"], "milk": ["milk", "skim milk"],
    "milkshake": ["milk shakes"], "noodles": ["noodles", "rice noodles", "lo mein"], "oatmeal": ["oatmeal"],
    "okra": ["okra"], "olives": ["olives"], "onion": ["onions"], "orange": ["orange"], "oyster mushroom": MUSHROOM,
    "pasta": ["pasta", "spaghetti"], "peach": ["peaches", "peach"], "peanut": ["peanuts"], "pear": ["pears"],
    "pepper": ["bell peppers"], "pie": ["pies", "apple pie", "cherry pie", "pecan pie", "blueberry pie"],
    "pineapple": ["pineapple"], "pizza": ["pizza", "cheese pizza", "pepperoni pizza"], "popcorn": ["popcorn"],
    "pork": ["pork", "roast pork", "pork chops"], "potato": ["potatoes", "baked potatoes", "red potatoes", "roasted potatoes"],
    "pudding": ["puddings"], "pumpkin": ["pumpkins"], "quinoa": ["quinoa"], "raspberry": ["raspberries"],
    "rice": ["white rice", "rice"], "salad": ["salads", "garden salad"], "salsa": ["salsa"],
    "sauce": ["pasta sauce", "gravy", "barbecue sauce", "pesto", "teriyaki sauce"], "sausage": ["sausage"],
    "scrambled eggs": ["scrambled eggs"], "seaweed": ["seaweed"],
    "shellfish": ["mussels", "clams", "scallops", "oysters", "lobster", "crab", "shrimp"], "shiitake": MUSHROOM,
    "shrimp": ["shrimp"], "snow peas": ["snow peas"],
    "soup": ["chicken soup", "tomato soup", "miso soup", "chowders"], "soy": ["edamame"],
    "spinach": ["spinach (raw)", "spinach (cooked)"], "spring onion": ["green onions"], "squash": ["squash", "zucchini"],
    "steak": ["steak"], "strawberry": ["strawberries"], "sweet potato": ["sweet potato", "yam"], "tea": ["tea", "iced tea"],
    "tofu": ["tofu"], "tomato": ["tomatoes", "cherry tomatoes"], "tortilla": ["tortilla"], "waffles": ["waffles"],
    "walnut": ["walnuts"], "watermelon": ["watermelon"], "white button mushroom": MUSHROOM, "white radish": ["radishes"],
    "wine": ["wine", "white wine"], "yogurt": ["yogurt", "greek yogurt"], "zucchini": ["zucchini"],
}
# No real equivalent in the table: nearest food.
PROXY: dict[str, list[str]] = {
    "bamboo shoots": ["bean sprouts"], "egg tart": ["custard", "pies"], "fried meat": ["fried chicken", "chicken nuggets", "tempura"],
    "grain salad": ["tabouli"], "steamed bun": ["buns"],
    "dried cranberries": ["raisins"], "red beans": ["pinto beans", "black beans"],
}


def load() -> dict[str, dict[str, float]]:
    rows = {}
    with open(CSV) as f:
        for r in csv.DictReader(f):
            name = r["ingr"].strip()
            if name in ("deprecated", "plate only", "water", "salt"):
                continue
            rows[name] = {"kcal": float(r["cal/g"]) * 100, "fat": float(r["fat(g)"]) * 100,
                          "carbs": float(r["carb(g)"]) * 100, "protein": float(r["protein(g)"]) * 100}
    return rows


def entry(rows, names, proxy=False):
    found = [rows[n] for n in names if n in rows]
    missing = [n for n in names if n not in rows]
    if missing:
        raise SystemExit(f"not in Nutrition5k: {missing}")
    kcal = [r["kcal"] for r in found]
    lo, hi = min(kcal), max(kcal)
    mean = statistics.mean(kcal)
    assumed = hi - lo < 0.1 * mean
    if assumed:
        lo, hi = 0.9 * mean, 1.1 * mean
    out = {"kcalLow": round(lo), "kcalHigh": round(hi),
           "fatG": round(statistics.median(r["fat"] for r in found), 1),
           "proteinG": round(statistics.median(r["protein"] for r in found), 1),
           "carbsG": round(statistics.median(r["carbs"] for r in found), 1),
           "from": names}
    if assumed:
        out["assumedRange"] = True
    if proxy:
        out["proxy"] = True
    return out


def main():
    rows = load()
    labels = json.loads(LABELS.read_text())["items"]
    items = {}
    for label in labels:
        if label in MAP:
            items[label] = entry(rows, MAP[label])
        elif label in PROXY:
            items[label] = entry(rows, PROXY[label], proxy=True)
        else:
            raise SystemExit(f"no mapping for classifier label {label!r}")
    ingredients = {name: entry(rows, [name]) for name in rows}
    for v in ingredients.values():
        v.pop("from")
    OUT.write_text(json.dumps({
        "_about": "Per 100 g, from Nutrition5k ingredient data (CC BY 4.0; values from USDA). kcal range spans the "
                  "usual preparations of each food; assumedRange = +-10% around a single value. Generated by "
                  "ml/foodclass/nutrition_table.py.",
        "items": items, "ingredients": ingredients}, indent=1, sort_keys=True) + "\n")
    wide = sorted(items.items(), key=lambda kv: kv[1]["kcalHigh"] / max(kv[1]["kcalLow"], 1), reverse=True)[:8]
    print(f"{len(items)} labels, {len(ingredients)} ingredients -> {OUT.relative_to(ROOT)}")
    print("widest ranges:", ", ".join(f"{k} {v['kcalLow']}-{v['kcalHigh']}" for k, v in wide))


if __name__ == "__main__":
    main()
