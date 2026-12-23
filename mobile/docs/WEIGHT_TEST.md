# Kitchen-scale weight test

This checks the app's weight estimate for whole pieces of protein (a steak, a chicken breast, a fish fillet, a block of tofu) against a real scale. Ten pieces give us a first error figure; twenty make it solid.

**You need:**
- an iPhone with LiDAR (any Pro model) running the latest dev build;
- a kitchen scale that reads in grams;
- a flat plate. Avoid deep bowls for now.

## Each piece (about 3 minutes)

1. **Weigh the empty plate** and write the number down. Then put the piece on it and weigh it again. The piece's weight is the difference.
   - Weighing the piece alone is also fine, but weigh it right before scanning: cooked meat loses juice as it rests.
2. **Set the plate down** on a table with some texture beside it, in normal room light.
3. **Scan** as usual:
   - Tap the bare table, then the middle of the plate.
   - Circle the plate slowly, including a few views from low down.
   - Tap **Finish scan**, then **Use this plate & identify food**.
4. **Fix the name if it's wrong.** Grams only appear for whole pieces of protein, so if the app says "sauce" for your steak, tap **Other…** and type "steak".
5. **Write down** three things:
   - the scale weight;
   - what the app showed (for example "≈ 240 g");
   - what the piece was ("ribeye, cooked medium", "raw chicken breast", "salmon fillet, skin on").
   - A notes file or photo of the screen is fine.
6. **Variety helps:** raw and cooked pieces, thin and thick ones, with and without bone or skin.

Send the scans (**Share food scans**) together with your list of weights. Each scan folder now includes the depth data and geometry, so we can recompute everything offline after changing the method, without rescanning.

## What the app does

- **Volume:** the piece's outline on the plate × its average height above the plate, from LiDAR. The underside is assumed to rest flat on the plate.
- **Grams:** volume × 1.05 g/cm³. That density is an estimate for meat, fish and tofu; these tests will correct it.
- **What gets grams:** only whole pieces. Labels like steak, chicken, pork, lamb, fish and tofu get grams; ground, sliced, shredded or piled food gets none, because the gaps between pieces make volume a poor guide to weight.

**Expected error:** on simulated scans the volume is within 15%. On real food we expect roughly ±15–20%, coming from:
- the outline (±5–10%);
- LiDAR noise on a 2–3 cm piece (about ±10%);
- density (±5%).

These tests replace those guesses with measured numbers.

## Known limits

- **LiDAR iPhones only.** Phones without LiDAR show size but no grams. The non-LiDAR method (carving the shape from outlines in several views) comes later.
- **Covered pieces read wrong.** Pieces partly under sauce, garnish or other food come out heavy or light.
- **Bone counts as meat.** Bone is denser than meat, so bone-in cuts may read a little light.
