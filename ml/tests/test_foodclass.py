from foodclass.labels import category, normalize


def test_labels_merge_across_datasets():
    assert normalize("french_fries") == normalize("french fries") == "french fries"
    assert normalize("hamburg") == "hamburger"
    assert normalize("chicken duck") == "chicken"


def test_categories():
    assert category("steak") == "protein"
    assert category("fried rice") == "starch"
    assert category("broccoli") == "vegetable"
    assert category("chocolate cake") == "dessert"
    assert category("ice cream") == "dessert"
    assert category("banana") == "fruit"
    assert category("coffee") == "drink"
    assert category("sauce") == "sauce"
    assert category("cheese") == "dairy"


def test_restaurant_light_dims_warms_and_keeps_size():
    import random
    import numpy as np
    from PIL import Image
    from foodclass.lowlight import motion_kernel, restaurant_light
    rng = random.Random(0)
    image = Image.fromarray(np.full((64, 80, 3), 170, np.uint8))
    outs = [np.asarray(restaurant_light(image, rng), np.float32) for _ in range(20)]
    assert all(o.shape == (64, 80, 3) for o in outs)
    mean = np.mean([o.mean() for o in outs])
    assert 60 < mean < 165                               # Darker on average, not black.
    assert np.mean([o[..., 0].mean() - o[..., 2].mean() for o in outs]) > 5   # Warmer.
    k = motion_kernel(7, 0.3)
    assert abs(k.sum() - 1) < 1e-6 and k.shape == (7, 7)
