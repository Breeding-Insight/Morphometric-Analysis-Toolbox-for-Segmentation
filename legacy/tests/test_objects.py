"""Seed counting: find, split and measure many objects in one mask."""

import math

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from mats.objects import (
    area_estimate_count,
    fill_enclosed_holes,
    find_objects,
    measure_object,
    measure_objects,
    objects_overlay,
    typical_area,
)


def _canvas(shape=(300, 400)):
    return np.zeros(shape, dtype=np.uint8)


def _disk(mask, centre, radius=20):
    cv2.circle(mask, centre, radius, 255, -1)
    return mask


def test_empty_mask_counts_zero():
    found = find_objects(_canvas())
    assert found["objects"] == [] and found["blob_count"] == 0
    assert found["area_estimate"] == 0


def test_separate_disks_are_each_counted_and_numbered_in_reading_order():
    mask = _canvas()
    for centre in ((300, 60), (60, 60), (180, 200)):
        _disk(mask, centre)
    found = find_objects(mask)
    assert [obj["object_id"] for obj in found["objects"]] == [1, 2, 3]
    assert [obj["centroid"] for obj in found["objects"]] == [
        pytest.approx((60, 60)), pytest.approx((300, 60)), pytest.approx((180, 200)),
    ]
    assert not any(obj["split"] for obj in found["objects"])
    # The label image numbers the same objects.
    assert found["labels"][60, 60] == 1 and found["labels"][60, 300] == 2


def test_touching_pair_splits_into_two_equal_halves():
    mask = _disk(_disk(_canvas(), (150, 100)), (182, 100))
    found = find_objects(mask)
    assert len(found["objects"]) == 2 and found["blob_count"] == 1
    assert all(obj["split"] for obj in found["objects"])
    first, second = (obj["area_px"] for obj in found["objects"])
    assert abs(first - second) <= 0.05 * (first + second)
    # Splitting assigns every pixel once: no area is added or lost.
    assert first + second == int((mask > 0).sum())


def test_split_none_counts_each_blob_once():
    mask = _disk(_disk(_canvas(), (150, 100)), (182, 100))
    found = find_objects(mask, split="none")
    assert len(found["objects"]) == 1 and not found["objects"][0]["split"]


@pytest.mark.parametrize("strength", ["standard", "strong", "aggressive"])
@pytest.mark.parametrize("angle", [0, 23, 45, 72.56, 90, 137])
def test_single_elongated_shapes_are_not_over_split(angle, strength):
    # 72.56 degrees rasterizes with several equal, unconnected distance maxima.
    ellipse = _canvas()
    cv2.ellipse(ellipse, (200, 150), (55, 35), angle, 0, 360, 255, -1)
    assert len(find_objects(ellipse, split_strength=strength)["objects"]) == 1
    # A teardrop: a disk with a tapering point.
    teardrop = _canvas()
    cv2.circle(teardrop, (200, 100), 18, 255, -1)
    points = np.array([[184, 92], [216, 92], [200, 150]], dtype=np.float64)
    centre = np.array([200.0, 110.0])
    turn = math.radians(angle)
    rotation = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
    cv2.fillPoly(teardrop, [np.round((points - centre) @ rotation.T + centre).astype(np.int32)], 255)
    assert len(find_objects(teardrop, split_strength=strength)["objects"]) == 1


@pytest.mark.parametrize("spacing, strength", [(20, "strong"), (16, "aggressive")])
@pytest.mark.parametrize("isolated", [False, True])
def test_stronger_watershed_separates_dense_clusters(spacing, strength, isolated):
    mask = _canvas()
    for x in (70, 70 + spacing, 70 + 2 * spacing):
        _disk(mask, (x, 70), 25)
    if isolated:
        _disk(mask, (250, 200), 25)
    original = mask.copy()
    baseline = find_objects(mask)
    found = find_objects(mask, split_strength=strength)
    assert len(baseline["objects"]) == 1 + isolated
    assert len(found["objects"]) == 3 + isolated
    assert sum(obj["split"] for obj in found["objects"]) == 3
    # Stronger splitting changes labels, not the foreground or input mask.
    assert np.array_equal(found["labels"] > 0, baseline["labels"] > 0)
    assert np.array_equal(mask, original)
    assert sum(obj["area_px"] for obj in found["objects"]) == np.count_nonzero(found["labels"])
    again = find_objects(mask, split_strength=strength)
    assert np.array_equal(found["labels"], again["labels"])
    assert len(find_objects(mask, split="none", split_strength=strength)["objects"]) == 1 + isolated


def test_standard_strength_preserves_existing_settings_and_explicit_overrides():
    mask = _disk(_disk(_canvas(), (150, 100), 25), (166, 100), 25)
    baseline = find_objects(mask, split_depth=0.1, split_min_area=1.4)
    assert np.array_equal(find_objects(mask)["labels"], baseline["labels"])
    override = find_objects(mask, split_strength="aggressive", split_depth=0.1, split_min_area=1.4)
    assert np.array_equal(override["labels"], baseline["labels"])


@pytest.mark.parametrize("kwargs", [
    {"split_strength": "unknown"}, {"split_depth": 0}, {"split_depth": float("nan")},
    {"split_min_area": float("inf")},
])
def test_invalid_split_settings_fail_even_for_empty_masks(kwargs):
    with pytest.raises(ValueError):
        find_objects(_canvas(), **kwargs)


def test_ring_of_touching_seeds_is_split_and_its_gap_stays_open():
    mask = _canvas()
    for centre in ((300, 200), (334, 200), (317, 229)):
        _disk(mask, centre, 18)
    found = find_objects(mask)
    assert len(found["objects"]) == 3
    # The background pocket between the three disks belongs to no seed.
    assert found["labels"][210, 317] == 0


def test_glint_inside_one_seed_is_filled():
    mask = _disk(_canvas(), (100, 100))
    cv2.circle(mask, (100, 100), 3, 0, -1)
    found = find_objects(mask)
    assert len(found["objects"]) == 1
    assert found["labels"][100, 100] == 1


def test_fill_enclosed_holes_needs_a_single_surrounding_object():
    labels = np.zeros((20, 30), np.int32)
    labels[2:9, 2:9] = 1
    labels[5, 5] = 0                       # hole inside object 1
    labels[2:9, 12:16] = 2
    labels[2:9, 17:21] = 3
    labels[2:4, 16] = labels[7:9, 16] = 2  # pocket between objects 2 and 3
    filled = fill_enclosed_holes(labels, max_hole_px=10)
    assert filled[5, 5] == 1
    assert filled[5, 16] == 0
    assert fill_enclosed_holes(labels, max_hole_px=0)[5, 5] == 0


def test_debris_is_rejected_not_counted():
    mask = _disk(_disk(_canvas(), (60, 60)), (200, 60))
    mask[250:256, 300:306] = 255           # a 6 x 6 px fragment: survives the trim
    mask[100, 350] = 255                   # a 1 px speck: trimmed away entirely
    found = find_objects(mask)
    assert len(found["objects"]) == 2
    assert found["rejected"] == [(300, 250, 6, 6)]
    assert len(find_objects(mask, min_area_frac=0)["objects"]) == 3
    assert len(find_objects(mask, min_area_frac=0, trim=False)["objects"]) == 4


def test_a_thin_stalk_neither_lengthens_a_seed_nor_joins_two():
    plain = _disk(_canvas(), (100, 150))
    stalked = plain.copy()
    cv2.line(stalked, (120, 150), (160, 150), 255, 1)      # a 40 px stalk
    cv2.line(stalked, (60, 60), (100, 130), 255, 1)        # a hair touching the seed
    _disk(stalked, (60, 40))                               # ...and another seed
    found = find_objects(stalked)
    assert len(found["objects"]) == 2 and not any(o["split"] for o in found["objects"])
    seed = [o for o in found["objects"] if o["centroid"][1] > 100][0]
    plain_length = measure_object(plain)["length_px"]
    assert measure_objects(found)[seed["object_id"] - 1]["length_px"] == pytest.approx(
        plain_length, abs=2)


def test_an_unsplit_object_with_two_seeds_area_is_flagged():
    mask = _disk(_disk(_disk(_canvas(), (60, 60)), (200, 60)), (300, 200), 30)
    found = find_objects(mask)
    assert len(found["objects"]) == 3
    flags = {o["centroid"][0] > 250: o["possible_cluster"] for o in found["objects"]}
    assert flags == {True: True, False: False}


def test_typical_area_ignores_many_specks():
    assert typical_area([1000, 1000, 1000] + [2] * 50) == 1000


def test_objects_at_the_edge_are_flagged():
    mask = _disk(_disk(_canvas(), (10, 150)), (200, 150))
    found = find_objects(mask)
    assert [obj["edge_clipped"] for obj in found["objects"]] == [True, False]
    # With a cleared margin, the margin's inner edge counts as the edge.
    assert find_objects(mask, edge_px=40)["objects"][0]["edge_clipped"]


def test_area_estimate_counts_blobs_by_single_seed_area():
    assert area_estimate_count([1000, 2100, 2900, 300], [1000, 950, 1050]) == 7
    assert area_estimate_count([1000], []) is None


def test_disk_shape_measures():
    measured = measure_object(_disk(_canvas((100, 100)), (50, 50), 30), 10, 10)
    assert measured["area_px"] == int((_disk(_canvas((100, 100)), (50, 50), 30) > 0).sum())
    assert measured["roundness"] == pytest.approx(1.0, abs=0.01)
    assert measured["aspect_ratio"] == pytest.approx(1.0, abs=0.01)
    # A digital disk's traced perimeter is slightly long, so circularity is near, not at, 1.
    assert 0.88 < measured["circularity"] <= 1.0
    assert measured["length_cm"] == pytest.approx(6.1, abs=0.15)


def test_rotated_ellipse_is_measured_in_physical_units_under_anisotropic_scale():
    # A 6 x 3 cm ellipse at 30 degrees, rasterized at 80 px/cm across and 40 px/cm down.
    px_w, px_h = 80.0, 40.0
    t = np.linspace(0, 2 * math.pi, 720, endpoint=False)
    a, b, theta = 3.0, 1.5, math.radians(30)
    x = a * np.cos(t) * math.cos(theta) - b * np.sin(t) * math.sin(theta)
    y = a * np.cos(t) * math.sin(theta) + b * np.sin(t) * math.cos(theta)
    points = np.c_[x * px_w + 300, y * px_h + 120]
    mask = _canvas((240, 600))
    cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 255)
    measured = measure_object(mask, px_w, px_h)
    assert measured["length_cm"] == pytest.approx(6.0, rel=0.02)
    assert measured["width_cm"] == pytest.approx(3.0, rel=0.03)
    assert measured["area_cm2"] == pytest.approx(math.pi * a * b, rel=0.02)
    assert measured["roundness"] == pytest.approx(b / a, rel=0.03)
    assert measured["aspect_ratio"] == pytest.approx(a / b, rel=0.03)
    # Measured in raw pixels, the stretched raster looks far more elongated.
    assert measure_object(mask)["aspect_ratio"] > measured["aspect_ratio"] * 1.5


def test_without_a_scale_only_pixel_and_shape_measures_are_given():
    measured = measure_object(_disk(_canvas((100, 100)), (50, 50)))
    assert measured["area_cm2"] is None and measured["length_cm"] is None
    assert measured["length_px"] == pytest.approx(41, abs=1)
    assert measured["roundness"] == pytest.approx(1.0, abs=0.01)


def test_measure_objects_keeps_identity_and_counts_match():
    mask = _disk(_disk(_disk(_canvas(), (60, 60)), (150, 100)), (182, 100))
    found = find_objects(mask)
    rows = measure_objects(found, 10, 10)
    assert [row["object_id"] for row in rows] == [1, 2, 3]
    assert sum(row["area_px"] for row in rows) == int((found["labels"] > 0).sum())
    assert all(row["area_cm2"] == pytest.approx(row["area_px"] / 100) for row in rows)


def test_overlay_draws_on_a_copy():
    image = np.full((300, 400, 3), 255, np.uint8)
    mask = _disk(_canvas(), (100, 100))
    found = find_objects(mask)
    drawn = objects_overlay(image, found)
    assert drawn.shape == image.shape and (image == 255).all()
    assert (drawn != 255).any()
