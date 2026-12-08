import cv2
import numpy as np
import pytest
from regionlab.project import decode_mask, encode_mask
from regionlab.vision import (add_threshold_border, box_object, centered_box, clear_dust, decode_rle_bytes, dust_sizes,
                              edge_snap_field, encode_rle_bytes, erase, fill_holes, flash_fill, foreground, grow_edge,
                              hole_at, object_at, outlines, place_crop, region_at, regions, remove_dust, snap_edge,
                              snap_from_field, threshold_border, zoom_box)


def picture(height=60, width=80, value=230):
    return np.full((height, width, 3), value, np.uint8)


def ring(shape=(60, 80), center=(30, 30), outer=12, inner=5):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    distance = np.hypot(xx - center[0], yy - center[1])
    return (distance <= outer) & (distance > inner)


def state_with(*masks):
    return {'status': 'unstarted', 'negative': False,
            'objects': [{'id': f'o{n}', 'class_id': 1, 'mask': encode_mask(m)} for n, m in enumerate(masks)]}


def test_foreground_matches_mats_threshold_and_browser_gray():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)
    expected = cv2.threshold(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), 120, 255, cv2.THRESH_BINARY_INV)[1] > 0
    assert (foreground(image, 120) == expected).all()
    assert (foreground(image, 120, darker=False) == ~expected).all()
    # The canvas computes gray in JavaScript with OpenCV's fixed-point weights; the preview must match.
    r, g, b = (image[..., n].astype(np.int64) for n in range(3))
    assert ((r * 9798 + g * 19235 + b * 3735 + 16384) >> 15 == cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)).all()


def test_region_at_selects_only_the_clicked_region():
    image = picture()
    image[10:20, 10:20] = 40
    image[30:40, 50:60] = 40
    region = region_at(image, (12, 15), 128)
    assert region.sum() == 100 and region[10:20, 10:20].all() and not region[30:40, 50:60].any()
    assert region_at(image, (70, 5), 128) is None
    # Pixels of existing objects are never picked again.
    taken = np.zeros(image.shape[:2], bool)
    taken[10:20, 10:15] = True
    assert region_at(image, (17, 15), 128, exclude=taken).sum() == 50
    assert region_at(image, (12, 15), 128, exclude=taken) is None
    light = region_at(image, (70, 5), 128, darker=False)
    assert light.sum() == image.shape[0] * image.shape[1] - 200


def test_regions_size_largest_and_edges():
    image = picture()
    image[5:25, 5:25] = 30      # 400 px
    image[40:45, 40:45] = 30    # 25 px
    image[0:10, 70:80] = 30     # touches the edge
    def sizes(**options):
        return sorted(int(m.sum()) for m in regions(image, 128, **options))
    assert sizes() == [25, 400]
    assert sizes(min_pixels=100) == [400]
    assert sizes(skip_edges=False) == [25, 100, 400]
    assert sizes(largest_only=True) == [400]


def test_fill_holes_fills_enclosed_holes_only():
    mask = ring()
    filled = fill_holes(mask)
    assert filled[30, 30] and filled.sum() > mask.sum()
    # Two separate parts stay separate, and an open notch is not a hole.
    parts = np.zeros((60, 80), bool)
    parts[5:15, 5:15] = parts[5:15, 40:50] = True
    assert (fill_holes(parts) == parts).all()
    notch = np.zeros((60, 80), bool)
    notch[10:30, 10:30] = True
    notch[15:30, 18:22] = False
    assert (fill_holes(notch) == notch).all()


def test_hole_at_fills_only_the_clicked_hole():
    mask = np.zeros((60, 80), bool)
    mask[10:30, 10:50] = True
    mask[15:25, 15:25] = False
    mask[15:25, 35:45] = False
    hole = hole_at(mask, (20, 20))
    assert hole.sum() == 100 and hole[15:25, 15:25].all() and not hole[15:25, 35:45].any()
    assert hole_at(mask, (70, 50)) is None


def test_flash_fill_all_objects_and_by_click():
    state = state_with(ring(), ring(center=(60, 30)))
    filled, target = flash_fill(state)
    assert target is None and all(decode_mask(o['mask'])[30, x] for o, x in zip(filled['objects'], (30, 60)))
    assert filled['status'] == 'in progress'
    # A click in the second ring's hole fills only that object.
    clicked, target = flash_fill(state, (60, 30))
    assert target == 'o1'
    assert decode_mask(clicked['objects'][1]['mask'])[30, 60] and not decode_mask(clicked['objects'][0]['mask'])[30, 30]
    with pytest.raises(ValueError, match='no enclosed holes'):
        flash_fill(filled, (30, 20))
    with pytest.raises(ValueError, match='Click an object'):
        flash_fill(state, (2, 2))
    # Filling by object_id fills only the selected object and respects max_percent.
    by_id, target = flash_fill(state, object_id='o1')
    assert target == 'o1'
    assert decode_mask(by_id['objects'][1]['mask'])[30, 60] and not decode_mask(by_id['objects'][0]['mask'])[30, 30]
    with pytest.raises(ValueError, match='no enclosed holes'):
        flash_fill(by_id, object_id='o1')
    with pytest.raises(ValueError, match='Select an object first'):
        flash_fill(state, object_id='missing')


def test_box_object_finds_the_object_in_the_box():
    rng = np.random.default_rng(1)
    image = rng.integers(200, 256, (80, 100, 3), dtype=np.uint8)
    image[30:50, 40:60] = rng.integers(0, 40, (20, 20, 3), dtype=np.uint8)
    mask = box_object(image, [[34, 24], [66, 56]])
    inside = mask[30:50, 40:60].mean()
    outside = mask.sum() - mask[30:50, 40:60].sum()
    assert inside > 0.9 and outside < 40
    with pytest.raises(ValueError, match='background'):
        box_object(image, [[0, 0], [99, 79]])


def test_object_at_returns_the_topmost_object():
    first = np.zeros((60, 80), bool)
    first[10:40, 10:40] = True
    second = np.zeros((60, 80), bool)
    second[20:30, 20:30] = True
    state = state_with(first, second)
    assert object_at(state, (25, 25)) == 'o1'
    assert object_at(state, (12, 12)) == 'o0'
    assert object_at(state, (70, 50)) is None


def test_erase_selected_or_touched_objects():
    left = np.zeros((60, 80), bool)
    left[10:30, 10:30] = True
    right = np.zeros((60, 80), bool)
    right[10:30, 40:60] = True
    stroke = np.zeros((60, 80), bool)
    stroke[15:20, :] = True
    both = erase(state_with(left, right), stroke)
    assert [decode_mask(o['mask'])[15:20].any() for o in both['objects']] == [False, False]
    one = erase(state_with(left, right), stroke, 'o0')
    assert not decode_mask(one['objects'][0]['mask'])[15:20].any()
    assert decode_mask(one['objects'][1]['mask'])[15:20].all() == right[15:20].all()
    gone = erase(state_with(left, right), left)
    assert [o['id'] for o in gone['objects']] == ['o1']
    with pytest.raises(ValueError):
        erase(state_with(left), right)


def test_outlines_include_holes():
    paths = outlines(ring())
    assert len(paths) == 2 and all(len(p) >= 4 for p in paths)


def test_greenness_matches_the_canvas_formula_and_reads_neutral_for_paper_and_black():
    from regionlab.vision import greenness
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)
    r, g, b = (image[..., n].astype(np.int64) for n in range(3))
    # The canvas preview computes (2G - R - B + 510) >> 2 in JavaScript; Python must save the same values.
    assert ((2 * g - r - b + 510) >> 2 == greenness(image)).all()
    paper_black_leaf = np.array([[[235, 235, 235], [8, 8, 8], [60, 130, 50]]], np.uint8)
    assert greenness(paper_black_leaf).tolist() == [[127, 127, 165]]
    expected = cv2.threshold(greenness(image), 140, 255, cv2.THRESH_BINARY)[1] > 0
    assert (foreground(image, 140, False, 'excess_green') == expected).all()


def test_flash_fill_limit_fills_pinholes_and_keeps_large_holes():
    from regionlab.vision import hole_sizes
    yy, xx = np.ogrid[:100, :100]
    disk = lambda x, y, r: np.hypot(xx - x, yy - y) <= r
    leaf, pin, big = disk(50, 50, 40), disk(35, 50, 2), disk(62, 50, 10)
    mask = leaf & ~pin & ~big
    large, small = hole_sizes(mask)
    assert large == pytest.approx(100 * big.sum() / leaf.sum()) and small == pytest.approx(100 * pin.sum() / leaf.sum())
    assert (fill_holes(mask) == leaf).all()  # 100% fills every hole, as before
    some = fill_holes(mask, small)
    assert some[pin].all() and not some[big].any()
    state = state_with(mask)
    for point in (None, (50, 20)):  # every object, or a click on the object
        with pytest.raises(ValueError, match='Raise the hole size limit'):
            flash_fill(state, point, max_percent=small / 2)
    filled = decode_mask(flash_fill(state, max_percent=1)[0]['objects'][0]['mask'])
    assert filled[pin].all() and not filled[big].any()
    clicked = decode_mask(flash_fill(state, (62, 50), max_percent=0.01)[0]['objects'][0]['mask'])
    assert clicked[big].all() and not clicked[pin].any()  # a click inside one hole fills it, whatever its size


def test_zoom_box_clamps_to_max_side_and_places_crop_back():
    image = picture(height=1500, width=1600)
    # Normal drag inside limit
    assert zoom_box(image, [[100, 200], [399, 499]]) == [100, 200, 400, 500]
    # Dragging wider than 1008 clamps toward the starting anchor
    assert zoom_box(image, [[100, 200], [1500, 1400]]) == [100, 200, 1108, 1208]
    # Reverse drag also clamps to 1008
    assert zoom_box(image, [[1500, 1400], [100, 200]]) == [493, 393, 1501, 1401]
    with pytest.raises(ValueError, match='larger zoom region'):
        zoom_box(image, [[50, 50], [50, 100]])
    # Centered box clamps to image edges
    assert centered_box(image, (10, 10), max_side=1008) == [0, 0, 1008, 1008]
    assert centered_box(image, (800, 750), max_side=1008) == [296, 246, 1304, 1254]
    # Placing a crop mask back into full-image coordinates preserves exact positions
    box = [100, 200, 140, 230]
    crop = np.zeros((30, 40), bool)
    crop[5:10, 8:15] = True
    full = place_crop(image.shape, crop, box)
    assert full.shape == (1500, 1600) and full.sum() == 35
    assert full[205:210, 108:115].all()
    with pytest.raises(ValueError, match='does not match'):
        place_crop(image.shape, np.zeros((10, 10), bool), box)


def test_remove_dust_keeps_largest_and_respects_percent_limit():
    mask = np.zeros((80, 100), bool)
    # Main body with an enclosed hole (30x30 - 6x6 = 864 px)
    mask[10:40, 10:40] = True
    mask[22:28, 22:28] = False
    # Medium disconnected part (12x10 = 120 px)
    mask[50:62, 10:20] = True
    # Two small dust specks (3x3 = 9 px and 2x2 = 4 px)
    mask[10:13, 70:73] = True
    mask[60:62, 80:82] = True
    total = int(mask.sum())
    assert total == 864 + 120 + 9 + 4

    sizes = dust_sizes(mask)
    assert sizes == pytest.approx([100 * 120 / total, 100 * 9 / total, 100 * 4 / total])

    # Default / 5% removes specks (0.9% and 0.4%) while keeping the main body, its hole, and the 12% part.
    cleaned = remove_dust(mask, max_percent=5)
    assert cleaned[10:40, 10:40].sum() == 864 and not cleaned[22:28, 22:28].any()
    assert cleaned[50:62, 10:20].all()
    assert not cleaned[10:13, 70:73].any() and not cleaned[60:62, 80:82].any()

    # 100% keeps only the largest connected piece (still preserving its hole).
    largest_only = remove_dust(mask, max_percent=100)
    assert largest_only.sum() == 864 and not largest_only[22:28, 22:28].any()
    assert not largest_only[50:62, 10:20].any()

    # 0% or single-component or empty masks stay unchanged.
    assert (remove_dust(mask, max_percent=0) == mask).all()
    assert (remove_dust(largest_only, max_percent=100) == largest_only).all()
    assert dust_sizes(largest_only) == []
    empty = np.zeros((20, 20), bool)
    assert not remove_dust(empty).any() and dust_sizes(empty) == []


def test_clear_dust_single_and_all_objects():
    first = np.zeros((60, 80), bool)
    first[5:25, 5:25] = True      # 400 px
    first[50:52, 50:52] = True    # 4 px (~1%)

    second = np.zeros((60, 80), bool)
    second[5:25, 40:60] = True    # 400 px
    second[35:45, 40:50] = True   # 100 px (~20%)
    second[55:57, 70:72] = True   # 4 px (~0.8%)

    state = state_with(first, second)

    # Clear dust on a single object preserves IDs and leaves other objects untouched.
    one = clear_dust(state, object_id='o0', max_percent=5)
    assert [o['id'] for o in one['objects']] == ['o0', 'o1']
    assert decode_mask(one['objects'][0]['mask']).sum() == 400
    assert decode_mask(one['objects'][1]['mask']).sum() == 504
    assert one['status'] == 'in progress'

    with pytest.raises(ValueError, match='no disconnected pieces'):
        clear_dust(one, object_id='o0', max_percent=5)

    # Clear dust on all objects removes small specks from both while keeping the 20% part on o1.
    both = clear_dust(state, max_percent=5)
    assert decode_mask(both['objects'][0]['mask']).sum() == 400
    assert decode_mask(both['objects'][1]['mask']).sum() == 500

    with pytest.raises(ValueError, match='Raise the dust size limit'):
        clear_dust(both, max_percent=5)

    all_largest = clear_dust(both, max_percent=100)
    assert decode_mask(all_largest['objects'][1]['mask']).sum() == 400
    with pytest.raises(ValueError, match='No object has disconnected pieces'):
        clear_dust(all_largest, max_percent=100)


def test_grow_edge_snaps_serration_tips_without_halo_dust_or_filling_holes():
    image = np.full((70, 80, 3), 25, np.uint8)
    # True green leaf body (16:48, 16:48)
    leaf = np.zeros((70, 80), bool)
    leaf[16:48, 16:48] = True
    # Enclosed dark pinhole inside leaf
    pinhole = np.zeros((70, 80), bool)
    pinhole[28:31, 28:31] = True
    leaf[pinhole] = False
    image[leaf] = (65, 130, 55)
    # Yellowish-green serration tips sticking out 4 px on top and right
    top_tooth = np.zeros((70, 80), bool)
    top_tooth[12:16, 30:33] = True
    right_tooth = np.zeros((70, 80), bool)
    right_tooth[30:33, 48:52] = True
    image[top_tooth | right_tooth] = (105, 135, 70)
    # Adjacent white paper tag right against the bottom edge — must not be annexed
    tag = np.zeros((70, 80), bool)
    tag[48:52, 24:36] = True
    image[tag] = (240, 240, 240)
    # Disconnected green speck across a 2-px dark gap — must not be jumped to
    speck = np.zeros((70, 80), bool)
    speck[20:22, 50:52] = True
    image[speck] = (65, 130, 55)

    # Under-segmented initial mask misses 1-px rim and both 4-px teeth
    initial = np.zeros((70, 80), bool)
    initial[17:47, 17:47] = True
    initial[pinhole] = False

    grown = grow_edge(image, initial, radius=5)
    assert grown[leaf].all()
    assert grown[top_tooth].all() and grown[right_tooth].all()
    assert not grown[pinhole].any()
    assert not grown[tag].any()
    assert not grown[speck].any()
    # Dark valleys outside the true leaf + teeth remain untouched
    true_foreground = leaf | top_tooth | right_tooth
    assert not (grown & ~true_foreground).any()


def test_snap_edge_respects_other_objects_and_raises_when_clean():
    image = np.full((50, 70, 3), 20, np.uint8)
    image[10:35, 10:30] = (60, 128, 52)
    image[10:35, 31:55] = (60, 128, 52)  # separated by a 1-px dark seam, or even touching if claimed

    m0 = np.zeros((50, 70), bool)
    m0[12:33, 12:28] = True
    m1 = np.zeros((50, 70), bool)
    m1[12:33, 33:53] = True
    state = state_with(m0, m1)

    one = snap_edge(state, image, object_id='o0', radius=4)
    g0 = decode_mask(one['objects'][0]['mask'])
    g1 = decode_mask(one['objects'][1]['mask'])
    assert g0[10:35, 10:30].all() and g0.sum() == 25 * 20
    assert (g1 == m1).all()
    assert one['status'] == 'in progress'

    with pytest.raises(ValueError, match="No bordering pixels match this object's edge color"):
        snap_edge(one, image, object_id='o0', radius=4)

    both = snap_edge(state, image, radius=4)
    b0, b1 = (decode_mask(o['mask']) for o in both['objects'])
    assert b0[10:35, 10:30].all() and b1[10:35, 31:55].all()
    assert not (b0 & b1).any()


def test_threshold_border_adds_connected_teeth_and_respects_reach_holes_and_other_objects():
    image = np.full((60, 80, 3), 20, np.uint8)
    # Serrated green leaf on dark background, with an enclosed pinhole and several disconnected teeth around rim
    leaf = np.zeros((60, 80), bool)
    leaf[12:44, 12:44] = True
    leaf[8:12, 26:29] = True      # top tooth (4 px out)
    leaf[26:29, 44:48] = True     # right tooth (4 px out)
    leaf[44:48, 26:29] = True     # bottom tooth (4 px out)
    pinhole = np.zeros((60, 80), bool)
    pinhole[25:28, 25:28] = True
    leaf[pinhole] = False
    image[leaf] = (60, 130, 50)

    # Floating green speck separated by dark background (must not be added)
    image[14:17, 50:53] = (60, 130, 50)
    # Long green stem extending 20 px right from row 38..40 (clamped by reach=6)
    image[38:40, 44:64] = (60, 130, 50)

    # SAM 3 style initial mask misses 1-px border and all teeth
    sam_mask = np.zeros((60, 80), bool)
    sam_mask[13:43, 13:43] = True
    sam_mask[pinhole] = False

    grown = threshold_border(image, sam_mask, cutoff=135, darker=False, reach=6, channel='excess_green')
    assert grown[leaf].all()
    assert not grown[pinhole].any()
    assert not grown[14:17, 50:53].any()
    # Stem grows up to reach=6 from sam_mask's x=42 edge (x <= 48), not all the way to x=63
    assert grown[38:40, 44:49].all() and not grown[38:40, 55:64].any()

    # State-level helper preserves object ID, excludes other objects, and supports zoom boxes
    other_mask = np.zeros((60, 80), bool)
    other_mask[38:40, 44:49] = True
    state = state_with(sam_mask, other_mask)
    updated = add_threshold_border(state, image, 'o0', cutoff=135, darker=False, reach=6, channel='excess_green')
    u0 = decode_mask(updated['objects'][0]['mask'])
    assert u0[leaf].all() and not (u0 & other_mask).any()
    assert updated['status'] == 'in progress'

    with pytest.raises(ValueError, match='No highlighted threshold pixels border'):
        add_threshold_border(updated, image, 'o0', cutoff=240, darker=False, reach=6, channel='excess_green')


def test_edge_snap_field_is_monotonic_and_rle_matches_browser_bytes():
    image = np.full((60, 80, 3), 20, np.uint8)
    # Leaf body + bright green inner tooth + fainter outer tip
    body = np.zeros((60, 80), bool)
    body[15:45, 15:45] = True
    near_tooth = np.zeros((60, 80), bool)
    near_tooth[28:32, 45:48] = True
    faint_tip = np.zeros((60, 80), bool)
    faint_tip[29:31, 48:51] = True
    image[body | near_tooth] = (65, 130, 55)
    image[faint_tip] = (50, 75, 42)  # darker anti-aliased tip

    initial = np.zeros((60, 80), bool)
    initial[16:44, 16:44] = True

    bx, by, cost_u8 = edge_snap_field(image, initial, max_reach=12)
    # Lossless RLE round-trip matches every byte (including >65535 run chunking)
    np.testing.assert_array_equal(decode_rle_bytes(encode_rle_bytes(cost_u8), *cost_u8.shape), cost_u8)
    big = np.full((300, 300), 7, np.uint8)
    np.testing.assert_array_equal(decode_rle_bytes(encode_rle_bytes(big), 300, 300), big)

    # Level 0 is the exact initial mask; increasing slider values strictly grow outward
    m0 = snap_from_field(initial.shape, (bx, by), cost_u8, 0)
    m25 = snap_from_field(initial.shape, (bx, by), cost_u8, 25)
    m55 = snap_from_field(initial.shape, (bx, by), cost_u8, 55)
    m80 = snap_from_field(initial.shape, (bx, by), cost_u8, 80)
    np.testing.assert_array_equal(m0, initial)
    assert (m0 <= m25).all() and (m25 <= m55).all() and (m55 <= m80).all()
    assert m25[near_tooth].all() and not m25[faint_tip].all()
    assert m80[faint_tip].all()
    assert not m80[0:10, 0:10].any()


def test_box_zoom_object_uses_full_image_context_and_clips_to_zoom():
    from regionlab.vision import box_zoom_object
    image = np.full((80, 100, 3), 240, np.uint8)
    image[25:55, 30:70] = (30, 80, 35)
    mask = box_zoom_object(image, [28, 23, 72, 57])
    assert mask.shape == (80, 100)
    assert mask[30:50, 35:65].all()
    assert not mask[:23, :].any() and not mask[57:, :].any()
    assert not mask[:, :28].any() and not mask[:, 72:].any()


def test_object_zoom_box_prefers_recorded_zoom_and_falls_back_to_padded_bbox():
    from regionlab.vision import apply_mask, object_zoom_box
    mask = np.zeros((100, 120), bool)
    mask[30:50, 40:60] = True
    state = {'width': 120, 'height': 100, 'objects': [], 'status': 'unstarted', 'negative': False}
    state = apply_mask(state, mask, 1, zoom_box=[10, 12, 90, 88])
    obj = state['objects'][0]
    assert obj['zoom_box'] == [10, 12, 90, 88]
    assert object_zoom_box(state, obj) == [10, 12, 90, 88]

    # Without a recorded zoom_box (e.g. annotated on full view or after Rotate/Flip/Crop), fall back to padded bbox.
    obj_no_box = {k: v for k, v in obj.items() if k != 'zoom_box'}
    assert object_zoom_box(state, obj_no_box) == [24, 14, 76, 66]
