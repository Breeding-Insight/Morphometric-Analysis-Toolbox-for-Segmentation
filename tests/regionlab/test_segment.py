import cv2
import numpy as np
import pytest
from PIL import Image
from regionlab import segment, vision
from regionlab.project import Project


def scene():
    """Dark objects on paper: one with a hole, one square, one on the edge, and a speck."""
    rng = np.random.default_rng(1)
    image = np.full((120, 160, 3), 225, np.uint8)
    cv2.circle(image, (40, 40), 20, (40, 90, 40), -1)
    cv2.circle(image, (40, 40), 6, (225, 225, 225), -1)
    cv2.rectangle(image, (90, 20), (130, 60), (60, 60, 60), -1)
    cv2.rectangle(image, (0, 90), (30, 119), (50, 50, 50), -1)
    cv2.circle(image, (120, 100), 3, (40, 40, 40), -1)
    return cv2.add(image, rng.integers(0, 20, image.shape, dtype=np.uint8))


def disk(shape, center, radius):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return np.hypot(xx - center[0], yy - center[1]) <= radius


@pytest.mark.parametrize('settings', [
    {}, {'largest_only': True}, {'skip_edges': False, 'min_area': 1}, {'cutoff': 100},
    {'darker': False, 'cutoff': 150, 'skip_edges': False}, {'fill_holes': True}, {'fill_hole_percent': 5},
    {'channel': 'excess_green', 'darker': False, 'cutoff': 140, 'min_area': 50},
    {'channel': 'excess_green', 'darker': False, 'fill_hole_percent': 50}])
def test_app_settings_keep_the_same_objects_as_label_automatically(settings):
    image = scene()
    s = segment.check(settings)
    cutoff = vision.otsu(image, s['channel']) if s['cutoff'] == 'otsu' else s['cutoff']
    expected = vision.regions(image, cutoff, s['darker'], s['min_area'], s['largest_only'], s['skip_edges'],
                              s['channel'])
    if s['fill_holes'] or s['fill_hole_percent']:
        expected = [vision.fill_holes(m, 100 if s['fill_holes'] else s['fill_hole_percent']) for m in expected]
    result = segment.segment(image, settings)
    assert result.cutoff == cutoff
    found = list(result.full_masks())
    assert len(found) == len(expected) > 0
    assert all((a == b).all() for a, b in zip(found, expected))
    assert segment.app_settings(settings)[0] is not None


def test_holes_are_kept_unless_a_fill_setting_asks():
    image = np.full((100, 100, 3), 230, np.uint8)
    image[disk((100, 100), (50, 50), 35)] = 40
    image[disk((100, 100), (35, 50), 10)] = 230  # large hole
    image[disk((100, 100), (68, 50), 3)] = 230   # small hole
    big, small = disk((100, 100), (35, 50), 10).sum(), disk((100, 100), (68, 50), 3).sum()

    kept = segment.segment(image, {}).objects[0]
    assert kept['holes'] == 2 and kept['hole_area'] == big + small and kept['filled'] == 0
    some = segment.segment(image, {'fill_small_holes': 100}).objects[0]
    assert some['holes'] == 1 and some['hole_area'] == big and some['filled'] == small
    every = segment.segment(image, {'fill_holes': True}).objects[0]
    assert every['holes'] == 0 and every['area'] == kept['area'] + big + small
    outline = disk((100, 100), (50, 50), 35).sum()  # the object plus its holes
    share = segment.segment(image, {'fill_hole_percent': 2}).objects[0]  # small is 0.7%, big 8%
    assert share['filled'] == small and share['holes'] == 1
    row = segment.segment(image, {}).table()[0]
    assert row['largest_hole_percent'] == pytest.approx(100 * big / outline, abs=1e-3)
    assert row['hole_percent'] == pytest.approx(100 * (big + small) / outline, abs=1e-3)


def test_filling_never_takes_another_objects_pixels():
    image = np.full((120, 120, 3), 230, np.uint8)
    image[disk((120, 120), (60, 60), 50)] = 40
    image[disk((120, 120), (60, 60), 30)] = 230
    inner = disk((120, 120), (60, 60), 15)
    image[inner] = 40
    outer, middle = segment.segment(image, {'fill_holes': True, 'min_area': 100}).full_masks()
    assert (middle == inner).all()
    assert not (outer & middle).any()
    assert (outer | middle).sum() == disk((120, 120), (60, 60), 50).sum()


def test_preview_settings_are_in_full_resolution_pixels():
    image = np.full((400, 400, 3), 230, np.uint8)
    image[100:124, 100:125] = 40   # 600 px at full resolution
    image[200:300, 200:300] = 40   # 10,000 px
    preview, scale = segment.shrink(image, 100)
    assert preview.shape[:2] == (100, 100) and scale == 0.25
    assert len(segment.segment(preview, {'min_area': 500}, scale).objects) == 2
    result = segment.segment(preview, {'min_area': 700}, scale)
    assert len(result.objects) == 1 and result.counts()['small'] == 1
    assert result.table()[0]['area_px'] == pytest.approx(10_000, rel=0.05)
    with pytest.raises(ValueError, match='full-resolution'):
        next(result.full_masks())
    assert 'open_radius' in segment.segment(preview, {'open_radius': 1}, scale).notes[0]


def test_greenness_separates_a_leaf_from_ink_and_markers():
    image = np.full((100, 140, 3), 235, np.uint8)
    image[disk((100, 140), (70, 50), 20)] = (70, 140, 50)   # leaf
    image[10:13, 10:130] = 20                               # printed line
    image[disk((100, 140), (120, 80), 8)] = (200, 40, 40)   # red marker
    gray = segment.segment(image, {'min_area': 50})
    green = segment.segment(image, {'channel': 'excess_green', 'darker': False, 'min_area': 50})
    assert len(gray.objects) == 3
    assert len(green.objects) == 1 and green.objects[0]['area'] == disk((100, 140), (70, 50), 20).sum()
    neutral = np.full((2, 2, 3), 100, np.uint8)
    assert (segment.channel(neutral, 'excess_green') == 127).all()
    assert (segment.channel(neutral, 'saturation') == 0).all()
    assert (segment.channel(neutral, 'lab_a') == 128).all()
    assert segment.app_settings({'channel': 'excess_green'})[0] is None  # the app picks greener objects only
    app, _ = segment.app_settings({'channel': 'excess_green', 'darker': False, 'fill_hole_percent': 5})
    assert app['Threshold on'] == 'Greenness' and app['Flash fill holes'] == 'on, holes up to 5% of the object'


def test_roi_limits_the_search_and_its_edge_counts_as_an_edge():
    image = np.full((100, 100, 3), 230, np.uint8)
    image[20:40, 20:40] = 40    # inside
    image[20:40, 70:90] = 40    # outside
    image[60:80, 45:65] = 40    # cut by the roi edge at x = 50
    result = segment.segment(image, {'roi': (10, 10, 40, 80), 'min_area': 10})
    assert [(o['x'], o['y']) for o in result.objects] == [(20, 20)]
    assert result.counts()['edge'] == 1


def test_check_names_bad_settings():
    for bad, message in [({'min_aera': 5}, 'Unknown setting min_aera'), ({'cutoff': 'auto'}, 'cutoff'),
                         ({'cutoff': 300}, 'cutoff'), ({'darker': 'yes'}, 'darker'), ({'blur_sigma': -1}, 'blur'),
                         ({'roi': (0, 0, 0, 5)}, 'roi'), ({'channel': 'green'}, 'channel'),
                         ({'fill_hole_percent': 101}, 'fill_hole_percent')]:
        with pytest.raises(ValueError, match=message):
            segment.check(bad)
    assert segment.check({'roi': [1, 2, 3, 4], 'cutoff': np.int64(120)}) == {
        **segment.DEFAULTS, 'roi': (1, 2, 3, 4), 'cutoff': 120}


@pytest.mark.parametrize('suffix', ['.jpg', '.tif'])
def test_load_matches_the_working_image_import_stores(tmp_path, suffix):
    rng = np.random.default_rng(2)
    pixels = rng.integers(0, 256, (30, 50, 3), dtype=np.uint8)
    path = tmp_path / f'rotated{suffix}'
    exif = Image.Exif()
    exif[0x0112] = 6
    if suffix == '.jpg':
        Image.fromarray(pixels).save(path, exif=exif, quality=95)
    else:
        Image.fromarray(pixels).save(path, tiffinfo={0x0112: 6})
    project = Project(tmp_path / 'project', create=True)
    project.import_image(path.name, path.read_bytes())
    state = project.images()[0]['state']
    loaded = segment.load(path)
    assert loaded.shape == (50, 30, 3) and (loaded == project.array(state)).all()
    info = segment.describe(path)
    assert (info['width'], info['height'], info['problem']) == (state['width'], state['height'], None)
    preview, scale = segment.load_preview(path, 25)
    assert preview.shape[:2] == (25, 15) and scale == 0.5


def test_high_bit_depth_is_reported_not_converted(tmp_path):
    path = tmp_path / 'deep.png'
    Image.fromarray(np.zeros((10, 10), np.uint16)).save(path)
    assert 'high-bit-depth' in segment.describe(path)['problem']
    with pytest.raises(ValueError, match='high-bit-depth'):
        segment.load(path)


def test_draw_and_zoom_leave_the_image_unchanged():
    image = scene()
    before = image.copy()
    result = segment.segment(image, {'min_area': 10})
    drawn = segment.draw(image, result)
    assert drawn.shape == image.shape and drawn.dtype == np.uint8 and (image == before).all()
    assert (drawn != image).any()
    for _, box in segment.zoom_boxes(result, size=50):
        assert segment.draw(image, result, box).shape == (50, 50, 3)
    with pytest.raises(ValueError, match='sizes differ'):
        segment.draw(image[:10], result)


def test_zoom_starts_with_the_tips_of_the_largest_object():
    image = np.full((200, 300, 3), 230, np.uint8)
    image[10:190, 90:110] = 40    # a cross: four tips
    image[90:110, 10:190] = 40
    image[90:110, 240:260] = 40   # a smaller square
    result = segment.segment(image, {'min_area': 10})
    cross, square = (o['id'] for o in result.objects)
    boxes = segment.zoom_boxes(result, count=5, size=20)
    assert [number for number, _ in boxes] == [cross] * 4 + [square]
    assert len({box for _, box in boxes}) == 5


def test_settings_file_round_trip(tmp_path):
    settings = {'channel': 'lab_a', 'roi': (5, 5, 50, 50), 'min_area': 2000}
    path = segment.save_settings(tmp_path / 'leaf.json', settings, images=[tmp_path / 'a.tif'], notes='bench')
    assert segment.load_settings(path) == segment.check(settings)
    assert '"tested_on": [\n    "a.tif"' in path.read_text()
