import io
import sys
from base64 import b64decode
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest
from regionlab.app import folder_picker
from regionlab.project import Project, decode_mask, encode_mask
from regionlab.vision import apply_mask

APP = Path(__file__).parents[2] / 'src/regionlab/app/streamlit_app.py'


@pytest.fixture(autouse=True)
def fresh_canvas(monkeypatch):
    # Each AppTest owns a new runtime; register the inline component in that runtime.
    monkeypatch.delitem(sys.modules, 'regionlab.canvas', raising=False)


def image_bytes(width=40, height=32, value=0, array=None):
    output = io.BytesIO()
    Image.fromarray(np.full((height, width, 3), value, dtype='uint8') if array is None else array).save(
        output, format='PNG')
    return output.getvalue()


def make_project(root, images=1):
    project = Project(root, create=True)
    for n in range(images):
        project.import_image(f'test{n}.png', image_bytes(value=n))
    return project


def label(project, index=0):
    item = project.images()[index]
    mask = np.zeros((item['state']['height'], item['state']['width']), bool)
    mask[4:12, 6:20] = True
    project.save(item['id'], apply_mask(item['state'], mask, 1), item['revision'])


def mark_empty(project, index):
    from regionlab.workflow import mark_no_objects
    item = project.images()[index]
    project.save(item['id'], mark_no_objects(item['state']), item['revision'])


def open_app(project, page=None):
    app = AppTest.from_file(str(APP))
    app.session_state['project_path'] = str(project.root)
    app.run(timeout=30)
    if page:
        app.switch_page(f'app_pages/{page}.py').run(timeout=30)
    assert not app.exception
    return app


def button(app, label):
    return next(b for b in app.button if b.label == label)


def canvas_history(monkeypatch, app, action, event_id=None):
    canvas = sys.modules['regionlab.canvas']
    pending = [{'id': event_id or f'hist_{action}', 'tool': 'History', 'action': action}]
    seen = []

    def show(*args, can_undo=False, can_redo=False, **kwargs):
        seen.append((can_undo, can_redo))
        return SimpleNamespace(operation=pending.pop() if pending else None)

    monkeypatch.setattr(canvas, 'show', show)
    app.run(timeout=30)
    return seen


def labels(app):
    return [b.label for b in app.button]


def start(projects_folder):
    app = AppTest.from_file(str(APP))
    app.session_state['projects_folder'] = str(projects_folder)
    app.run(timeout=30)
    assert not app.exception
    return app


def test_start_creates_project_and_overview_points_to_import(tmp_path):
    app = start(tmp_path)
    next(t for t in app.text_input if t.label == 'Project name').set_value('project')
    button(app, 'Create project').click().run(timeout=30)
    assert not app.exception
    assert (tmp_path / 'project' / 'project.sqlite3').is_file()
    assert 'Continue: Import images' in labels(app)
    # AppTest keeps the Start page's elements after its mid-run st.rerun(), so continue in a fresh session.
    app = open_app(Project(tmp_path / 'project'), 'classes')
    next(t for t in app.text_input if t.label == 'Class name').set_value('region')
    button(app, 'Add class').click().run(timeout=30)
    assert not app.exception
    assert [c['name'] for c in Project(tmp_path / 'project').classes()] == ['object', 'region']


def test_start_refuses_non_empty_folder(tmp_path):
    (tmp_path / 'photos').mkdir()
    (tmp_path / 'photos' / 'leaf.jpg').write_bytes(b'not touched')
    app = start(tmp_path)
    next(t for t in app.text_input if t.label == 'Project name').set_value('photos')
    button(app, 'Create project').click().run(timeout=30)
    assert any('not empty' in e.value for e in app.error)
    assert sorted(p.name for p in (tmp_path / 'photos').iterdir()) == ['leaf.jpg']


def test_start_lists_every_project_in_the_folder(tmp_path):
    make_project(tmp_path / 'blueberry')
    label(make_project(tmp_path / 'group' / 'seeds', images=2), 0)
    (tmp_path / 'notes').mkdir()
    app = start(tmp_path)
    text = ' '.join(m.value for m in app.markdown)
    assert '**blueberry**' in text and 'group/seeds' in text and '2 images · 0 approved' in text
    assert 'notes' not in text
    next(b for b in app.button if b.key == f"open_{tmp_path / 'group' / 'seeds'}").click().run(timeout=30)
    assert not app.exception
    assert app.session_state['project_path'] == str(tmp_path / 'group' / 'seeds')
    assert 'Continue: Annotate' in labels(app)


def test_start_folders_come_from_finder(tmp_path, monkeypatch):
    other = tmp_path / 'other'
    make_project(other / 'leaves')
    picks = [str(other), str(other / 'leaves')]
    monkeypatch.setattr(folder_picker, 'choose_folder', lambda title, start: picks.pop(0))
    app = start(tmp_path / 'empty')
    assert any('No projects in this folder yet' in i.value for i in app.info)
    button(app, 'Change folder').click().run(timeout=30)
    assert app.session_state['projects_folder'] == str(other.resolve())
    assert any('**leaves**' in m.value for m in app.markdown)
    button(app, 'Open a project from another folder').click().run(timeout=30)
    assert not app.exception
    assert app.session_state['project_path'] == str((other / 'leaves').resolve())


def test_typing_a_path_only_when_no_picker_opens(tmp_path, monkeypatch):
    make_project(tmp_path / 'typed' / 'leaves')

    def unavailable(title, start):
        raise folder_picker.FolderPickerError('No graphical folder picker could be opened')
    monkeypatch.setattr(folder_picker, 'choose_folder', unavailable)
    app = start(tmp_path / 'empty')
    assert not [t for t in app.text_input if t.label == 'Folder path']
    button(app, 'Change folder').click().run(timeout=30)
    assert any('Type the folder path instead' in w.value for w in app.warning)
    next(t for t in app.text_input if t.label == 'Folder path').set_value(str(tmp_path / 'typed')).run(timeout=30)
    assert any('**leaves**' in m.value for m in app.markdown)


def test_import_copies_a_folder_chosen_in_finder(tmp_path, monkeypatch):
    source = tmp_path / 'photos'
    source.mkdir()
    for n in range(2):
        (source / f'leaf{n}.png').write_bytes(image_bytes(value=n * 40))
    monkeypatch.setattr(folder_picker, 'choose_folder', lambda title, start: str(source))
    project = make_project(tmp_path / 'collection', images=0)
    app = open_app(project, 'import_images')
    app.segmented_control(key='import_source').set_value('Copy from a folder').run(timeout=30)
    button(app, 'Choose folder').click().run(timeout=30)
    assert any('2 image files found' in c.value for c in app.caption)
    button(app, 'Import images').click().run(timeout=30)
    assert not app.exception
    assert len(project.images()) == 2
    assert sorted(p.name for p in source.iterdir()) == ['leaf0.png', 'leaf1.png']


def test_every_page_renders_and_annotate_transforms(tmp_path, monkeypatch):
    project = make_project(tmp_path / 'collection')
    app = open_app(project)
    assert 'Continue: Annotate' in labels(app)
    for page in ['import_images', 'classes', 'review', 'export', 'overview', 'annotate']:
        app.switch_page(f'app_pages/{page}.py').run(timeout=30)
        assert not app.exception, page
    button(app, 'Rotate left').click().run(timeout=30)
    assert not app.exception
    assert project.images()[0]['state']['width'] == 32
    seen = canvas_history(monkeypatch, app, 'undo', 'undo_rot')
    assert seen[0] == (True, False) and seen[-1] == (False, True)
    assert project.images()[0]['state']['width'] == 40
    canvas_history(monkeypatch, app, 'redo', 'redo_rot')
    assert project.images()[0]['state']['width'] == 32


def test_empty_project_pages_point_to_import(tmp_path):
    project = make_project(tmp_path / 'empty', images=0)
    for page in ['annotate', 'review']:
        app = open_app(project, page)
        assert 'Import images' in labels(app)


def test_mark_no_objects_sends_image_to_review(tmp_path):
    project = make_project(tmp_path / 'collection')
    app = open_app(project, 'annotate')
    assert app.radio[0].options == ['To label', 'To review', 'All']
    button(app, 'Mark as no objects').click().run(timeout=30)
    assert not app.exception
    state = project.images()[0]['state']
    assert state['negative'] and state['status'] == 'in progress'


def test_review_approves_labeled_and_empty_images(tmp_path):
    project = make_project(tmp_path / 'collection', images=2)
    label(project, 0)
    mark_empty(project, 1)
    app = open_app(project, 'review')
    # Filter labels must not embed counts: label changes reset the browser's selection to None.
    assert app.segmented_control[0].options == ['To review', 'Needs fixes', 'Approved', 'Excluded',
                                                'Not started', 'All']
    assert 'Approve' in labels(app) and 'Approve as empty image' not in labels(app)
    button(app, 'Approve').click().run(timeout=30)
    assert not app.exception
    # The labeled image is approved; the empty one is next and can only be approved explicitly as empty.
    assert 'Approve as empty image' in labels(app) and 'Approve' not in labels(app)
    button(app, 'Approve as empty image').click().run(timeout=30)
    assert not app.exception
    first, second = (i['state'] for i in project.images())
    assert first['status'] == 'approved' and not first['negative']
    assert second['status'] == 'approved' and second['negative']


def test_review_needs_fixes_clears_negative(tmp_path):
    project = make_project(tmp_path / 'collection')
    mark_empty(project, 0)
    app = open_app(project, 'review')
    button(app, 'Needs fixes').click().run(timeout=30)
    assert not app.exception
    state = project.images()[0]['state']
    assert state['status'] == 'needs work' and not state['negative']


def test_export_requires_an_approved_image(tmp_path):
    project = make_project(tmp_path / 'collection')
    app = open_app(project, 'export')
    assert button(app, 'Create dataset release').disabled
    assert 'Go to Review' in labels(app)
    label(project, 0)
    item = project.images()[0]
    project.save(item['id'], {**item['state'], 'status': 'approved'}, item['revision'])
    app = open_app(project, 'export')
    assert not button(app, 'Create dataset release').disabled
    button(app, 'Create dataset release').click().run(timeout=30)
    assert not app.exception
    assert len(list((project.root / 'exports').glob('*.zip'))) == 1


def blobs_project(root):
    """A light image with a large and a small dark blob."""
    array = np.full((32, 40, 3), 230, np.uint8)
    array[4:16, 4:20] = 30
    array[22:26, 28:32] = 30
    project = Project(root, create=True)
    project.import_image('blobs.png', image_bytes(array=array))
    return project


def test_annotate_tool_groups_are_fixed_and_threshold_is_default(tmp_path):
    project = make_project(tmp_path / 'collection')
    app = AppTest.from_file(str(APP))
    app.session_state['project_path'] = str(project.root)
    app.session_state['tool'] = 'GrabCut'  # a tool name from an earlier version
    app.run(timeout=30)
    app.switch_page('app_pages/annotate.py').run(timeout=30)
    assert not app.exception
    assert app.segmented_control(key='tool_cv').options == ['Threshold', 'Color picker', 'SAM 3', 'Smart box']
    assert app.segmented_control(key='tool_draw').options == ['Polygon', 'Rectangle', 'Brush', 'Eraser']
    assert app.segmented_control(key='tool_touchup').options == ['Flash fill', 'Fine color', 'Clear dust', 'Snap edge']
    assert app.segmented_control(key='tool_cv').value == 'Threshold'
    assert app.segmented_control(key='threshold_side').options == ['Darker objects', 'Lighter objects']
    app.segmented_control(key='tool_draw').set_value('Brush').run(timeout=30)
    assert not app.exception
    # Draw and edit overlays on top of the active CV mode without leaving it.
    assert app.session_state['tool'] == 'Brush' and app.segmented_control(key='tool_cv').value == 'Threshold'
    assert any(s.label == 'Brush size (image pixels)' for s in app.slider)
    # Selecting a CV mode clears the Draw & edit overlay and returns directly to CV mode.
    app.segmented_control(key='tool_cv').set_value('Color picker').run(timeout=30)
    assert app.session_state['tool'] == 'Color picker' and app.segmented_control(key='tool_draw').value is None


def test_color_picker_previews_and_saves_connected_region_from_zoom(tmp_path, monkeypatch):
    project = Project(tmp_path / 'berries', create=True)
    array = np.full((24, 30, 3), (45, 54, 100), np.uint8)
    scar = np.zeros(array.shape[:2], dtype=bool)
    scar[8:14, 10:16] = True
    scar[10, 12] = False
    array[scar] = (37, 35, 45)
    array[12:14, 10:16] = (52, 43, 54)
    array[16, 18] = (37, 35, 45)
    project.import_image('berry.png', image_bytes(array=array))
    item = project.images()[0]
    app = open_app(project, 'annotate')
    canvas = sys.modules['regionlab.canvas']
    pending = []
    previews = []

    def show(*args, color_pick=None, **kwargs):
        if color_pick:
            previews.append(color_pick['preview'])
        return SimpleNamespace(operation=pending.pop() if pending else None)

    monkeypatch.setattr(canvas, 'show', show)
    app.session_state['zoom_regions'] = {str(project.root) + item['id']: [5, 4, 22, 20]}
    app.segmented_control(key='tool_cv').set_value('Color picker').run(timeout=30)
    assert button(app, 'Add object').disabled
    scope = app.session_state['color_pick']['scope']
    pending.append({'id': 'scar', 'tool': 'Color picker', 'points': [[5, 4]], 'scope': scope})
    app.run(timeout=30)
    pending.append({'id': 'skin', 'tool': 'Color picker', 'points': [[3, 3]], 'scope': scope, 'add': True})
    app.run(timeout=30)
    app.slider(key='color_tolerance').set_value(100).run(timeout=30)
    assert not app.exception
    assert project.images()[0]['revision'] == item['revision']
    preview = previews[-1]
    assert (preview['x'], preview['y']) == (5, 4)
    rgba = np.asarray(Image.open(io.BytesIO(b64decode(preview['url'].split(',', 1)[1]))))
    np.testing.assert_array_equal(rgba[:, :, 3] > 0, scar[8:14, 10:16])
    button(app, 'Add object').click().run(timeout=30)
    assert not app.exception
    saved = project.images()[0]
    assert saved['revision'] != item['revision']
    [obj] = saved['state']['objects']
    np.testing.assert_array_equal(decode_mask(obj['mask']), scar)
    assert button(app, 'Add object').disabled


def test_label_automatically_largest_region_like_mats(tmp_path):
    project = blobs_project(tmp_path / 'blobs')
    app = open_app(project, 'annotate')
    app.number_input(key='auto_min').set_value(1)
    app.segmented_control(key='auto_regions').set_value('Largest only').run(timeout=30)
    button(app, 'Add regions').click().run(timeout=30)
    assert not app.exception
    objects = project.images()[0]['state']['objects']
    assert len(objects) == 1
    mask = decode_mask(objects[0]['mask'])
    assert mask.sum() == 12 * 16 and mask[4:16, 4:20].all()
    # The new object is selected, so Brush and Eraser edit it.
    assert next(b for b in app.button if b.key == f"object_{objects[0]['id']}").proto.type == 'primary'


def test_flash_fill_and_undo(tmp_path, monkeypatch):
    project = make_project(tmp_path / 'collection')
    item = project.images()[0]
    ring = np.zeros((32, 40), bool)
    ring[5:20, 5:20] = True
    ring[9:15, 9:15] = False
    state = {**item['state'], 'objects': [{'id': 'ring', 'class_id': 1, 'mask': encode_mask(ring)}],
             'status': 'in progress'}
    project.save(item['id'], state, item['revision'])
    app = open_app(project, 'annotate')
    assert 'Flash fill all objects' not in labels(app)
    canvas = sys.modules['regionlab.canvas']
    pending = []
    monkeypatch.setattr(canvas, 'show', lambda *a, **k: SimpleNamespace(operation=pending.pop() if pending else None))
    app.segmented_control(key='tool_touchup').set_value('Flash fill').run(timeout=30)
    pending.append({'id': 'ff1', 'tool': 'Flash fill', 'points': [[7, 7]]})
    app.run(timeout=30)
    assert not app.exception
    assert decode_mask(project.images()[0]['state']['objects'][0]['mask'])[9:15, 9:15].all()
    pending.append({'id': 'ff_undo', 'tool': 'History', 'action': 'undo'})
    app.run(timeout=30)
    assert not decode_mask(project.images()[0]['state']['objects'][0]['mask'])[9:15, 9:15].any()


def test_flash_fill_selected_object_button(tmp_path):
    project = make_project(tmp_path / 'collection')
    item = project.images()[0]
    ring1 = np.zeros((32, 40), bool)
    ring1[5:20, 5:18] = True
    ring1[9:15, 9:14] = False
    ring2 = np.zeros((32, 40), bool)
    ring2[5:20, 22:35] = True
    ring2[9:15, 26:31] = False
    state = {**item['state'], 'objects': [
        {'id': 'ring1', 'class_id': 1, 'mask': encode_mask(ring1)},
        {'id': 'ring2', 'class_id': 1, 'mask': encode_mask(ring2)},
    ], 'status': 'in progress'}
    project.save(item['id'], state, item['revision'])
    app = open_app(project, 'annotate')
    app.segmented_control(key='tool_touchup').set_value('Flash fill').run(timeout=30)
    # Disabled until an object is selected.
    assert button(app, 'Fill selected object').disabled
    # Select ring1 and click Fill selected object.
    next(b for b in app.button if b.key == 'object_ring1').click().run(timeout=30)
    assert not button(app, 'Fill selected object').disabled
    button(app, 'Fill selected object').click().run(timeout=30)
    assert not app.exception
    saved = {o['id']: decode_mask(o['mask']) for o in project.images()[0]['state']['objects']}
    assert saved['ring1'][9:15, 9:14].all()
    assert not saved['ring2'][9:15, 26:31].any()


def test_object_rows_select_and_delete(tmp_path):
    project = make_project(tmp_path / 'collection')
    label(project, 0)
    app = open_app(project, 'annotate')
    object_id = project.images()[0]['state']['objects'][0]['id']
    row = next(b for b in app.button if b.key == f'object_{object_id}')
    assert row.proto.type == 'secondary' and 'Delete' not in labels(app)
    row.click().run(timeout=30)
    assert 'Delete' in labels(app)
    button(app, 'Delete').click().run(timeout=30)
    assert not app.exception
    assert project.images()[0]['state']['objects'] == []
    assert 'Delete' not in labels(app)


def test_import_shrinks_large_images_with_the_project_limit(tmp_path, monkeypatch):
    source = tmp_path / 'scans'
    source.mkdir()
    gradient = np.tile(np.linspace(0, 255, 1250).astype(np.uint8), (1000, 1))
    (source / 'scan.png').write_bytes(image_bytes(array=np.dstack([gradient] * 3)))
    monkeypatch.setattr(folder_picker, 'choose_folder', lambda title, start: str(source))
    project = make_project(tmp_path / 'collection', images=0)
    app = open_app(project, 'import_images')
    app.number_input(key=f'max_megapixels_{project.root}').set_value(1).run(timeout=30)
    assert project.max_megapixels() == 1
    app.segmented_control(key='import_source').set_value('Copy from a folder').run(timeout=30)
    button(app, 'Choose folder').click().run(timeout=30)
    button(app, 'Import images').click().run(timeout=30)
    assert not app.exception
    state = project.images()[0]['state']
    assert state['scale'] < 1 and (state['source_width'], state['source_height']) == (1250, 1000)
    assert state['width'] * state['height'] <= 1_000_000
    assert any('Shrank 1 large image' in i.value for i in app.info)


def test_annotate_saves_label_automatically_for_a_full_resolution_run(tmp_path):
    from regionlab import segment
    project = Project(tmp_path / 'collection', create=True)
    project.set_max_megapixels(0.0005)  # the 40 x 32 test image gets a working copy at 62.5% scale
    project.import_image('test.png', image_bytes())
    app = open_app(project, 'annotate')
    assert any('Working copy at' in c.value and '40 × 32 original' in c.value for c in app.caption)
    app.number_input(key='auto_min').set_value(100)
    button(app, 'Save for full-resolution run').click().run(timeout=30)
    assert not app.exception
    [saved] = (project.root / 'settings').glob('label_automatically_*.json')
    assert segment.load_settings(saved) == segment.check({
        'channel': 'gray', 'darker': True, 'cutoff': 'otsu', 'min_area': 256,  # 100 / 0.625², in full-size pixels
        'skip_edges': True, 'largest_only': False, 'fill_holes': False})
    assert any('regionlab segment' in c.value for c in app.code)


def leaf_project(root):
    """A green leaf with a pinhole and a large hole, and a dark gray blob, on white paper."""
    yy, xx = np.ogrid[:70, :90]
    disk = lambda x, y, r: np.hypot(xx - x, yy - y) <= r
    array = np.full((70, 90, 3), 235, np.uint8)
    leaf = disk(30, 35, 25) & ~disk(20, 35, 1) & ~disk(36, 35, 6)
    array[leaf] = (60, 130, 50)
    array[25:45, 65:80] = 50
    project = Project(root, create=True)
    project.import_image('leaf.png', image_bytes(array=array))
    return project, leaf


def test_greenness_threshold_picks_only_green_objects_and_saves_its_settings(tmp_path, monkeypatch):
    from regionlab import segment
    project, leaf = leaf_project(tmp_path / 'leaves')
    app = open_app(project, 'annotate')
    canvas = sys.modules['regionlab.canvas']
    assert 'data-measure-btn' in canvas.JS
    pending = [{'id': 'to_green', 'tool': 'History', 'action': 'measure', 'measure': 'Greenness'}]
    monkeypatch.setattr(canvas, 'show', lambda *a, **k: SimpleNamespace(operation=pending.pop() if pending else None))
    app.run(timeout=30)
    assert not app.exception and not [s for s in app.segmented_control if s.key == 'threshold_side']
    app.number_input(key='auto_min').set_value(1).run(timeout=30)
    button(app, 'Add regions').click().run(timeout=30)
    assert not app.exception
    objects = project.images()[0]['state']['objects']
    assert len(objects) == 1 and (decode_mask(objects[0]['mask']) == leaf).all()  # not the gray blob; holes kept
    assert any('2 holes, largest' in b.label for b in app.button)
    button(app, 'Save for full-resolution run').click().run(timeout=30)
    [saved] = (project.root / 'settings').glob('*.json')
    settings = segment.load_settings(saved)
    assert (settings['channel'], settings['darker'], settings['fill_hole_percent']) == ('excess_green', False, 0)


def test_flash_fill_size_limit_fills_pinholes_and_keeps_large_holes(tmp_path, monkeypatch):
    project, leaf = leaf_project(tmp_path / 'leaves')
    item = project.images()[0]
    project.save(item['id'], apply_mask(item['state'], leaf, 1), item['revision'])
    app = open_app(project, 'annotate')
    canvas = sys.modules['regionlab.canvas']
    pending = []
    monkeypatch.setattr(canvas, 'show', lambda *a, **k: SimpleNamespace(operation=pending.pop() if pending else None))
    app.segmented_control(key='tool_touchup').set_value('Flash fill').run(timeout=30)
    app.slider(key='flash_limit').set_value(1.0).run(timeout=30)
    pending.append({'id': 'ff_limit', 'tool': 'Flash fill', 'points': [[30, 20]]})
    app.run(timeout=30)
    assert not app.exception
    mask = decode_mask(project.images()[0]['state']['objects'][0]['mask'])
    yy, xx = np.ogrid[:70, :90]
    assert mask[np.hypot(xx - 20, yy - 35) <= 1].all()      # the pinhole (0.3%) is filled
    assert not mask[np.hypot(xx - 36, yy - 35) <= 6].any()  # the large hole (6%) is kept


def test_import_page_lists_images_to_manage(tmp_path):
    project = make_project(tmp_path / 'collection', images=2)
    label(project, 0)
    app = AppTest.from_file(str(APP))
    app.session_state['project_path'] = str(project.root)
    app.session_state['manage_images'] = True  # the Manage images expander is open
    app.run(timeout=30)
    app.switch_page('app_pages/import_images.py').run(timeout=30)
    assert not app.exception
    table = app.dataframe[0].value
    assert list(table['Image']) == ['test0.png', 'test1.png'] and list(table['Objects']) == [1, 0]
    assert list(table['Status']) == ['To review', 'Not started'] and not table['In a release'].any()
    assert app.button(key='manage_delete').disabled


def test_annotate_zoom_region_and_sam3_tool_ui(tmp_path, monkeypatch):
    project = blobs_project(tmp_path / 'blobs')
    item = project.images()[0]
    app = open_app(project, 'annotate')
    # Selecting SAM 3 renders its local checkpoint controls without importing torch.
    app.segmented_control(key='tool_cv').set_value('SAM 3').run(timeout=30)
    assert not app.exception
    assert any('SAM 3' in c.value for c in app.caption)
    # Toggling Zoom region mode from the canvas action bar shows the cancel control.
    assert 'Zoom region' not in labels(app)
    canvas_history(monkeypatch, app, 'zoom', 'zoom_on')
    assert not app.exception and 'Cancel zoom' in labels(app)
    button(app, 'Cancel zoom').click().run(timeout=30)
    assert not app.exception and 'Cancel zoom' not in labels(app)
    # With an active zoom region around the second dark blob (y:22..26, x:28..32),
    # Label automatically runs on the zoomed slice and saves in full-image coordinates.
    app.segmented_control(key='tool_cv').set_value('Threshold').run(timeout=30)
    history_key = str(project.root) + item['id']
    app.session_state['zoom_regions'] = {history_key: [20, 18, 40, 32]}
    app.run(timeout=30)
    assert not app.exception
    assert 'Return to full image' in labels(app) and 'New zoom region' in labels(app)
    app.number_input(key='auto_min').set_value(1).run(timeout=30)
    button(app, 'Add regions').click().run(timeout=30)
    assert not app.exception
    objects = project.images()[0]['state']['objects']
    assert len(objects) == 1
    mask = decode_mask(objects[0]['mask'])
    assert mask.shape == (32, 40) and mask.sum() == 16 and mask[22:26, 28:32].all()
    assert not mask[4:16, 4:20].any()  # outside the zoom region was untouched
    button(app, 'Return to full image').click().run(timeout=30)
    assert not app.exception and 'Return to full image' not in labels(app)
    # Pressing Escape inside a zoom region also exits back to full image.
    app.session_state['zoom_regions'] = {history_key: [20, 18, 40, 32]}
    canvas_history(monkeypatch, app, 'exit_zoom', 'esc_exit_zoom')
    assert not app.exception and history_key not in app.session_state['zoom_regions']


def test_sam3_points_refine_a_preview_before_saving(tmp_path, monkeypatch):
    from regionlab import assist
    project = make_project(tmp_path / 'leaves')
    label(project)  # an existing object at rows 4..11, columns 6..19
    item = project.images()[0]
    weights = tmp_path / 'sam3'
    weights.mkdir()
    (weights / 'config.json').write_text('{}')
    (weights / 'model.safetensors').write_bytes(b'weights')

    class FakeSam:
        """Rows 8..19, columns 10..29, cut off at the first exclude point's column."""
        def predict_prompt(self, image, prompt, cache_key=None):
            mask = np.zeros(image.shape[:2], bool)
            mask[8:20, 10:30] = True
            for x, _, include in prompt['points']:
                if not include:
                    mask[:, x:] = False
            return mask

    monkeypatch.setattr(assist, 'Sam3Predictor', lambda checkpoint, native_side=None: FakeSam())
    app = open_app(project, 'annotate')
    app.session_state['sam3_checkpoint'] = str(weights)
    canvas = sys.modules['regionlab.canvas']
    pending, drawn = [], []

    def show(*args, sam=None, **kwargs):
        drawn.append(sam)
        return SimpleNamespace(operation=pending.pop() if pending else None)

    def send(op_id, points=(), **extra):
        scope = app.session_state['sam_prompt']['scope']
        pending.append({'id': op_id, 'tool': 'SAM 3', 'points': [list(p) for p in points], 'scope': scope, **extra})
        app.run(timeout=30)
        assert not app.exception

    def points():
        return app.session_state['sam_prompt']['points']

    def objects():
        return project.images()[0]['state']['objects']

    monkeypatch.setattr(canvas, 'show', show)
    app.segmented_control(key='tool_cv').set_value('SAM 3').run(timeout=30)
    assert button(app, 'Add object').disabled and drawn[-1]['points'] == []

    # A click from an older view or revision is ignored, and the first point must include the object.
    pending.append({'id': 'stale', 'tool': 'SAM 3', 'points': [[15, 15]], 'scope': ['old']})
    app.run(timeout=30)
    assert points() == []
    send('exclude-first', [(25, 15)], exclude=True)
    assert points() == [] and 'Click the object first' in app.error[0].value

    send('include', [(15, 15)])
    send('exclude', [(25, 15)], exclude=True)
    assert points() == [[15, 15, 1], [25, 15, 0]]
    assert drawn[-1]['points'] == points() and drawn[-1]['window'] is None
    assert (drawn[-1]['preview']['x'], drawn[-1]['preview']['y']) == (10, 8)
    assert project.images()[0]['revision'] == item['revision']  # nothing is saved until asked
    assert {'Add object', 'Undo point', 'Clear points'} <= set(labels(app))
    button(app, 'Undo point').click().run(timeout=30)
    assert points() == [[15, 15, 1]]
    send('exclude-again', [(25, 15)], exclude=True)

    # Enter saves a new object; pixels of the existing object stay with it.
    send('enter', action='new')
    first, second = objects()
    expected = np.zeros((32, 40), bool)
    expected[8:20, 10:25] = True
    expected[4:12, 6:20] = False
    np.testing.assert_array_equal(decode_mask(second['mask']), expected)
    assert points() == [] and app.session_state['active'][str(project.root) + item['id']] == second['id']

    # With the new object selected, cut columns 10..19 from it, then add the full preview back.
    send('cut-include', [(15, 15)])
    send('cut-exclude', [(20, 15)], exclude=True)
    button(app, 'Cut from selected').click().run(timeout=30)
    assert not app.exception
    expected[:, 10:20] = False
    np.testing.assert_array_equal(decode_mask(objects()[1]['mask']), expected)
    send('add-include', [(15, 15)])
    button(app, 'Add to selected').click().run(timeout=30)
    assert not app.exception
    expected[8:20, 10:30] = True
    expected[4:12, 6:20] = False
    np.testing.assert_array_equal(decode_mask(objects()[1]['mask']), expected)
    np.testing.assert_array_equal(decode_mask(objects()[0]['mask']), decode_mask(first['mask']))

    # Clear points discards the preview without saving.
    revision = project.images()[0]['revision']
    send('clear-include', [(15, 15)])
    button(app, 'Clear points').click().run(timeout=30)
    assert not app.exception and points() == [] and project.images()[0]['revision'] == revision


def test_delete_class_sends_affected_images_back_to_review(tmp_path):
    project = make_project(tmp_path, images=3)
    project.add_class('leaf', '#abcdef')
    label(project)
    mixed, excluded, untouched = project.images()
    mask = np.zeros((32, 40), bool)
    mask[16:24, 8:18] = True
    project.save(mixed['id'], apply_mask(mixed['state'], mask, 2), mixed['revision'])
    excluded_state = apply_mask(excluded['state'], mask, 2)
    excluded_state['status'] = 'excluded'
    project.save(excluded['id'], excluded_state, excluded['revision'])

    app = open_app(project, 'classes')
    next(s for s in app.selectbox if s.label == 'Class to delete').select(2).run()
    assert any('Objects to remove: 2. Images to send back to review: 2.' in warning.value
               for warning in app.warning)
    button(app, 'Delete class “leaf”').click().run()
    assert not app.exception
    assert [c['name'] for c in project.classes()] == ['object']
    first, second, third = project.images()
    assert first['state']['objects'] == mixed['state']['objects']
    assert second['state']['objects'] == []
    assert third == untouched

    review = open_app(project, 'review')
    assert 'Approve' in labels(review)
    button(review, 'Next').click().run()
    assert 'Approve as empty image' in labels(review)


def test_clear_dust_selected_all_objects_and_undo(tmp_path, monkeypatch):
    project = make_project(tmp_path / 'collection')
    item = project.images()[0]
    first = np.zeros((32, 40), bool)
    first[2:14, 2:14] = True      # 144 px
    first[28:30, 2:4] = True      # 4 px (~2.7%)
    second = np.zeros((32, 40), bool)
    second[2:14, 20:32] = True    # 144 px
    second[20:26, 20:26] = True   # 36 px (~19.6%)
    second[28:30, 36:38] = True   # 4 px (~2.2%)
    state = {**item['state'], 'status': 'in progress',
             'objects': [{'id': 'o1', 'class_id': 1, 'mask': encode_mask(first)},
                         {'id': 'o2', 'class_id': 1, 'mask': encode_mask(second)}]}
    project.save(item['id'], state, item['revision'])

    app = open_app(project, 'annotate')
    assert any('1 extra part' in b.label for b in app.button)
    assert any('2 extra parts' in b.label for b in app.button)

    # Select o1, open Clear dust controls in Row 2, clear only the selected object, then undo.
    next(b for b in app.button if b.key == 'object_o1').click().run(timeout=30)
    assert 'Clear selected object' not in labels(app)
    app.segmented_control(key='tool_touchup').set_value('Clear dust').run(timeout=30)
    button(app, 'Clear selected object').click().run(timeout=30)
    assert not app.exception
    objs = project.images()[0]['state']['objects']
    assert decode_mask(objs[0]['mask']).sum() == 144
    assert decode_mask(objs[1]['mask']).sum() == 184

    canvas_history(monkeypatch, app, 'undo', 'dust_undo')
    assert not app.exception
    assert decode_mask(project.images()[0]['state']['objects'][0]['mask']).sum() == 148

    # Clear all objects at default 5% removes specks from both while keeping o2's 36 px part.
    button(app, 'Clear all objects').click().run(timeout=30)
    assert not app.exception
    objs = project.images()[0]['state']['objects']
    assert decode_mask(objs[0]['mask']).sum() == 144
    assert decode_mask(objs[1]['mask']).sum() == 180


def test_smart_box_clear_dust_toggle(tmp_path, monkeypatch):
    from regionlab import vision
    project = make_project(tmp_path / 'collection')
    app = open_app(project, 'annotate')
    canvas = sys.modules['regionlab.canvas']
    pending = []

    def fake_show(*args, **kwargs):
        return SimpleNamespace(operation=pending.pop() if pending else None)

    dusty = np.zeros((32, 40), bool)
    dusty[4:16, 4:16] = True      # 144 px main object
    dusty[28:30, 34:36] = True    # 4 px disconnected speck (~2.7%)

    monkeypatch.setattr(canvas, 'show', fake_show)
    monkeypatch.setattr(vision, 'box_object', lambda img, pts: dusty.copy())

    app.segmented_control(key='tool_cv').set_value('Smart box').run(timeout=30)
    assert not app.exception
    assert app.toggle(key='smart_box_clear_dust').value is False

    # With Clear dust off (default), disconnected specks are preserved.
    pending.append({'id': 'sb1', 'tool': 'Smart box', 'points': [[2, 2], [38, 30]]})
    app.run(timeout=30)
    assert not app.exception
    assert decode_mask(project.images()[0]['state']['objects'][0]['mask']).sum() == 148

    # Turn Clear dust on: the next Smart box removes the speck automatically.
    app.toggle(key='smart_box_clear_dust').set_value(True).run(timeout=30)
    assert not app.exception
    assert app.number_input(key='dust_limit_smart_box').value == 5.0
    pending.append({'id': 'sb2', 'tool': 'Smart box', 'points': [[2, 2], [38, 30]]})
    app.run(timeout=30)
    assert not app.exception
    assert decode_mask(project.images()[0]['state']['objects'][1]['mask']).sum() == 144


def test_snap_edge_in_objects_panel_and_undo(tmp_path, monkeypatch):
    array = np.full((44, 60, 3), 22, np.uint8)
    leaf1 = np.zeros((44, 60), bool)
    leaf1[10:32, 6:22] = True
    leaf1[19:22, 22:25] = True  # 3-px tooth tip sticking out to the right
    leaf2 = np.zeros((44, 60), bool)
    leaf2[12:34, 36:52] = True
    leaf2[9:12, 42:45] = True   # 3-px tooth tip sticking out to the top
    array[leaf1 | leaf2] = (65, 130, 55)

    project = Project(tmp_path / 'leaves', create=True)
    project.import_image('serrated.png', image_bytes(array=array))
    item = project.images()[0]
    under1 = np.zeros((44, 60), bool)
    under1[11:31, 7:21] = True
    under2 = np.zeros((44, 60), bool)
    under2[13:33, 37:51] = True
    project.save(item['id'], {**item['state'], 'status': 'in progress',
                              'objects': [{'id': 'o1', 'class_id': 1, 'mask': encode_mask(under1)},
                                          {'id': 'o2', 'class_id': 1, 'mask': encode_mask(under2)}]},
                 item['revision'])

    app = open_app(project, 'annotate')
    next(b for b in app.button if b.key == 'object_o1').click().run(timeout=30)
    assert 'Snap selected object' not in labels(app)
    app.segmented_control(key='tool_touchup').set_value('Snap edge').run(timeout=30)
    button(app, 'Snap selected object').click().run(timeout=30)
    assert not app.exception
    objs = project.images()[0]['state']['objects']
    np.testing.assert_array_equal(decode_mask(objs[0]['mask']), leaf1)
    np.testing.assert_array_equal(decode_mask(objs[1]['mask']), under2)

    canvas_history(monkeypatch, app, 'undo', 'snap_undo')
    assert not app.exception
    np.testing.assert_array_equal(decode_mask(project.images()[0]['state']['objects'][0]['mask']), under1)

    button(app, 'Snap all objects').click().run(timeout=30)
    assert not app.exception
    objs = project.images()[0]['state']['objects']
    np.testing.assert_array_equal(decode_mask(objs[0]['mask']), leaf1)
    np.testing.assert_array_equal(decode_mask(objs[1]['mask']), leaf2)


def test_snap_edge_in_sam3_preview(tmp_path, monkeypatch):
    from regionlab import assist
    from regionlab.vision import decode_rle_bytes
    array = np.full((44, 60, 3), 22, np.uint8)
    leaf = np.zeros((44, 60), bool)
    leaf[10:32, 6:22] = True
    leaf[19:22, 22:25] = True
    faint_tip = np.zeros((44, 60), bool)
    faint_tip[20:21, 25:27] = True
    array[leaf] = (65, 130, 55)
    array[faint_tip] = (48, 72, 40)
    under = np.zeros((44, 60), bool)
    under[11:31, 7:21] = True

    project = Project(tmp_path / 'leaves', create=True)
    project.import_image('serrated.png', image_bytes(array=array))
    item = project.images()[0]
    canvas_key = 'canvas_' + item['id']

    class UnderSegmentedSam:
        def predict_prompt(self, image, prompt, cache_key=None):
            return under.copy()

    weights = tmp_path / 'sam3'
    weights.mkdir()
    (weights / 'config.json').write_text('{}')
    (weights / 'model.safetensors').write_bytes(b'w')
    monkeypatch.setattr(assist, 'Sam3Predictor', lambda checkpoint, native_side=None: UnderSegmentedSam())

    app = open_app(project, 'annotate')
    app.session_state['sam3_checkpoint'] = str(weights)
    canvas = sys.modules['regionlab.canvas']
    pending, drawn, snap_triggers = [], [], []

    def fake_show(*args, sam=None, on_snap_change=None, **kwargs):
        import streamlit as st
        if snap_triggers:
            st.session_state[canvas_key] = SimpleNamespace(snap=snap_triggers.pop(0), cutoff=None)
            on_snap_change()
        drawn.append(sam)
        return SimpleNamespace(operation=pending.pop() if pending else None)

    monkeypatch.setattr(canvas, 'show', fake_show)

    app.segmented_control(key='tool_cv').set_value('SAM 3').run(timeout=30)
    scope = app.session_state['sam_prompt']['scope']
    pending.append({'id': 'p1', 'tool': 'SAM 3', 'points': [[14, 20]], 'scope': scope})
    app.run(timeout=30)
    assert not app.exception

    # Canvas receives the RLE cost map for 60-fps live dragging, starting at snap = 0 (raw SAM 3 outline).
    sam_data = drawn[-1]
    assert sam_data['snap'] == 0 and sam_data['cost'] is not None
    c = sam_data['cost']
    grid = decode_rle_bytes(c['rle'], c['h'], c['w'])
    full_zero = np.zeros((44, 60), bool)
    full_zero[c['y']:c['y'] + c['h'], c['x']:c['x'] + c['w']] = grid <= 0
    np.testing.assert_array_equal(full_zero, under)

    # Dragging the Snap to edge bar triggers on_snap_change and expands monotonically outward, then resets to 0.
    snap_triggers.append(35)
    app.run(timeout=30)
    assert not app.exception
    m35 = app.session_state['sam_prompt']['mask'].copy()
    assert m35[leaf].all() and not m35[faint_tip].all()

    snap_triggers.append(80)
    app.run(timeout=30)
    assert not app.exception
    m80 = app.session_state['sam_prompt']['mask'].copy()
    assert m80[leaf | faint_tip].all()

    snap_triggers.append(0)
    app.run(timeout=30)
    assert not app.exception
    np.testing.assert_array_equal(app.session_state['sam_prompt']['mask'], under)

    # Pressing Enter after dragging the bar sends snap in the operation payload and saves the snapped mask.
    pending.append({'id': 'save1', 'tool': 'SAM 3', 'points': [], 'action': 'new', 'snap': 80, 'scope': scope})
    app.run(timeout=30)
    assert not app.exception
    [saved_obj] = project.images()[0]['state']['objects']
    np.testing.assert_array_equal(decode_mask(saved_obj['mask']), leaf | faint_tip)


def test_snap_edge_in_threshold_preview(tmp_path, monkeypatch):
    from regionlab.vision import decode_rle_bytes
    array = np.full((44, 60, 3), 22, np.uint8)
    core = np.zeros((44, 60), bool)
    core[11:31, 7:21] = True
    rim = np.zeros((44, 60), bool)
    rim[10:32, 6:22] = True
    rim[19:22, 22:25] = True
    rim &= ~core
    faint_tip = np.zeros((44, 60), bool)
    faint_tip[20:21, 25:27] = True
    # Core is bright green (greenness > 150), rim is medium green, faint tip is dimmer green.
    array[core] = (45, 165, 45)
    array[rim] = (65, 130, 55)
    array[faint_tip] = (48, 72, 40)

    project = Project(tmp_path / 'leaves', create=True)
    project.import_image('serrated.png', image_bytes(array=array))
    item = project.images()[0]
    canvas_key = 'canvas_' + item['id']

    app = open_app(project, 'annotate')
    canvas = sys.modules['regionlab.canvas']
    pending, drawn, tools_seen, cutoff_triggers = [], [], [], []

    def fake_show(*args, tool=None, threshold_pick=None, on_cutoff_change=None, **kwargs):
        import streamlit as st
        if cutoff_triggers:
            st.session_state[canvas_key] = SimpleNamespace(snap=None, cutoff=cutoff_triggers.pop(0))
            on_cutoff_change()
        tools_seen.append(tool)
        drawn.append(threshold_pick)
        return SimpleNamespace(operation=pending.pop() if pending else None)

    monkeypatch.setattr(canvas, 'show', fake_show)

    pending.append({'id': 'to_green_snap', 'tool': 'History', 'action': 'measure', 'measure': 'Greenness'})
    app.run(timeout=30)
    # Click inside core at a high greenness cutoff so only core is thresholded initially.
    pending.append({'id': 'th1', 'tool': 'Threshold', 'points': [[14, 20]], 'cutoff': 170})
    app.run(timeout=30)
    assert not app.exception

    # Threshold preview is separate from Snap edge (no inline cost/snap bar).
    pick_data = drawn[-1]
    assert pick_data is not None and pick_data['preview'] is not None and 'cost' not in pick_data
    assert 'Add object' in labels(app) and 'Clear preview' in labels(app)
    np.testing.assert_array_equal(app.session_state['threshold_pick']['mask'], core)

    # Moving the threshold cutoff clears the stale preview.
    cutoff_triggers.append(165)
    app.run(timeout=30)
    assert not app.exception
    assert 'threshold_pick' not in app.session_state

    # Click again, then switch to Touch up -> Snap edge: auto-commits object #1 and switches canvas to Select.
    pending.append({'id': 'th2', 'tool': 'Threshold', 'points': [[14, 20]], 'cutoff': 170})
    app.run(timeout=30)
    app.segmented_control(key='tool_touchup').set_value('Snap edge').run(timeout=30)
    assert not app.exception
    assert tools_seen[-1] == 'Select'  # clicking canvas in Snap edge selects, never adds new masks
    [saved_obj] = project.images()[0]['state']['objects']
    obj_id = saved_obj['id']
    np.testing.assert_array_equal(decode_mask(saved_obj['mask']), core)

    # Running Snap selected object manipulates the active mask in place (still 1 object, same id).
    app.slider(key='edge_snap_level').set_value(85).run(timeout=30)
    button(app, 'Snap selected object').click().run(timeout=30)
    assert not app.exception
    objs = project.images()[0]['state']['objects']
    assert len(objs) == 1 and objs[0]['id'] == obj_id
    np.testing.assert_array_equal(decode_mask(objs[0]['mask']), core | rim | faint_tip)


def test_sam3_add_object_then_threshold_adds_border_via_button_and_shift_click(tmp_path, monkeypatch):
    from regionlab import assist
    array = np.full((48, 60, 3), 20, np.uint8)
    # Green leaf with 4 disconnected serration teeth around its perimeter
    leaf = np.zeros((48, 60), bool)
    leaf[12:36, 14:38] = True
    leaf[8:12, 24:27] = True      # top tooth
    leaf[36:40, 24:27] = True     # bottom tooth
    leaf[22:25, 10:14] = True     # left tooth
    leaf[22:25, 38:42] = True     # right tooth
    array[leaf] = (60, 130, 50)

    # Under-segmented SAM 3 mask misses 1-px rim and all 4 teeth (leaving 4 disconnected fragments)
    under = np.zeros((48, 60), bool)
    under[13:35, 15:37] = True

    project = Project(tmp_path / 'leaves', create=True)
    project.import_image('leaf.png', image_bytes(array=array))

    class UnderSegmentedSam:
        def predict_prompt(self, image, prompt, cache_key=None):
            return under.copy()

    weights = tmp_path / 'sam3'
    weights.mkdir()
    (weights / 'config.json').write_text('{}')
    (weights / 'model.safetensors').write_bytes(b'w')
    monkeypatch.setattr(assist, 'Sam3Predictor', lambda checkpoint, native_side=None: UnderSegmentedSam())

    app = open_app(project, 'annotate')
    app.session_state['sam3_checkpoint'] = str(weights)
    canvas = sys.modules['regionlab.canvas']
    pending = []
    monkeypatch.setattr(canvas, 'show', lambda *a, **kw: SimpleNamespace(operation=pending.pop() if pending else None))

    # 1. Segment with SAM 3 and click Add object (which selects the new object).
    app.segmented_control(key='tool_cv').set_value('SAM 3').run(timeout=30)
    scope = app.session_state['sam_prompt']['scope']
    pending.append({'id': 'sam1', 'tool': 'SAM 3', 'points': [[25, 24]], 'scope': scope})
    app.run(timeout=30)
    button(app, 'Add object').click().run(timeout=30)
    assert not app.exception
    [sam_obj] = project.images()[0]['state']['objects']
    sam_id = sam_obj['id']
    np.testing.assert_array_equal(decode_mask(sam_obj['mask']), under)

    # 2. Switch to Threshold -> Greenness and click Add border to merge the whole thresholded border into sam_obj.
    app.segmented_control(key='tool_cv').set_value('Threshold').run(timeout=30)
    pending.append({'id': 'to_green_border', 'tool': 'History', 'action': 'measure', 'measure': 'Greenness'})
    app.run(timeout=30)
    assert not app.exception
    assert 'Add border' in labels(app)
    button(app, 'Add border').click().run(timeout=30)
    assert not app.exception
    [updated] = project.images()[0]['state']['objects']
    assert updated['id'] == sam_id
    np.testing.assert_array_equal(decode_mask(updated['mask']), leaf)

    # 3. Undo back to the raw SAM 3 mask, then Shift-click directly on the selected object in Threshold mode.
    pending.append({'id': 'border_undo', 'tool': 'History', 'action': 'undo'})
    app.run(timeout=30)
    assert not app.exception
    np.testing.assert_array_equal(decode_mask(project.images()[0]['state']['objects'][0]['mask']), under)

    pending.append({'id': 'th_shift', 'tool': 'Threshold', 'points': [[25, 24]], 'cutoff': 135, 'add': True})
    app.run(timeout=30)
    assert not app.exception
    [updated2] = project.images()[0]['state']['objects']
    assert updated2['id'] == sam_id
    np.testing.assert_array_equal(decode_mask(updated2['mask']), leaf)


@pytest.mark.parametrize('drag', ['sam', 'expanded'], ids=['sam-stop', 'expanded'])
def test_overview_opens_original_pixels_and_exports_native_edit(tmp_path, monkeypatch, drag):
    import zipfile
    from regionlab import batch, vision
    from regionlab.export import export_dataset

    project = Project(tmp_path / 'scans', create=True)
    project.set_max_megapixels(1152 * 48 / 1e6)
    original = np.full((96, 2304, 3), 250, np.uint8)
    original[21, 398] = 0
    state = project.import_image('scan.png', image_bytes(array=original))
    [item] = project.images()
    mask = np.zeros((48, 1152), bool)
    mask[8:22, 800:812] = True
    mask[11:14, 804:807] = False
    mask[10, 814] = True
    state = vision.apply_mask(state, mask, 1)
    state = vision.transform(project, state, 'Rotate left')
    state = vision.transform(project, state, 'Crop', [3, 11, 44, 1120])
    project.save(item['id'], state, item['revision'])
    expected = np.rot90(original)[22:2240, 6:88]
    target_y, target_x = np.argwhere(expected[:, :, 0] == 0)[0]
    app = open_app(project, 'annotate')
    # On a reduced overview, Zoom region is auto-active without clicking the button first.
    pending = [{'id': 'open', 'tool': 'Zoom region', 'points': [[81, 2001], [0, 100]],
                'extended': drag == 'expanded', 'native': True}]
    views = []
    tools_seen = []

    def canvas(image_url, *args, tool=None, **kwargs):
        views.append(image_url)
        tools_seen.append(tool)
        return SimpleNamespace(operation=pending.pop() if pending else None)

    monkeypatch.setattr(sys.modules['regionlab.canvas'], 'show', canvas)
    app.run(timeout=30)
    assert not app.exception
    assert tools_seen[0] == 'Zoom region'
    x, y, x2, y2 = app.session_state['zoom_regions'][str(project.root) + item['id']]
    assert (x, y, x2, y2) == (0, 100 if drag == 'expanded' else 994, 82, 2002)
    pixels = np.asarray(Image.open(io.BytesIO(b64decode(views[-1].split(',')[1]))))
    np.testing.assert_array_equal(pixels, expected[y:y2, x:x2])
    pending.append({'id': 'trace', 'tool': 'Threshold', 'cutoff': 0,
                    'points': [[target_x - x, target_y - y]]})
    app.run(timeout=30)
    assert not app.exception
    assert not app.error, [e.value for e in app.error]
    button(app, 'Add object').click().run(timeout=30)
    assert not app.exception
    assert not app.error, [e.value for e in app.error]
    button(app, 'Return to full image').click().run(timeout=30)
    assert not app.exception
    assert tools_seen[-1] == 'Zoom region'  # auto-active again after zooming back out
    assert 'Zoom region' not in labels(app)  # no Zoom region button on reduced overview
    [saved] = Project(project.root).images()
    old, new = saved['state']['objects']
    assert old['id'] == state['objects'][0]['id']
    np.testing.assert_array_equal(decode_mask(old['mask']),
                                  decode_mask(state['objects'][0]['mask']).repeat(2, 0).repeat(2, 1))
    native_mask = expected[:, :, 0] == 0
    np.testing.assert_array_equal(decode_mask(new['mask']), native_mask)
    np.testing.assert_array_equal(batch.replay(original, saved['state']), expected)
    project.save(item['id'], dict(saved['state'], status='approved'), saved['revision'])
    path, _ = export_dataset(project, 'PNG masks', (100, 0, 0))
    with zipfile.ZipFile(path) as archive:
        def read(name):
            return np.asarray(Image.open(io.BytesIO(archive.read(name))))
        np.testing.assert_array_equal(read(f"images/train/{item['id']}.png"), expected)
        np.testing.assert_array_equal(read(f"masks/train/{item['id']}/{new['id']}.png") > 0, native_mask)


def test_large_zoom_fits_actual_encoded_payload(tmp_path, monkeypatch):
    import streamlit as st

    project = Project(tmp_path / 'noisy', create=True)
    original = np.random.default_rng(18).integers(256, size=(800, 1600, 3), dtype=np.uint8)
    project.import_image('noise.png', image_bytes(array=original))
    item, = project.images()
    get_option = st.get_option
    monkeypatch.setattr(st, 'get_option', lambda k: 1 if k == 'server.maxMessageSize' else get_option(k))
    app = open_app(project, 'annotate')
    canvas = sys.modules['regionlab.canvas']
    operation = [{'id': 'expanded', 'tool': 'Zoom region', 'native': True, 'extended': True,
                  'points': [[1599, 799], [0, 0]]}]
    real_show = canvas.show

    def show(*args, **kwargs):
        mounted = real_show(*args, **kwargs)
        assert mounted is not None
        return SimpleNamespace(operation=operation.pop() if operation else None)

    monkeypatch.setattr(canvas, 'show', show)
    app.run(timeout=30)
    assert not app.exception and not app.error
    x, y, x2, y2 = app.session_state['zoom_regions'][str(project.root) + item['id']]
    assert (x2, y2) == (1600, 800) and x > 0 and y > 0
    assert abs((x2 - x) - 2 * (y2 - y)) <= 1
    assert project.images()[0]['revision'] == item['revision']


def test_pending_preview_auto_commits_for_draw_and_touchup_without_leaving_cv_mode(tmp_path, monkeypatch):
    project = Project(tmp_path / 'leaves', create=True)
    project.add_class('leaf', '#0D9488')
    array = np.full((40, 50, 3), 240, np.uint8)
    array[10:25, 10:25] = 20  # dark object
    array[14:17, 14:17] = 240  # enclosed hole inside it
    project.import_image('leaf.png', image_bytes(array=array))
    item = project.images()[0]
    app = open_app(project, 'annotate')
    # Select 'leaf' class and verify dynamic "Add leaf" button label in Objects panel.
    app.selectbox(key='annotate_class').set_value(2).run(timeout=30)
    assert button(app, 'Add leaf').disabled

    canvas = sys.modules['regionlab.canvas']
    pending = []
    monkeypatch.setattr(canvas, 'show', lambda *a, **k: SimpleNamespace(operation=pending.pop() if pending else None))

    # Click the dark region in Threshold to create an uncommitted preview.
    pending.append({'id': 'th1', 'tool': 'Threshold', 'points': [[12, 12]], 'cutoff': 125})
    app.run(timeout=30)
    assert not app.exception and project.images()[0]['state']['objects'] == []
    assert not button(app, 'Add leaf').disabled
    # Touch up controls are enabled even before manually adding the previewed object.
    assert 'Flash fill all objects' not in labels(app)
    app.segmented_control(key='tool_touchup').set_value('Clear dust').run(timeout=30)
    assert not button(app, 'Clear all objects').disabled

    # Switching straight to Brush auto-commits & selects the previewed object without leaving Threshold mode.
    app.segmented_control(key='tool_draw').set_value('Brush').run(timeout=30)
    assert not app.exception
    saved = project.images()[0]['state']['objects']
    assert len(saved) == 1 and saved[0]['class_id'] == 2
    history_key = str(project.root) + item['id']
    assert app.session_state['active'][history_key] == saved[0]['id']
    assert app.segmented_control(key='tool_cv').value == 'Threshold'
    assert app.session_state['tool'] == 'Brush'


def test_polygon_and_rectangle_build_on_selected_object_and_fine_color_adds_discolored_patch(tmp_path, monkeypatch):
    project = Project(tmp_path / 'leaf_patch', create=True)
    array = np.full((40, 50, 3), (240, 240, 240), np.uint8)
    array[10:25, 10:25] = (30, 120, 40)  # green leaf
    array[14:20, 25:31] = (145, 95, 45)  # discolored brown patch next to leaf
    array[25:30, 15:21] = (165, 115, 50)  # second discolored patch below leaf
    project.import_image('leaf.png', image_bytes(array=array))
    item = project.images()[0]
    base_mask = np.zeros((40, 50), bool)
    base_mask[10:25, 10:25] = True
    project.save(item['id'], apply_mask(item['state'], base_mask, 1), item['revision'])
    obj_id = project.images()[0]['state']['objects'][0]['id']

    app = open_app(project, 'annotate')
    history_key = str(project.root) + item['id']
    app.session_state['active'][history_key] = obj_id
    canvas = sys.modules['regionlab.canvas']
    pending = []
    monkeypatch.setattr(canvas, 'show', lambda *a, **k: SimpleNamespace(operation=pending.pop() if pending else None))

    # Rectangle adds to the selected object by default (does not create a 2nd object).
    app.segmented_control(key='tool_draw').set_value('Rectangle').run(timeout=30)
    pending.append({'id': 'rect_add', 'tool': 'Rectangle', 'points': [[10, 25], [14, 28]]})
    app.run(timeout=30)
    assert not app.exception
    objs = project.images()[0]['state']['objects']
    assert len(objs) == 1
    assert decode_mask(objs[0]['mask'])[26, 12]

    # Alt-Rectangle cuts from the selected object.
    pending.append({'id': 'rect_cut', 'tool': 'Rectangle', 'points': [[10, 25], [14, 28]], 'cut': True})
    app.run(timeout=30)
    assert not decode_mask(project.images()[0]['state']['objects'][0]['mask'])[26, 12]

    # Fine color in Touch up adds each clicked patch straight to the selected object, retaining previous clicks.
    app.segmented_control(key='tool_touchup').set_value('Fine color').run(timeout=30)
    pending.append({'id': 'fc_pick1', 'tool': 'Fine color', 'points': [[27, 16]]})
    app.run(timeout=30)
    assert not app.exception
    objs = project.images()[0]['state']['objects']
    assert len(objs) == 1 and decode_mask(objs[0]['mask'])[16, 27]
    pending.append({'id': 'fc_pick2', 'tool': 'Fine color', 'points': [[17, 27]]})
    app.run(timeout=30)
    assert not app.exception
    objs = project.images()[0]['state']['objects']
    assert len(objs) == 1
    mask = decode_mask(objs[0]['mask'])
    assert mask[16, 27] and mask[27, 17]  # both patches retained on the same object
    assert app.segmented_control(key='tool_cv').value == 'Threshold'


def test_select_never_zooms_on_overview_and_zoom_to_object_uses_recorded_zoom_box(tmp_path, monkeypatch):
    project = Project(tmp_path / 'big', create=True)
    project.set_max_megapixels(100 * 60 / 1e6)
    original = np.full((120, 200, 3), 240, np.uint8)
    original[40:70, 60:100] = 20
    project.import_image('big.png', image_bytes(array=original))
    [item] = project.images()
    small_mask = np.zeros((60, 100), bool)
    small_mask[20:35, 30:50] = True
    state = apply_mask(item['state'], small_mask, 1, zoom_box=[15, 10, 65, 45])
    project.save(item['id'], state, item['revision'])
    obj_id = project.images()[0]['state']['objects'][0]['id']

    app = open_app(project, 'annotate')
    canvas = sys.modules['regionlab.canvas']
    pending, tools_seen, zoom_selected_seen = [], [], []

    def show(*args, tool=None, zoom_selected=False, **kwargs):
        tools_seen.append(tool)
        zoom_selected_seen.append(zoom_selected)
        return SimpleNamespace(operation=pending.pop() if pending else None)

    monkeypatch.setattr(canvas, 'show', show)
    # On reduced overview, Zoom is auto-selected in the canvas action bar with no top Zoom region button.
    app.run(timeout=30)
    assert tools_seen[-1] == 'Zoom region' and zoom_selected_seen[-1] is True
    assert 'Zoom region' not in labels(app)
    # Toggle Select in Objects panel: canvas tool is Select and Zoom is deselected.
    button(app, 'Select').click().run(timeout=30)
    assert tools_seen[-1] == 'Select' and zoom_selected_seen[-1] is False
    assert 'Zoom region' not in labels(app)
    pending.append({'id': 'sel', 'tool': 'Select', 'points': [[40, 27]]})
    app.run(timeout=30)
    history_key = str(project.root) + item['id']
    assert app.session_state['active'][history_key] == obj_id
    assert history_key not in app.session_state['zoom_regions']
    # Clicking Zoom in the canvas action bar returns to Zoom region on overview.
    pending.append({'id': 'zoom_back', 'tool': 'History', 'action': 'zoom'})
    app.run(timeout=30)
    assert tools_seen[-1] == 'Zoom region' and zoom_selected_seen[-1] is True

    # Clicking Zoom to object promotes to native resolution and zooms to the scaled recorded zoom_box.
    button(app, 'Zoom to object').click().run(timeout=30)
    assert not app.exception
    assert app.session_state['zoom_regions'][history_key] == [30, 20, 130, 90]


def test_smart_box_in_zoom_region_runs_on_zoom_and_canvas_has_sam3_spinner(tmp_path, monkeypatch):
    from regionlab import canvas as canvas_mod
    assert 'data-busy' in canvas_mod.JS and '.spinner' in canvas_mod.CSS
    assert '.segmented' in canvas_mod.CSS and 'data-zoom' in canvas_mod.JS and 'data-undo' in canvas_mod.JS and 'data-redo' in canvas_mod.JS
    assert 'exit_zoom' in canvas_mod.JS

    project = Project(tmp_path / 'sb_zoom', create=True)
    array = np.full((80, 100, 3), 240, np.uint8)
    array[25:55, 30:70] = (30, 80, 35)
    project.import_image('leaf.png', image_bytes(array=array))
    item = project.images()[0]
    app = open_app(project, 'annotate')
    history_key = str(project.root) + item['id']
    # 1. Clicking Smart box while already zoomed in runs it immediately on the current zoomed frame.
    app.session_state['zoom_regions'] = {history_key: [28, 23, 72, 57]}
    app.segmented_control(key='tool_cv').set_value('Smart box').run(timeout=30)
    assert not app.exception
    objs = project.images()[0]['state']['objects']
    assert len(objs) == 1
    assert objs[0]['zoom_box'] == [28, 23, 72, 57]
    mask = decode_mask(objs[0]['mask'])
    assert mask[30:50, 35:65].all() and not mask[:23, :].any()

    # 2. If Smart box is already selected when zoomed out, dragging a zoom region zooms in and runs it automatically.
    button(app, 'Return to full image').click().run(timeout=30)
    assert history_key not in app.session_state['zoom_regions']
    canvas = sys.modules['regionlab.canvas']
    pending = [{'id': 'zoom_sb', 'tool': 'Zoom region', 'points': [[28, 23], [71, 56]], 'native': True},
               {'id': 'zoom_on', 'tool': 'History', 'action': 'zoom'}]
    monkeypatch.setattr(canvas, 'show', lambda *a, **k: SimpleNamespace(operation=pending.pop() if pending else None))
    app.run(timeout=30)
    assert not app.exception
    assert app.session_state['zoom_regions'][history_key] == [28, 23, 72, 57]
    assert len(project.images()[0]['state']['objects']) == 2


def test_swap_sides_moves_sidebar_right_and_objects_left(tmp_path):
    project = make_project(tmp_path / 'swap')
    app = open_app(project, 'annotate')
    assert 'swap_sides' not in app.session_state
    button(app, 'Swap sides').click().run(timeout=30)
    assert not app.exception
    assert app.session_state['swap_sides'] is True
    assert any('row-reverse' in h.proto.body for h in app.get('html'))
    button(app, 'Swap sides').click().run(timeout=30)
    assert not app.exception
    assert app.session_state['swap_sides'] is False
    assert not any('row-reverse' in h.proto.body for h in app.get('html'))


def test_threshold_flash_fill_works_with_snap_to_edge(tmp_path, monkeypatch):
    array = np.full((44, 60, 3), 22, np.uint8)
    leaf = np.zeros((44, 60), bool)
    leaf[10:32, 10:32] = True
    leaf[18:22, 32:36] = True  # faint tip outside core
    core = np.zeros((44, 60), bool)
    core[11:31, 11:31] = True
    hole = np.zeros((44, 60), bool)
    hole[18:23, 18:23] = True
    array[leaf] = (65, 130, 55)
    array[core & ~hole] = (30, 175, 45)
    array[hole] = 22  # dark enclosed hole inside leaf

    project = Project(tmp_path / 'flash_snap', create=True)
    project.import_image('leaf.png', image_bytes(array=array))
    app = open_app(project, 'annotate')
    canvas = sys.modules['regionlab.canvas']
    pending = []
    monkeypatch.setattr(canvas, 'show', lambda *a, **k: SimpleNamespace(operation=pending.pop() if pending else None))

    pending.append({'id': 'to_green', 'tool': 'History', 'action': 'measure', 'measure': 'Greenness'})
    app.run(timeout=30)
    # 1. Click core at high cutoff (hole open), then toggle Flash fill holes ON -> fills hole in preview.
    pending.append({'id': 'th_click', 'tool': 'Threshold', 'points': [[14, 14]], 'cutoff': 170})
    app.run(timeout=30)
    assert not app.session_state['threshold_pick']['mask'][20, 20]
    app.toggle(key='flash_fill').set_value(True).run(timeout=30)
    assert not app.exception
    assert app.session_state['threshold_pick']['mask'][20, 20]

    # 2. Switch to Touch up -> Snap edge and snap selected object in place: keeps filled hole and expands tip.
    app.segmented_control(key='tool_touchup').set_value('Snap edge').run(timeout=30)
    app.slider(key='edge_snap_level').set_value(75).run(timeout=30)
    button(app, 'Snap selected object').click().run(timeout=30)
    assert not app.exception
    objs = project.images()[0]['state']['objects']
    assert len(objs) == 1
    saved_mask = decode_mask(objs[0]['mask'])
    assert saved_mask[20, 20] and saved_mask[20, 34]


def test_post_cv_workflow_adds_every_followup_edit_to_active_mask(tmp_path, monkeypatch):
    project = Project(tmp_path / 'chain', create=True)
    array = np.full((40, 50, 3), (240, 240, 240), np.uint8)
    array[10:25, 10:25] = (30, 120, 40)  # green leaf
    array[14:20, 25:31] = (145, 95, 45)  # discolored patch
    project.import_image('leaf.png', image_bytes(array=array))
    app = open_app(project, 'annotate')
    canvas = sys.modules['regionlab.canvas']
    pending = []
    monkeypatch.setattr(canvas, 'show', lambda *a, **k: SimpleNamespace(operation=pending.pop() if pending else None))

    # 1. Start with CV (Threshold) to define object #1.
    pending.append({'id': 'th1', 'tool': 'Threshold', 'points': [[15, 15]], 'cutoff': 150})
    app.run(timeout=30)
    assert project.images()[0]['state']['objects'] == []

    # 2. Switch straight to Fine color -> auto-commits object #1 and selects it.
    app.segmented_control(key='tool_touchup').set_value('Fine color').run(timeout=30)
    objs = project.images()[0]['state']['objects']
    assert len(objs) == 1
    obj_id = objs[0]['id']

    # 3. Click discolored patch in Fine color -> immediately adds to object #1 without needing a preview commit.
    pending.append({'id': 'fc1', 'tool': 'Fine color', 'points': [[27, 16]]})
    app.run(timeout=30)
    app.segmented_control(key='tool_draw').set_value('Brush').run(timeout=30)
    objs = project.images()[0]['state']['objects']
    assert len(objs) == 1 and objs[0]['id'] == obj_id
    assert decode_mask(objs[0]['mask'])[16, 27]

    # 4. Brush stroke also adds to the same object #1.
    pending.append({'id': 'br1', 'tool': 'Brush', 'points': [[12, 27], [15, 27]], 'size': 4})
    app.run(timeout=30)
    objs = project.images()[0]['state']['objects']
    assert len(objs) == 1 and objs[0]['id'] == obj_id
    assert decode_mask(objs[0]['mask'])[27, 13]


def test_class_dropdown_immediately_updates_selected_object(tmp_path):
    project = make_project(tmp_path / 'reclass')
    project.add_class('leaf', '#0D9488')
    label(project, 0)
    app = open_app(project, 'annotate')
    obj_id = project.images()[0]['state']['objects'][0]['id']
    next(b for b in app.button if b.key == f'object_{obj_id}').click().run(timeout=30)
    assert app.selectbox(key='annotate_class').value == 1
    app.selectbox(key='annotate_class').set_value(2).run(timeout=30)
    assert not app.exception
    assert project.images()[0]['state']['objects'][0]['class_id'] == 2
    assert not any(b.label.startswith('Change to ') for b in app.button)


@pytest.mark.parametrize('tool', ['Select', 'Threshold'])
def test_canvas_click_selects_object_and_class_dropdown_follows(tmp_path, monkeypatch, tool):
    # Canvas events are handled after the Class dropdown is drawn, so its value must follow on the next run.
    project = make_project(tmp_path / 'pick')
    project.add_class('leaf', '#0D9488')
    item = project.images()[0]
    mask = np.zeros((item['state']['height'], item['state']['width']), bool)
    mask[4:12, 6:20] = True
    project.save(item['id'], apply_mask(item['state'], mask, 2), item['revision'])
    obj_id = project.images()[0]['state']['objects'][0]['id']
    app = open_app(project, 'annotate')
    assert app.selectbox(key='annotate_class').value == 1
    if tool == 'Select':
        button(app, 'Select').click().run(timeout=30)
    canvas = sys.modules['regionlab.canvas']
    pending = [{'id': 'pick', 'tool': tool, 'points': [[10, 8]]}]
    monkeypatch.setattr(canvas, 'show', lambda *a, **k: SimpleNamespace(operation=pending.pop() if pending else None))
    app.run(timeout=30)
    assert not app.exception
    assert app.session_state['active'][str(project.root) + item['id']] == obj_id
    assert app.selectbox(key='annotate_class').value == 2
    # Following the selection must not reclassify the object or leave a class change queued.
    assert project.images()[0]['state']['objects'][0]['class_id'] == 2
    assert 'pending_class_change' not in app.session_state
