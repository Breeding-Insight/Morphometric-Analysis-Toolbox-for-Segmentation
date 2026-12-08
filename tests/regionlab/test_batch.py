import csv
import json
import cv2
import numpy as np
import pytest
from PIL import Image
from regionlab import batch, segment, vision
from regionlab.cli import main as cli
from regionlab.project import Project
from regionlab.workflow import mark_no_objects

SETTINGS = {'channel': 'excess_green', 'darker': False, 'cutoff': 140, 'min_area': 200}


def leaf_scene():
    """Two green leaves on white paper; the first has an insect hole."""
    image = np.full((300, 400, 3), 235, np.uint8)
    cv2.ellipse(image, (130, 150), (70, 45), 20, 0, 360, (60, 130, 50), -1)
    cv2.circle(image, (130, 150), 12, (235, 235, 235), -1)
    cv2.circle(image, (300, 120), 30, (60, 130, 50), -1)
    return image


def save(path, image):
    Image.fromarray(image).save(path)
    return path


def quiet(line):
    pass


@pytest.fixture
def project(tmp_path):
    project = Project(tmp_path / 'project', create=True)
    project.set_max_megapixels(0.03)  # the 120,000-pixel scene gets a half-size working copy
    project.import_image('scene.png', save(tmp_path / 'scene.png', leaf_scene()).read_bytes())
    return project


def expected_labels(image, settings):
    labels = np.zeros(image.shape[:2], np.uint16)
    for number, mask in enumerate(segment.segment(image, settings).full_masks(), 1):
        labels[mask] = number
    return labels


def test_replay_maps_rotations_flips_and_crops_to_full_resolution(project):
    item = project.images()[0]
    assert item['state']['scale'] == 0.5 and (item['state']['width'], item['state']['height']) == (200, 150)
    state = vision.transform(project, item['state'], 'Rotate right')
    state = vision.transform(project, state, 'Crop', [10, 20, 130, 170])  # working-copy pixels
    state = vision.transform(project, state, 'Flip horizontal')
    project.save(item['id'], state, item['revision'])
    state = project.images()[0]['state']
    full = batch.replay(segment.load(project.root / item['original']), state)
    assert full.shape[:2] == (300, 240)
    expected = np.fliplr(np.rot90(leaf_scene(), -1)[40:340, 20:260])
    assert (full == expected).all()
    shrunk = cv2.resize(full, (state['width'], state['height']), interpolation=cv2.INTER_AREA)
    assert (shrunk == project.array(state)).all()
    with pytest.raises(ValueError, match='working copy'):
        batch.replay(segment.load(project.root / item['original']), dict(state, width=state['width'] + 5))


def test_full_resolution_run_writes_labels_and_measurements_and_resumes(project):
    out = project.root / 'fullres' / 'leaf'
    jobs = batch.project_jobs(project)
    manifest, failures = batch.run(jobs, SETTINGS, out, log=quiet)
    assert failures == 0
    record = manifest['images'][project.images()[0]['id']]
    labels = cv2.imread(str(out / record['labels']), cv2.IMREAD_UNCHANGED)
    assert labels.dtype == np.uint16 and labels.shape == (300, 400)
    assert (labels == expected_labels(leaf_scene(), SETTINGS)).all() and labels.max() == 2
    assert labels[150, 130] == 0  # the insect hole stays a hole
    with open(out / 'objects.csv') as handle:
        rows = list(csv.DictReader(handle))
    direct = segment.segment(leaf_scene(), SETTINGS)
    assert [int(r['area_px']) for r in rows] == [o['area'] for o in direct.objects]
    assert {r['image'] for r in rows} == {'scene.png'} and (out / record['preview']).exists()

    lines = []
    batch.run(jobs, SETTINGS, out, log=lines.append)
    assert lines == ['[1/1] scene.png: already done']
    with pytest.raises(ValueError, match='other settings'):
        batch.run(jobs, {**SETTINGS, 'min_area': 10}, out, log=quiet)
    manifest, _ = batch.run(jobs, {**SETTINGS, 'min_area': 10}, out, overwrite=True, log=quiet)
    assert manifest['settings']['min_area'] == 10


def test_negatives_are_skipped_excluded_left_out_and_changed_originals_fail(project, tmp_path):
    project.import_image('empty.png', save(tmp_path / 'empty.png', np.full((50, 60, 3), 235, np.uint8)).read_bytes())
    project.import_image('other.png', save(tmp_path / 'other.png', np.zeros((50, 60, 3), np.uint8)).read_bytes())
    scene, empty, other = project.images()
    project.save(empty['id'], mark_no_objects(empty['state']), empty['revision'])
    project.save(other['id'], dict(other['state'], status='excluded'), other['revision'])
    jobs = batch.project_jobs(project)
    assert [job['name'] for job in jobs] == ['scene.png', 'empty.png']
    (project.root / scene['original']).write_bytes(b'not the imported file')
    manifest, failures = batch.run(jobs, SETTINGS, tmp_path / 'out', log=quiet)
    assert failures == 1 and 'no longer matches' in manifest['images'][scene['id']]['error']
    assert manifest['images'][empty['id']]['skipped'] == 'marked as having no objects'


def test_cli_runs_a_project_and_a_folder_without_writing_to_sources(project, tmp_path):
    settings = segment.save_settings(tmp_path / 'leaf.json', SETTINGS)
    assert cli(['segment', str(project.root), '--settings', str(settings), '--no-previews']) == 0
    manifest = json.loads((project.root / 'fullres' / 'leaf' / 'manifest.json').read_text())
    assert manifest['settings_file'] == 'leaf.json' and manifest['source'] == str(project.root)

    folder = tmp_path / 'scans'
    folder.mkdir()
    save(folder / 'a.png', leaf_scene())
    before = sorted(p.name for p in folder.iterdir())
    base = ['segment', str(folder), '--settings', str(settings)]
    assert cli(base) == 2  # --out is required for a folder
    assert cli(base + ['--out', str(folder / 'results')]) == 2
    assert cli(base + ['--out', str(tmp_path / 'results'), '--px-per-cm', '10']) == 0
    assert sorted(p.name for p in folder.iterdir()) == before
    record = json.loads((tmp_path / 'results' / 'manifest.json').read_text())['images']['a.png']
    assert record['counts']['objects'] == 2 and record['labels'] == 'labels/a.png.png'
    assert record['objects'][0]['area_cm2'] == pytest.approx(record['objects'][0]['area_px'] / 100, abs=1e-3)


def test_rerun_drops_results_for_images_deleted_from_the_project(project, tmp_path):
    project.import_image('second.png', save(tmp_path / 'second.png', np.fliplr(leaf_scene())).read_bytes())
    out = tmp_path / 'out'
    first, second = project.images()
    known = lambda: {i['id'] for i in project.images()}
    manifest, _ = batch.run(batch.project_jobs(project), SETTINGS, out, known=known(), log=quiet)
    gone = manifest['images'][second['id']]
    assert (out / gone['labels']).exists() and (out / gone['preview']).exists()
    project.delete_images({second['id']: second['revision']})
    lines = []
    manifest, _ = batch.run(batch.project_jobs(project), SETTINGS, out, known=known(), log=lines.append)
    assert list(manifest['images']) == [first['id']]
    assert 'Removed results for 1 image deleted from the project.' in lines and lines[-1].endswith('already done')
    assert not (out / gone['labels']).exists() and not (out / gone['preview']).exists()
    assert list(json.loads((out / 'manifest.json').read_text())['images']) == [first['id']]
    with open(out / 'objects.csv') as handle:
        assert {row['image'] for row in csv.DictReader(handle)} == {'scene.png'}
