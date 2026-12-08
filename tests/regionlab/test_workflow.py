import numpy as np
import pytest
from regionlab import workflow
from regionlab.project import encode_mask
from regionlab.vision import composite, overlay


def item(status, negative=False, objects=()):
    return {'id': status, 'state': {'status': status, 'negative': negative, 'objects': list(objects),
                                    'group': 'g'}}


def test_every_stored_status_has_display_language():
    assert set(workflow.STATUS) == set(workflow.STATUSES)
    assert workflow.STATUS['in progress']['label'] == 'To review'
    assert workflow.STATUS['needs work']['label'] == 'Needs fixes'


def test_queues_partition_open_work():
    assert workflow.in_queue(item('unstarted')['state'], workflow.TO_LABEL)
    assert workflow.in_queue(item('needs work')['state'], workflow.TO_LABEL)
    assert workflow.in_queue(item('in progress')['state'], workflow.TO_REVIEW)
    assert not workflow.in_queue(item('approved')['state'], workflow.TO_LABEL + workflow.TO_REVIEW)
    assert workflow.in_queue(item('excluded')['state'], None)


def test_next_step_follows_the_workflow():
    assert workflow.next_step(workflow.summarize([])) == 'import'
    assert workflow.next_step(workflow.summarize([item('unstarted'), item('in progress')])) == 'annotate'
    assert workflow.next_step(workflow.summarize([item('in progress'), item('approved')])) == 'review'
    assert workflow.next_step(workflow.summarize([item('approved'), item('excluded')])) == 'export'
    assert workflow.next_step(workflow.summarize([item('approved')], releases=1)) is None


def test_summary_counts_approved_negatives():
    summary = workflow.summarize([item('approved', True), item('approved'), item('in progress', True)])
    assert summary['approved'] == 2 and summary['negatives'] == 1 and summary['to_review'] == 1


def test_review_decisions():
    labeled = item('in progress', objects=[{'id': 'a', 'class_id': 1, 'mask': ''}])['state']
    empty = item('in progress', negative=True)['state']
    assert workflow.review_decision(labeled, 'approve', ' spec-1 ', 'img')['group'] == 'spec-1'
    assert workflow.review_decision(labeled, 'approve', '', 'img')['group'] == 'img'
    with pytest.raises(ValueError):
        workflow.review_decision(empty, 'approve', '', 'img')
    with pytest.raises(ValueError):
        workflow.review_decision(labeled, 'approve_empty', '', 'img')
    approved = workflow.review_decision(empty, 'approve_empty', '', 'img')
    assert approved['status'] == 'approved' and approved['negative']
    fixes = workflow.review_decision(empty, 'needs_fixes', '', 'img')
    assert fixes['status'] == 'needs work' and not fixes['negative']
    assert empty['status'] == 'in progress', 'decisions must not mutate the input state'


def test_mark_no_objects_requires_an_empty_image():
    with pytest.raises(ValueError):
        workflow.mark_no_objects(item('unstarted', objects=[{'id': 'a'}])['state'])
    marked = workflow.mark_no_objects(item('unstarted')['state'])
    assert marked['negative'] and marked['status'] == 'in progress'


def test_next_class_color_skips_used_colors():
    assert workflow.next_class_color([{'color': '#0d9488'}]) == '#E11D48'


def test_display_overlay_preserves_holes():
    mask = np.zeros((20, 20), bool)
    mask[2:18, 2:18] = True
    mask[8:12, 8:12] = False
    objects = [{'id': 'a', 'class_id': 1, 'mask': encode_mask(mask)}]
    layer = overlay((20, 20, 3), objects, {1: '#FF0000'})
    assert layer[10, 10, 3] == 0 and tuple(layer[3, 3]) == (255, 0, 0, 255)
    image = np.zeros((20, 20, 3), 'uint8')
    blended = composite(image, objects, {1: '#FF0000'}, opacity=0.5)
    assert blended[10, 10, 0] == 0 and blended[3, 3, 0] == 128
    outlined = composite(image, objects, {1: '#FF0000'}, opacity=0.0, outline=True)
    assert outlined[2, 10, 0] == 255 and outlined[0, 0, 0] == 0
