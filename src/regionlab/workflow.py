"""Plain-language workflow guidance. No Streamlit imports; stored values are unchanged."""
import copy

STATUSES = ('unstarted', 'in progress', 'needs work', 'approved', 'excluded')

# Display language for the stored review status values.
STATUS = {
    'unstarted': {'label': 'Not started', 'color': 'gray', 'icon': ':material/radio_button_unchecked:',
                  'description': 'No labels yet.'},
    'in progress': {'label': 'To review', 'color': 'violet', 'icon': ':material/rate_review:',
                    'description': 'Has labels, or is marked as having no objects. Waiting for review.'},
    'needs work': {'label': 'Needs fixes', 'color': 'orange', 'icon': ':material/build:',
                   'description': 'Sent back by review, or rotated or cropped after labeling.'},
    'approved': {'label': 'Approved', 'color': 'green', 'icon': ':material/check_circle:',
                 'description': 'Included in dataset exports.'},
    'excluded': {'label': 'Excluded', 'color': 'red', 'icon': ':material/block:',
                 'description': 'Left out of dataset exports.'},
}

TO_LABEL = ('unstarted', 'needs work')
TO_REVIEW = ('in progress',)

STEPS = [
    {'key': 'import', 'number': 1, 'title': 'Import images', 'icon': ':material/add_photo_alternate:',
     'page': 'app_pages/import_images.py',
     'description': 'Copy images into this project, or delete ones you no longer need under Manage images. '
                    'Your original files and folders are never changed.'},
    {'key': 'classes', 'number': 2, 'title': 'Classes', 'icon': ':material/label:',
     'page': 'app_pages/classes.py',
     'description': 'Name the kinds of regions you label. Optional: every project starts with one class, object.'},
    {'key': 'annotate', 'number': 3, 'title': 'Annotate', 'icon': ':material/draw:',
     'page': 'app_pages/annotate.py',
     'description': 'Draw objects and regions on each image. Every completed edit saves automatically.'},
    {'key': 'review', 'number': 4, 'title': 'Review', 'icon': ':material/fact_check:',
     'page': 'app_pages/review.py',
     'description': 'Check each labeled image. Approve it for export, or send it back for fixes.'},
    {'key': 'export', 'number': 5, 'title': 'Export dataset', 'icon': ':material/deployed_code:',
     'page': 'app_pages/export.py',
     'description': 'Package approved images and labels into train, validation, and test sets.'},
]
STEP = {s['key']: s for s in STEPS}

# Distinct overlay colors that stay visible on typical photos.
CLASS_COLORS = ['#0D9488', '#E11D48', '#F59E0B', '#2563EB', '#7C3AED',
                '#16A34A', '#DB2777', '#EA580C', '#0891B2', '#65A30D']


def status_of(state):
    return STATUS[state['status']]


def in_queue(state, statuses):
    return statuses is None or state['status'] in statuses


def summarize(items, releases=0, classes=None):
    counts = {s: 0 for s in STATUSES}
    negatives = 0
    for item in items:
        state = item['state']
        counts[state['status']] += 1
        negatives += state['status'] == 'approved' and state['negative']
    return {'total': len(items), 'counts': counts, 'approved': counts['approved'],
            'excluded': counts['excluded'], 'negatives': negatives,
            'to_label': sum(counts[s] for s in TO_LABEL), 'to_review': sum(counts[s] for s in TO_REVIEW),
            'releases': releases, 'classes': len(classes or [])}


def next_step(summary):
    """The earliest step that still has work, or None when everything is done."""
    if not summary['total']:
        return 'import'
    if summary['to_label']:
        return 'annotate'
    if summary['to_review']:
        return 'review'
    if summary['approved'] and not summary['releases']:
        return 'export'
    return None


def step_done(key, summary):
    if key == 'import':
        return summary['total'] > 0
    if key == 'classes':
        return summary['classes'] > 1
    if key == 'annotate':
        return summary['total'] > 0 and not summary['to_label']
    if key == 'review':
        return summary['total'] > 0 and not summary['to_label'] and not summary['to_review']
    return summary['releases'] > 0


def next_class_color(classes):
    used = {c['color'].upper() for c in classes}
    for color in CLASS_COLORS:
        if color.upper() not in used:
            return color
    return CLASS_COLORS[len(classes) % len(CLASS_COLORS)]


def mark_no_objects(state):
    """Annotator's explicit statement that an image has nothing to label."""
    if state['objects']:
        raise ValueError('Delete the labels before marking this image as having no objects.')
    changed = copy.deepcopy(state)
    changed.update(negative=True, status='in progress')
    return changed


def review_decision(state, decision, group, image_id):
    """New state for a reviewer's decision. Project.save still validates it."""
    changed = copy.deepcopy(state)
    changed['group'] = group.strip() or image_id
    if decision == 'approve':
        if not changed['objects']:
            raise ValueError('This image has no labels. Use Approve as empty image to confirm it has no objects.')
        changed['status'] = 'approved'
    elif decision == 'approve_empty':
        if changed['objects']:
            raise ValueError('This image has labels, so it cannot be approved as empty.')
        changed.update(negative=True, status='approved')
    elif decision == 'needs_fixes':
        changed.update(negative=False, status='needs work')
    elif decision == 'exclude':
        changed['status'] = 'excluded'
    else:
        raise ValueError(f'Unknown review decision: {decision}')
    return changed
