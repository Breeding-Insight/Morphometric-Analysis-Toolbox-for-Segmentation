"""Reviewed, grouped dataset releases, independent of MATS."""
import hashlib
import json
import random
import uuid
import zipfile
from pathlib import Path
import cv2
import numpy as np
from .project import decode_mask, png
from .resolution import native_annotation


def assign_splits(images, percentages, seed, frozen=None):
    if len(percentages) != 3 or sum(percentages) != 100 or min(percentages) < 0:
        raise ValueError('Train, validation, and test percentages must total 100.')
    frozen = dict(frozen or {})
    groups = sorted({item['state']['group'] for item in images})
    random.Random(seed).shuffle(groups)
    counts = dict.fromkeys(('train', 'val', 'test'), 0)
    sizes = {g: sum(i['state']['group'] == g for i in images) for g in groups}
    for group in groups:
        if group in frozen:
            counts[frozen[group]] += sizes[group]
    for group in groups:
        if group not in frozen:
            choices = [s for s,p in zip(counts, percentages) if p > 0]
            split = max(choices, key=lambda s: len(images) * percentages[list(counts).index(s)] / 100 - counts[s])
            frozen[group] = split
            counts[split] += sizes[group]
    return frozen, counts


def rle(mask):
    pixels = mask.T.reshape(-1).astype('uint8')
    ends = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    counts = np.diff(np.r_[0, ends, pixels.size]).tolist()
    if pixels[0]:
        counts.insert(0, 0)
    return {'size': list(mask.shape), 'counts': counts}


def export_dataset(project, format_name, percentages=(70,20,10), seed=42):
    items, classes = project.annotation_snapshot()
    images = [i for i in items if i['state']['status'] == 'approved']
    if not images:
        raise ValueError('Approve at least one image before exporting.')
    for item in images:
        project.validate(item['state'], classes=classes)
    with project.connect() as db:
        row = db.execute("SELECT value FROM settings WHERE key='splits'").fetchone()
    frozen = json.loads(row[0]) if row else {}
    # Once an image has been released, changing its group cannot move it across splits.
    with project.connect() as db:
        row = db.execute("SELECT value FROM settings WHERE key='image_splits'").fetchone()
    image_splits = json.loads(row[0]) if row else {}
    for item in images:
        if item['id'] in image_splits:
            group = item['state']['group']
            old = image_splits[item['id']]
            if group in frozen and frozen[group] != old:
                raise ValueError('A changed group crosses frozen splits. Restore the group or start a new project.')
            frozen[group] = old
    assignments, counts = assign_splits(images, percentages, seed, frozen)
    class_map = {c['id']: n for n,c in enumerate(classes)}
    release_id = uuid.uuid4().hex[:12]
    destination = project.root / 'exports' / f'regionlab_{release_id}.zip'
    temporary = destination.with_suffix('.partial')
    manifest = {'release': release_id, 'format': format_name, 'classes': classes,
                'seed': seed, 'percentages': percentages, 'counts': counts, 'images': []}
    coco = {s: {'images': [], 'annotations': [], 'categories': [
        {'id': c['id'], 'name': c['name']} for c in classes]} for s in counts}
    annotation_id = 0
    try:
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
            for index,item in enumerate(images, 1):
                state = item['state']
                split = assignments[state['group']]
                stem = item['id']
                if state.get('scale', 1.) < 1:
                    image, state = native_annotation(project, item)
                    image_data = png(image)
                    del image
                else:
                    image_data = (project.root / state['image']).read_bytes()
                archive.writestr(f'images/{split}/{stem}.png', image_data)
                entry = {'id': stem, 'source_name': item['name'], 'source_sha256': item['hash'],
                         'image_sha256': hashlib.sha256(image_data).hexdigest(),
                         'revision': item['revision'], 'group': state['group'], 'split': split,
                         'negative': state['negative'], 'objects': [],
                         'import_scale': state.get('import_scale', 1.),
                         'width': state['width'], 'height': state['height'], 'scale': state.get('scale', 1.0),
                         'source_width': state.get('source_width'), 'source_height': state.get('source_height'),
                         'transforms': state['transforms']}
                coco[split]['images'].append({'id': index, 'file_name': f'{stem}.png',
                    'width': state['width'], 'height': state['height']})
                lines = []
                for obj in state['objects']:
                    mask = decode_mask(obj['mask'])
                    x,y,w,h = cv2.boundingRect(mask.astype('uint8'))
                    annotation_id += 1
                    entry['objects'].append({'id': obj['id'], 'class_id': obj['class_id']})
                    if format_name == 'PNG masks':
                        archive.writestr(f'masks/{split}/{stem}/{obj["id"]}.png', png(mask.astype('uint8')*255))
                    elif format_name == 'YOLO detection':
                        lines.append(f'{class_map[obj["class_id"]]} {(x+w/2)/state["width"]:.8f} {(y+h/2)/state["height"]:.8f} {w/state["width"]:.8f} {h/state["height"]:.8f}')
                    elif format_name == 'YOLO segmentation':
                        contours, hierarchy = cv2.findContours(mask.astype('uint8'), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                        if len(contours) != 1 or hierarchy is None or len(contours[0]) < 3:
                            raise ValueError(f'{item["name"]}: YOLO cannot faithfully encode this object’s holes/disconnected parts. Choose COCO or PNG masks.')
                        points = contours[0].reshape(-1,2) / [state['width'],state['height']]
                        lines.append(str(class_map[obj['class_id']])+' '+' '.join(f'{v:.8f}' for v in points.flatten()))
                    if format_name == 'COCO segmentation':
                        coco[split]['annotations'].append({'id': annotation_id, 'image_id': index,
                            'category_id': obj['class_id'], 'segmentation': rle(mask), 'bbox': [x,y,w,h],
                            'area': int(mask.sum()), 'iscrowd': 0})
                if format_name.startswith('YOLO'):
                    archive.writestr(f'labels/{split}/{stem}.txt', '\n'.join(lines))
                manifest['images'].append(entry)
            if format_name == 'COCO segmentation':
                for split,data in coco.items():
                    archive.writestr(f'annotations/instances_{split}.json', json.dumps(data))
            if format_name.startswith('YOLO'):
                archive.writestr('data.yaml', 'train: images/train\nval: images/val\ntest: images/test\nnames: '+json.dumps([c['name'] for c in classes])+'\n')
            archive.writestr('manifest.json', json.dumps(manifest, indent=2))
        temporary.replace(destination)
        with project.connect() as db:
            db.execute('INSERT OR REPLACE INTO settings VALUES (?,?)', ('splits',json.dumps(assignments)))
            image_splits.update({i['id']: assignments[i['state']['group']] for i in images})
            db.execute('INSERT OR REPLACE INTO settings VALUES (?,?)', ('image_splits',json.dumps(image_splits)))
    finally:
        temporary.unlink(missing_ok=True)
    return destination, manifest
