"""Full-resolution segmentation of many images: the production run for settings found on shrunken copies.

Settings come from notebooks/leaf_segmentation.ipynb or from Annotate > Label automatically > Save for a
full-resolution run. The source is a RegionLab project, whose full-size originals are read with each image's
rotations, flips, and crops replayed, or a folder of images. Sources are only read: nothing is written to the
project database, the originals, or a source folder.

Outputs, in the output folder:
  labels/<name>.png    16-bit instance label map at full resolution: 0 is background, n is object n
  previews/<name>.jpg  reduced overlay for checking by eye
  objects.csv          one row per object, in full-resolution pixels
  manifest.json        settings, versions, and one record per image; rerunning skips finished images
"""
from __future__ import annotations
import argparse
import csv
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from . import __version__, segment, workflow
from .project import Project, working_size
from .vision import apply_transform

PREVIEW_SIDE = 2048
DEFAULT_STATUSES = tuple(s for s in workflow.STATUSES if s != 'excluded')


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 24), b''):
            digest.update(block)
    return digest.hexdigest()


def native_geometry(width, height, state):
    """Return Prepare steps in original pixels and the final prepared (width, height)."""
    if (state.get('source_width', width), state.get('source_height', height)) != (width, height):
        raise ValueError(f"The original is {width} × {height}, but the project recorded "
                         f"{state['source_width']} × {state['source_height']}.")
    work_w, work_h = working_size(width, height, state.get('scale', 1.0))
    steps = []
    for step in state['transforms']:
        kind, bounds = step['kind'], step.get('bounds')
        if kind == 'Crop':
            x1, y1, x2, y2 = bounds
            fx, fy = width / work_w, height / work_h
            bounds = [round(x1 * fx), round(y1 * fy), min(width, round(x2 * fx)), min(height, round(y2 * fy))]
            work_w, work_h = x2 - x1, y2 - y1
            width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
        elif kind in ('Rotate left', 'Rotate right'):
            work_w, work_h = work_h, work_w
            width, height = height, width
        steps.append({**step, 'bounds': bounds})
    if (work_w, work_h) != (state['width'], state['height']):
        raise ValueError(f"Replaying the image's rotations and crops gives a {work_w} × {work_h} working copy, "
                         f"but the project has {state['width']} × {state['height']}.")
    return steps, (width, height)


def native_transforms(width, height, state):
    return native_geometry(width, height, state)[0]


def replay(image, state):
    """Replay Prepare steps at full resolution on the oriented original."""
    for step in native_transforms(image.shape[1], image.shape[0], state):
        image = apply_transform(image, step['kind'], step['bounds'])
    return np.ascontiguousarray(image)


def project_jobs(project, statuses=DEFAULT_STATUSES):
    """One job per project image with a status in statuses, in project order."""
    jobs = []
    for item in project.images():
        state = item['state']
        if state['status'] not in statuses:
            continue
        path = project.root / item['original']
        jobs.append({'key': item['id'], 'name': item['name'], 'output': f"{Path(item['name']).stem}_{item['id'][:8]}",
                     'source': item['original'], 'path': path, 'expected_sha256': item['hash'],
                     'status': state['status'], 'negative': state['negative'], 'transforms': state['transforms'],
                     'load': lambda path=path, state=state: replay(segment.load(path), state)})
    return jobs


def folder_jobs(folder, recursive=False):
    """One job per image file in folder."""
    folder = Path(folder)
    jobs = []
    for path in segment.find_images(folder, recursive):
        relative = path.relative_to(folder).as_posix()
        jobs.append({'key': relative, 'name': path.name, 'output': relative.replace('/', '__'), 'source': relative,
                     'path': path, 'load': lambda path=path: segment.load(path)})
    return jobs


def label_map(result):
    """Full-size 16-bit map of object numbers; 0 is background, including every kept hole."""
    if len(result.objects) > np.iinfo(np.uint16).max:
        raise ValueError('More than 65,535 objects: a 16-bit label map cannot hold them.')
    labels = np.zeros(result.shape, np.uint16)
    for o in result.objects:
        window = labels[o['y']:o['y'] + o['h'], o['x']:o['x'] + o['w']]
        if window[o['mask']].any():
            raise ValueError('Objects overlap; a label map cannot hold them.')
        window[o['mask']] = o['id']
    return labels


def _write_image(path, array, params=()):
    partial = path.with_name(path.stem + '.partial' + path.suffix)
    if not cv2.imwrite(str(partial), array, list(params)):
        raise OSError(f'Could not write {path}')
    partial.replace(path)


def _write_text(path, text):
    partial = path.with_name(path.name + '.partial')
    partial.write_text(text)
    partial.replace(path)


def _write_csv(path, manifest):
    fields = ['image', 'source', 'object', 'area_px'] + (['area_cm2'] if manifest['px_per_cm'] else []) + \
        ['holes', 'hole_area_px', 'hole_percent', 'largest_hole_percent', 'filled_px', 'x', 'y', 'width', 'height',
         'cutoff']
    partial = path.with_name(path.name + '.partial')
    with open(partial, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for record in manifest['images'].values():
            for row in record.get('objects', []):
                writer.writerow({'image': record['name'], 'source': record['source'], **row,
                                 'cutoff': record['cutoff']})
    partial.replace(path)


def _now():
    return datetime.datetime.now().isoformat(timespec='seconds')


def run(jobs, settings, out, *, source=None, settings_file=None, px_per_cm=None, overwrite=False, previews=True,
        known=None, log=print):
    """Segment every job at full resolution and write the outputs. Returns (manifest, number of failures).

    An existing output folder is resumed: finished images whose source and transforms are unchanged are
    skipped. Results made with other settings are kept unless overwrite is set. When known is given (the IDs
    of every image in the project), results for images since deleted from the project are removed.
    """
    settings = segment.check(settings)
    out = Path(out)
    manifest_path = out / 'manifest.json'
    manifest = None
    if manifest_path.exists() and not overwrite:
        manifest = json.loads(manifest_path.read_text())
        if segment.check(manifest['settings']) != settings or manifest.get('px_per_cm') != px_per_cm:
            raise ValueError(f'{out} holds results made with other settings. Choose another output folder, '
                             'or pass --overwrite to replace them.')
    if manifest is None:
        manifest = {'regionlab': __version__, 'settings': settings, 'settings_file': settings_file,
                    'source': str(source) if source else None, 'px_per_cm': px_per_cm, 'created': _now(),
                    'images': {}}
    (out / 'labels').mkdir(parents=True, exist_ok=True)
    if previews:
        (out / 'previews').mkdir(exist_ok=True)

    def save():
        manifest['updated'] = _now()
        _write_text(manifest_path, json.dumps(manifest, indent=1) + '\n')
        _write_csv(out / 'objects.csv', manifest)

    gone = [key for key in manifest['images'] if known is not None and key not in known]
    for key in gone:
        record = manifest['images'].pop(key)
        for kind in ('labels', 'preview'):
            path = (out / record[kind]).resolve() if record.get(kind) else None
            if path and path.parent in ((out / 'labels').resolve(), (out / 'previews').resolve()):
                path.unlink(missing_ok=True)
    if gone:
        save()
        log(f"Removed results for {len(gone)} {'image' if len(gone) == 1 else 'images'} deleted from the project.")
    failures = 0
    for number, job in enumerate(jobs, 1):
        prefix = f"[{number}/{len(jobs)}] {job['name']}"
        if job.get('negative'):
            record = {'name': job['name'], 'source': job['source'], 'skipped': 'marked as having no objects'}
            log(f'{prefix}: skipped, marked as having no objects')
        else:
            started = time.perf_counter()
            try:
                digest = sha256(job['path'])
                if job.get('expected_sha256') and digest != job['expected_sha256']:
                    raise ValueError('The original no longer matches the file imported into the project.')
                done = manifest['images'].get(job['key'], {})
                if done.get('source_sha256') == digest and done.get('transforms') == job.get('transforms') \
                        and (out / done['labels']).exists() and (not previews or done.get('preview')):
                    log(f'{prefix}: already done')
                    continue
                image = job['load']()
                result = segment.segment(image, settings)
                labels = f"labels/{job['output']}.png"
                _write_image(out / labels, label_map(result))
                preview = None
                if previews:
                    preview = f"previews/{job['output']}.jpg"
                    shown = segment.shrink(segment.draw(image, result), PREVIEW_SIDE)[0]
                    _write_image(out / preview, cv2.cvtColor(shown, cv2.COLOR_RGB2BGR), (cv2.IMWRITE_JPEG_QUALITY, 85))
                record = {'name': job['name'], 'source': job['source'], 'source_sha256': digest,
                          'status': job.get('status'), 'transforms': job.get('transforms'),
                          'width': image.shape[1], 'height': image.shape[0], 'cutoff': result.cutoff,
                          'counts': result.counts(), 'notes': result.notes, 'labels': labels, 'preview': preview,
                          'seconds': round(time.perf_counter() - started, 1), 'objects': result.table(px_per_cm)}
                del image, result
                log(f"{prefix}: {record['counts']['objects']} objects, cutoff {record['cutoff']}, "
                    f"{record['seconds']} s")
            except (OSError, ValueError, cv2.error, MemoryError) as exc:
                failures += 1
                record = {'name': job['name'], 'source': job['source'], 'error': f'{type(exc).__name__}: {exc}'}
                log(f"{prefix}: FAILED. {record['error']}")
        manifest['images'][job['key']] = record
        save()
    return manifest, failures


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='regionlab segment', description='Segment images at full resolution with settings saved by the '
        'notebook or by Annotate > Label automatically. Sources are only read.')
    parser.add_argument('source', help='a RegionLab project folder, or a folder of images')
    parser.add_argument('--settings', required=True, help='settings JSON from the notebook or the app')
    parser.add_argument('--out', help='output folder; for a project the default is <project>/fullres/<settings '
                        'file name>; required for a folder of images')
    parser.add_argument('--status', nargs='+', choices=workflow.STATUSES, default=list(DEFAULT_STATUSES),
                        help='project images to include, by review status (default: all but excluded)')
    parser.add_argument('--recursive', action='store_true', help='include subfolders of a folder of images')
    parser.add_argument('--px-per-cm', type=float, help='add areas in cm² using this many pixels per centimeter')
    parser.add_argument('--limit', type=int, help='process only the first N images, to try the settings')
    parser.add_argument('--no-previews', action='store_true', help='skip the reduced overlay images')
    parser.add_argument('--overwrite', action='store_true', help='replace results made with other settings')
    args = parser.parse_args(argv)

    source = Path(args.source).expanduser().resolve()
    settings_path = Path(args.settings).expanduser()
    try:
        if args.px_per_cm is not None and not args.px_per_cm > 0:
            raise ValueError('--px-per-cm must be above 0.')
        settings = segment.load_settings(settings_path)
        known = None
        if (source / 'project.sqlite3').is_file():
            project = Project(source)
            jobs = project_jobs(project, args.status)
            known = {item['id'] for item in project.images()}
            out = Path(args.out).expanduser().resolve() if args.out else source / 'fullres' / settings_path.stem
            for kept in (source / 'originals', source / 'working'):
                if out == kept or kept in out.parents:
                    raise ValueError(f'Choose an output folder outside {kept}.')
        elif source.is_dir():
            if not args.out:
                raise ValueError('Choose an output folder with --out. The image folder is never written to.')
            out = Path(args.out).expanduser().resolve()
            if out == source or source in out.parents:
                raise ValueError('Choose an output folder outside the image folder. Source folders are never '
                                 'written to.')
            jobs = folder_jobs(source, args.recursive)
        else:
            raise ValueError(f'Not a RegionLab project or a folder: {source}')
        jobs = jobs[:args.limit] if args.limit else jobs
        if not jobs:
            raise ValueError('No images to process.')
        print(f'{len(jobs)} images from {source}\nresults in {out}')
        manifest, failures = run(jobs, settings, out, source=source, settings_file=settings_path.name,
                                 px_per_cm=args.px_per_cm, overwrite=args.overwrite, previews=not args.no_previews,
                                 known=known)
    except (ValueError, OSError) as exc:
        print(f'regionlab segment: {exc}', file=sys.stderr)
        return 2
    objects = sum(r.get('counts', {}).get('objects', 0) for r in manifest['images'].values())
    print(f"Done: {len(manifest['images'])} images, {objects} objects, {failures} failed. "
          f"See {out / 'objects.csv'} and {out / 'manifest.json'}.")
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
