"""Threshold segmentation with tunable settings, for notebooks and batch runs.

Settings are in full-resolution pixels, so values found on a reduced preview carry over to the
full image. With the gray channel and no blur, opening, closing, region of interest, or
small-hole filling, segment() keeps the same objects as Annotate > Label automatically
(vision.regions). Holes are kept unless a fill setting asks otherwise. No Streamlit or plotting
imports; source images are only read.
"""
from __future__ import annotations
import datetime
import json
import math
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
from . import __version__
from .vision import greenness, hole_percents, holes

SUFFIXES = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')  # the formats Import images accepts

CHANNELS = {
    'gray': 'Brightness, as the Threshold tool uses. Leaves are darker than white paper, and so are '
            'labels, lines, shadows, and dark surroundings.',
    'excess_green': 'Greenness, 2G - R - B scaled to 0-255 (127 is neutral). Leaves are higher than paper, '
                    'labels, rulers, and shadows.',
    'saturation': 'Color strength (HSV saturation). Leaves are higher than white and gray. Unreliable on black or '
                  'very dark backgrounds, where sensor noise reads as strong color.',
    'lab_a': 'Green to red (CIELAB a*, 128 is neutral). Green leaves are lower; red markers are higher.',
}
# The side of the cutoff that green leaves fall on in each channel.
LEAVES_DARKER = {'gray': True, 'excess_green': False, 'saturation': False, 'lab_a': True}

DEFAULTS = {
    'channel': 'gray',        # one of CHANNELS
    'darker': True,           # objects are at or below the cutoff (True) or above it (False)
    'cutoff': 'otsu',         # 'otsu' (per image) or a whole number 0-255
    'blur_sigma': 0.0,        # Gaussian blur before thresholding, full-res px; 0 = off
    'open_radius': 0,         # opening removes specks and threads thinner than about 2r, full-res px
    'close_radius': 0,        # closing bridges gaps narrower than about 2r; it also closes small holes
    'roi': None,              # (x, y, width, height) in full-res px to look inside, or None for the whole image
    'min_area': 500,          # regions smaller than this many full-res px are ignored
    'skip_edges': True,       # ignore regions touching the image (or ROI) edge
    'largest_only': False,    # keep only the largest region
    'fill_holes': False,      # Flash fill: fill every enclosed hole
    'fill_hole_percent': 0,   # fill only holes up to this % of their object (object plus holes); 0 = off
    'fill_small_holes': 0,    # fill only holes smaller than this many full-res px; 0 = off
}
REASONS = ('kept', 'small', 'edge', 'not largest')
STRIP = 2048  # rows per strip when computing a channel, to bound memory on very large images


def check(settings):
    """Settings with defaults filled in. Raises ValueError for unknown names or bad values."""
    unknown = set(settings) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown setting {", ".join(sorted(unknown))}. Known settings: {", ".join(DEFAULTS)}.')
    s = {**DEFAULTS, **settings}
    if s['channel'] not in CHANNELS:
        raise ValueError(f"channel must be one of {', '.join(CHANNELS)} (got {s['channel']!r}).")
    for name in ('darker', 'skip_edges', 'largest_only', 'fill_holes'):
        if not isinstance(s[name], (bool, np.bool_)):
            raise ValueError(f'{name} must be True or False (got {s[name]!r}).')
        s[name] = bool(s[name])
    if s['cutoff'] != 'otsu':
        s['cutoff'] = _whole(s['cutoff'], 'cutoff', 255, "cutoff must be 'otsu' or a whole number 0-255")
    sigma = s['blur_sigma']
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float, np.integer, np.floating)) \
            or not math.isfinite(sigma) or sigma < 0:
        raise ValueError(f'blur_sigma must be a number of pixels, 0 or more (got {sigma!r}).')
    s['blur_sigma'] = float(sigma)
    percent = s['fill_hole_percent']
    if isinstance(percent, bool) or not isinstance(percent, (int, float, np.integer, np.floating)) \
            or not math.isfinite(percent) or not 0 <= percent <= 100:
        raise ValueError(f'fill_hole_percent must be a percentage from 0 to 100 (got {percent!r}).')
    s['fill_hole_percent'] = float(percent)
    for name in ('open_radius', 'close_radius', 'min_area', 'fill_small_holes'):
        s[name] = _whole(s[name], name)
    if s['roi'] is not None:
        roi = s['roi']
        if not isinstance(roi, (list, tuple)) or len(roi) != 4:
            raise ValueError(f'roi must be (x, y, width, height) or None (got {roi!r}).')
        x, y, w, h = (_whole(v, 'roi') for v in roi)
        if not (w and h):
            raise ValueError('roi width and height must be above 0.')
        s['roi'] = (x, y, w, h)
    return s


def _whole(value, name, maximum=None, message=None):
    ok = not isinstance(value, bool) and isinstance(value, (int, np.integer)) and value >= 0 \
        and (maximum is None or value <= maximum)
    if not ok:
        raise ValueError(f'{message or name + " must be a whole number of pixels, 0 or more"} (got {value!r}).')
    return int(value)


# Reading images. Orientation and color conversion match Project.import_image, so coordinates and
# pixels match the working image RegionLab would store.

def find_images(folder, recursive=False):
    """Image files in folder, sorted. Read-only."""
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise ValueError(f'Not a folder: {folder}')
    found = folder.rglob('*') if recursive else folder.iterdir()
    return sorted(p for p in found if p.is_file() and p.suffix.lower() in SUFFIXES and not p.name.startswith('.'))


def _oriented_size(source):
    """Width and height as displayed, without decoding. Newer Pillow already reports TIFFs this way."""
    width, height = source.size
    if source.getexif().get(0x0112) not in (5, 6, 7, 8):
        return width, height
    stored = getattr(source, 'tag_v2', {})  # TIFF ImageWidth (256) and ImageLength (257) as stored
    if (stored.get(256), stored.get(257)) == (height, width):
        return width, height
    return height, width


def _problem(source):
    if getattr(source, 'n_frames', 1) != 1:
        return 'Multi-page images are not supported.'
    if source.mode not in ('RGB', 'RGBA', 'L', 'P'):
        return f'{source.mode} image: use 8-bit RGB; high-bit-depth images need explicit conversion.'
    return None


def describe(path):
    """Size and format from the file header, without decoding pixels. Never raises for a bad file."""
    path = Path(path)
    row = {'name': path.name, 'file_mb': round(path.stat().st_size / 2**20, 1)}
    try:
        with Image.open(path) as source:
            width, height = _oriented_size(source)
            dpi = source.info.get('dpi')
            row.update(width=width, height=height, megapixels=round(width * height / 1e6, 1), mode=source.mode,
                       file_dpi=round(float(dpi[0]), 1) if dpi else None, problem=_problem(source))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        row['problem'] = f'{type(exc).__name__}: {exc}'
    return row


def _rgb_array(source):
    # Same steps and order as Project.import_image (orient, then convert), with fewer full-size copies.
    ImageOps.exif_transpose(source, in_place=True)
    array = np.asarray(source if source.mode == 'RGB' else source.convert('RGB'))
    return array if array.flags.writeable else array.copy()


def load(path):
    """Full-resolution RGB pixels, oriented as Import images stores the working copy."""
    with Image.open(path) as source:
        if problem := _problem(source):
            raise ValueError(f'{Path(path).name}: {problem}')
        return _rgb_array(source)


def _size_for(width, height, side):
    scale = min(1.0, side / max(width, height))
    return scale, (max(1, round(width * scale)), max(1, round(height * scale)))


def shrink(image, side=2048):
    """A copy whose long side is at most side, and its scale (preview px per full-res px)."""
    height, width = image.shape[:2]
    scale, size = _size_for(width, height, side)
    if scale == 1:
        return image, 1.0
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def load_preview(path, side=2048):
    """A reduced copy of an image file and its scale. JPEGs decode at reduced size, which is much faster."""
    with Image.open(path) as source:
        if problem := _problem(source):
            raise ValueError(f'{Path(path).name}: {problem}')
        width, height = _oriented_size(source)
        scale, size = _size_for(width, height, side)
        if scale < 1:
            source.draft(None, (math.ceil(source.width * scale), math.ceil(source.height * scale)))
        image = _rgb_array(source)
    if (image.shape[1], image.shape[0]) != size:
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return image, scale


# Segmentation.

def channel(image, name='gray'):
    """One 8-bit channel of an RGB image; see CHANNELS. Computed in strips to bound memory."""
    if name not in CHANNELS:
        raise ValueError(f"channel must be one of {', '.join(CHANNELS)} (got {name!r}).")
    out = np.empty(image.shape[:2], np.uint8)
    for y in range(0, image.shape[0], STRIP):
        part = np.ascontiguousarray(image[y:y + STRIP])
        if name == 'gray':
            out[y:y + STRIP] = cv2.cvtColor(part, cv2.COLOR_RGB2GRAY)
        elif name == 'saturation':
            out[y:y + STRIP] = cv2.cvtColor(part, cv2.COLOR_RGB2HSV)[..., 1]
        elif name == 'lab_a':
            out[y:y + STRIP] = cv2.cvtColor(part, cv2.COLOR_RGB2LAB)[..., 1]
        else:
            out[y:y + STRIP] = greenness(part)  # the formula the app's canvas uses too
    return out


def otsu(values):
    """Otsu's cutoff for 8-bit values, as vision.otsu computes it for gray."""
    return int(cv2.threshold(np.ascontiguousarray(values), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0])


def roi_bounds(roi, scale, width, height):
    """(x1, y1, x2, y2) of the region of interest in this image's pixels, clipped to the image."""
    if roi is None:
        return 0, 0, width, height
    x, y, w, h = (v * scale for v in roi)
    x1, y1 = min(width - 1, max(0, round(x))), min(height - 1, max(0, round(y)))
    return x1, y1, max(x1 + 1, min(width, round(x + w))), max(y1 + 1, min(height, round(y + h)))


@dataclass
class Segmentation:
    """Objects found in one image. Coordinates are in the segmented image's pixels (see scale)."""
    settings: dict
    scale: float           # segmented-image px per full-res px; 1 for a full-resolution run
    shape: tuple           # (height, width) of the segmented image
    cutoff: int            # the cutoff used, after Otsu
    objects: list          # kept objects: id, label, x, y, w, h, area, holes, hole_area, filled, mask (crop),
                           # and hole_sizes: (percent of the object, filled) for every enclosed hole
    stats: np.ndarray      # x, y, w, h, area per thresholded region (row n-1 is label n)
    reasons: np.ndarray    # index into REASONS per region
    labels: np.ndarray     # region label per pixel; 0 is background
    roi: tuple             # (x1, y1, x2, y2) actually used
    notes: list            # settings this resolution cannot show

    def counts(self):
        found = {r: int((self.reasons == n).sum()) for n, r in enumerate(REASONS)}
        found['objects'] = found.pop('kept')
        return found

    def table(self, px_per_cm=None):
        """One row per object in full-resolution pixels (estimates when segmented on a preview)."""
        k = 1 / self.scale
        rows = []
        for o in self.objects:
            kept = [size for size, filled in o['hole_sizes'] if not filled]
            row = {'object': o['id'], 'area_px': round(o['area'] * k * k), 'holes': o['holes'],
                   'hole_area_px': round(o['hole_area'] * k * k),
                   'hole_percent': round(100 * o['hole_area'] / (o['area'] + o['hole_area']), 3),
                   'largest_hole_percent': round(max(kept, default=0), 3), 'filled_px': round(o['filled'] * k * k),
                   'x': round(o['x'] * k), 'y': round(o['y'] * k), 'width': round(o['w'] * k),
                   'height': round(o['h'] * k)}
            if px_per_cm:
                row['area_cm2'] = round(row['area_px'] / px_per_cm ** 2, 3)
            rows.append(row)
        return rows

    def regions(self):
        """Every thresholded region: full-resolution area and why it was kept or dropped."""
        return {'area_px': self.stats[:, 4] / self.scale ** 2, 'reason': np.array(REASONS)[self.reasons]}

    def full_masks(self):
        """Full-size boolean mask per object, ready for vision.apply_mask. Full-resolution runs only."""
        if self.scale != 1:
            raise ValueError('Masks for RegionLab must come from a full-resolution run (scale 1).')
        for o in self.objects:
            mask = np.zeros(self.shape, bool)
            mask[o['y']:o['y'] + o['h'], o['x']:o['x'] + o['w']] = o['mask']
            yield mask


def segment(image, settings, scale=1.0):
    """Objects in an RGB image. Pass the scale from load_preview or shrink when image is a preview."""
    s = check(settings)
    notes = []
    height, width = image.shape[:2]
    values = channel(image, s['channel'])
    sigma = s['blur_sigma'] * scale
    if sigma >= 0.3:
        values = cv2.GaussianBlur(values, (0, 0), sigma)
    elif s['blur_sigma']:
        notes.append(f"blur_sigma {s['blur_sigma']:g} is too small to show at this resolution.")
    x1, y1, x2, y2 = roi_bounds(s['roi'], scale, width, height)
    inside = values[y1:y2, x1:x2]
    cutoff = otsu(inside) if s['cutoff'] == 'otsu' else s['cutoff']
    part = ((inside <= cutoff) if s['darker'] else (inside > cutoff)).astype(np.uint8)
    for name, operation in (('open_radius', cv2.MORPH_OPEN), ('close_radius', cv2.MORPH_CLOSE)):
        radius = round(s[name] * scale)
        if radius:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
            part = cv2.morphologyEx(part, operation, kernel)
        elif s[name]:
            notes.append(f'{name} {s[name]} is under one pixel at this resolution; check it at full resolution.')
    mask = np.zeros((height, width), np.uint8)
    mask[y1:y2, x1:x2] = part
    del values, inside, part
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    del mask
    stats = stats[1:].astype(np.int64)
    x, y, w, h, area = stats.T
    small = area < max(1, s['min_area'] * scale * scale)
    edge = ~small & s['skip_edges'] & ((x <= x1) | (y <= y1) | (x + w >= x2) | (y + h >= y2))
    reasons = np.where(small, 1, np.where(edge, 2, 0))
    if s['largest_only'] and (reasons == 0).any():
        kept = np.flatnonzero(reasons == 0)
        reasons[kept[kept != kept[np.argmax(area[kept])]]] = 3  # argmax takes the first, as vision.regions does
    keep = np.zeros(count, bool)
    keep[1:] = reasons == 0
    objects = []
    for number, label in enumerate(np.flatnonzero(keep), 1):
        ox, oy, ow, oh, _ = (int(v) for v in stats[label - 1])
        window = labels[oy:oy + oh, ox:ox + ow]
        own = window == label
        enclosed = holes(own)
        hole_labels, percents = hole_percents(own, enclosed)
        areas = np.bincount(hole_labels.ravel(), minlength=len(percents) + 1)[1:]
        # A hole is filled by Flash fill, by the percent limit (as the app's limit), or by the pixel limit.
        chosen = s['fill_holes'] | (percents <= s['fill_hole_percent']) \
            | (areas < s['fill_small_holes'] * scale * scale)
        fill = np.isin(hole_labels, np.flatnonzero(chosen) + 1) if chosen.any() else np.zeros_like(own)
        fill = fill & ~(keep[window] & (window != label))  # never take another object's pixels
        result = own | fill
        remaining = enclosed & ~fill
        objects.append({'id': number, 'label': int(label), 'x': ox, 'y': oy, 'w': ow, 'h': oh,
                        'area': int(result.sum()), 'mask': result, 'filled': int(fill.sum()),
                        'holes': cv2.connectedComponents(remaining.astype(np.uint8), connectivity=4)[0] - 1,
                        'hole_area': int(remaining.sum()),
                        'hole_sizes': sorted(zip(percents.round(4).tolist(), chosen.tolist()), reverse=True)})
    return Segmentation(s, scale, (height, width), cutoff, objects, stats, reasons, labels, (x1, y1, x2, y2), notes)


# Drawing, for checking results by eye. Returns RGB arrays; plotting is left to the caller.

COLORS = {'kept': '#0D9488', 'small': '#F59E0B', 'edge': '#E11D48', 'not largest': '#2563EB'}


def _rgb(color):
    color = color.lstrip('#')
    return np.array([int(color[n:n + 2], 16) for n in (0, 2, 4)], np.float32)


def draw(image, seg, box=None, thickness=None, numbers=True, opacity=0.4):
    """image (the segmented one) with kept objects filled and outlined, dropped regions tinted by reason.

    box is (x, y, width, height) in the segmented image's pixels; the result is that window.
    """
    if image.shape[:2] != seg.shape:
        raise ValueError('Draw on the image that was segmented: the sizes differ.')
    height, width = seg.shape
    x0, y0, x1, y1 = (0, 0, width, height) if box is None else roi_bounds(box, 1, width, height)
    view = np.array(image[y0:y1, x0:x1, :3], np.uint8)
    thickness = thickness or max(1, round(max(view.shape[:2]) / 700))

    def tint(pixels, color):
        return (pixels * (1 - opacity) + _rgb(color) * opacity).round().astype(np.uint8)

    code = np.zeros(len(seg.reasons) + 1, np.uint8)
    code[1:] = seg.reasons
    window = code[seg.labels[y0:y1, x0:x1]]
    for n, reason in enumerate(REASONS[1:], 1):
        chosen = window == n
        if chosen.any():
            view[chosen] = tint(view[chosen], COLORS[reason])
    font = max(0.5, max(view.shape[:2]) / 1600)
    for o in seg.objects:
        ax1, ay1 = max(o['x'], x0), max(o['y'], y0)
        ax2, ay2 = min(o['x'] + o['w'], x1), min(o['y'] + o['h'], y1)
        if ax1 >= ax2 or ay1 >= ay2:
            continue
        mask = o['mask'][ay1 - o['y']:ay2 - o['y'], ax1 - o['x']:ax2 - o['x']]
        part = view[ay1 - y0:ay2 - y0, ax1 - x0:ax2 - x0]
        part[mask] = tint(part[mask], COLORS['kept'])
        contours, _ = cv2.findContours(o['mask'].astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        offset = (o['x'] - x0, o['y'] - y0)
        cv2.drawContours(view, contours, -1, (30, 21, 48), thickness + 2, offset=offset)
        cv2.drawContours(view, contours, -1, (255, 255, 255), thickness, offset=offset)
        # The number sits on a dark label just above the object's topmost pixel, when that pixel is in view.
        tx, ty = o['x'] + int(np.flatnonzero(o['mask'][0])[0]) - x0, o['y'] - y0
        if numbers and 0 <= tx < view.shape[1] and 0 <= ty < view.shape[0]:
            text, weight = str(o['id']), max(1, round(font * 2))
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, weight)
            pad = max(2, round(th * 0.35))
            left = max(0, min(tx - tw // 2 - pad, view.shape[1] - tw - 2 * pad))
            bottom = min(view.shape[0], max(th + 2 * pad, ty - thickness - 2))
            cv2.rectangle(view, (left, bottom - th - 2 * pad), (left + tw + 2 * pad, bottom), (43, 29, 63), -1)
            cv2.putText(view, text, (left + pad, bottom - pad), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255),
                        weight, cv2.LINE_AA)
    return view


def zoom_boxes(seg, count=4, size=800):
    """Windows of size x size px at the tips of the largest objects, where thin parts and edges are hardest.

    Starts with the top, bottom, left, and right extremes of the largest object, then the next largest,
    skipping windows that would mostly repeat one already chosen. Returns (object id, (x, y, w, h)) pairs.
    """
    height, width = seg.shape
    boxes, centers = [], []
    for o in sorted(seg.objects, key=lambda o: -o['area']):
        contours, _ = cv2.findContours(o['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        points = np.concatenate(contours).reshape(-1, 2)
        extremes = [points[:, 1].argmin(), points[:, 1].argmax(), points[:, 0].argmin(), points[:, 0].argmax()]
        for px, py in points[extremes]:
            cx, cy = int(px) + o['x'], int(py) + o['y']
            if any(abs(cx - x) < size / 2 and abs(cy - y) < size / 2 for x, y in centers):
                continue
            centers.append((cx, cy))
            x = min(max(0, cx - size // 2), max(0, width - size))
            y = min(max(0, cy - size // 2), max(0, height - size))
            boxes.append((o['id'], (x, y, min(size, width), min(size, height))))
            if len(boxes) == count:
                return boxes
    return boxes


# Settings files and the matching app settings.

def save_settings(path, settings, images=(), notes=''):
    """Write checked settings, the image names they were tested on, and notes to a JSON file."""
    record = {'settings': check(settings), 'tested_on': [Path(p).name for p in images], 'notes': notes,
              'saved': datetime.datetime.now().isoformat(timespec='seconds'), 'regionlab': __version__}
    path = Path(path)
    path.write_text(json.dumps(record, indent=2) + '\n')
    return path


def load_settings(path):
    return check(json.loads(Path(path).read_text())['settings'])


def app_settings(settings):
    """The Annotate > Label automatically choices that match these settings, or None and the reasons.

    With Flash fill on, results also differ when one kept region lies inside another's hole: the app
    lets the filled object overlap it, segment() does not.
    """
    s = check(settings)
    green = s['channel'] == 'excess_green'
    reasons = []
    if s['channel'] not in ('gray', 'excess_green'):
        reasons.append(f"channel {s['channel']!r}: the app thresholds brightness or greenness only")
    elif green and s['darker']:
        reasons.append('greenness with darker True: the app picks objects greener than the threshold')
    reasons += [f'{name} {s[name]}: the app has no such setting'
                for name in ('blur_sigma', 'open_radius', 'close_radius', 'roi', 'fill_small_holes') if s[name]]
    if reasons:
        return None, reasons
    fill = 'off'
    if s['fill_holes'] or s['fill_hole_percent'] >= 100:
        fill = 'on, holes up to 100% of the object'
    elif s['fill_hole_percent']:
        fill = f"on, holes up to {s['fill_hole_percent']:g}% of the object"
    return {'Threshold on': 'Greenness' if green else 'Brightness',
            'Threshold': 'Auto (Otsu)' if s['cutoff'] == 'otsu' else s['cutoff'],
            **({} if green else {'Objects are': 'Darker objects' if s['darker'] else 'Lighter objects'}),
            'Flash fill holes': fill,
            'Regions': 'Largest only' if s['largest_only'] else 'Every region',
            'Ignore regions smaller than (pixels)': s['min_area'],
            'Skip regions touching the image edge': 'on' if s['skip_edges'] else 'off'}, []
