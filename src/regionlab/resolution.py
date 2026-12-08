"""Open a reduced annotation revision on the prepared original's pixel grid."""
from math import isqrt

import cv2
from . import batch, segment
from .project import decode_mask, encode_mask


def native_annotation(project, item):
    """Return aligned RGB and annotation state without changing the saved revision."""
    state = item['state']
    path = project.root / item['original']
    if batch.sha256(path) != item['hash']:
        raise ValueError('The project original no longer matches the imported image.')
    original = segment.load(path)
    transforms = batch.native_transforms(original.shape[1], original.shape[0], state)
    image = batch.replay(original, state)
    height, width = image.shape[:2]
    rx, ry = width / state['width'], height / state['height']
    objects = []
    for obj in state['objects']:
        mask = decode_mask(obj['mask'])
        enlarged = cv2.resize(mask.astype('uint8'), (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
        entry = {**obj, 'mask': encode_mask(enlarged)}
        if isinstance(obj.get('zoom_box'), (list, tuple)) and len(obj['zoom_box']) == 4:
            bx1, by1, bx2, by2 = obj['zoom_box']
            sx1, sy1 = max(0, round(bx1 * rx)), max(0, round(by1 * ry))
            sx2, sy2 = min(width, round(bx2 * rx)), min(height, round(by2 * ry))
            if sx1 < sx2 and sy1 < sy2:
                entry['zoom_box'] = [sx1, sy1, sx2, sy2]
            else:
                entry.pop('zoom_box', None)
        objects.append(entry)
    native = {**state, 'scale': 1., 'import_scale': state['scale'], 'width': width, 'height': height,
              'transforms': transforms, 'objects': objects}
    return image, native


def fit_display_box(box, forward, byte_budget, measure):
    """Find a native-pixel crop that fits, keeping the drag anchor and aspect ratio.

    Probe a modest region first so a very large request with noisy pixels can
    reach the transport limit without ever encoding the entire request.
    """
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    longest = max(width, height)

    def at(length):
        w = max(1, round(width * length / longest))
        h = max(1, round(height * length / longest))
        if forward is None:
            left, top = x1 + (width - w) // 2, y1 + (height - h) // 2
        else:
            left = x1 if forward[0] else x2 - w
            top = y1 if forward[1] else y2 - h
        return [left, top, left + w, top + h]

    # Eight bytes per native pixel is a starting estimate for RGB + overlay.
    # The actual encoded data decides where the selection stops growing.
    probe = min(longest, max(1, isqrt(byte_budget * longest**2 // (8 * width * height))))
    low, high = 0, longest + 1
    while high - low > 1:
        if measure(at(probe)) <= byte_budget:
            low = probe
            if low == longest:
                return box
        else:
            high = probe
        probe = (min(longest, low * 2) if high > longest else (high + low) // 2)
    if not low:
        raise ValueError('This region exceeds the configured Streamlit message limit.')
    return at(low)
