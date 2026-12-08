"""Image and mask operations in full-resolution image coordinates."""
import base64
import copy
import uuid
import cv2
import numpy as np
from .project import decode_mask, encode_mask


def selection(image, operation):
    height, width = image.shape[:2]
    mask = np.zeros((height, width), np.uint8)
    points = clip(image, operation['points'])
    tool = operation['tool']
    if tool in ('Rectangle', 'Crop'):
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
        if x2 <= x1 or y2 <= y1:
            raise ValueError('Draw a larger rectangle.')
        mask[y1:y2 + 1, x1:x2 + 1] = 1
    elif tool == 'Polygon':
        if len(points) < 3:
            raise ValueError('A polygon needs at least three points.')
        cv2.fillPoly(mask, [points], 1)
    else:
        radius = max(1, int(operation.get('size', 15)) // 2)
        cv2.polylines(mask, [points], False, 1, radius * 2)
        for point in (points[0], points[-1]):
            cv2.circle(mask, tuple(int(v) for v in point), radius, 1, -1)
    return mask.astype(bool)


def clip(image, points):
    """Integer (x, y) pixel coordinates inside the image."""
    height, width = image.shape[:2]
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2).astype(np.int32)
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    return points


MAX_ZOOM_SIDE = 1008  # SAM 3 native encoder resolution


def zoom_box(image, points, max_side=MAX_ZOOM_SIDE):
    """Half-open [x1, y1, x2, y2] non-destructive zoom region, at most max_side per edge."""
    height, width = image.shape[:2]
    pts = clip(image, points)
    if len(pts) < 2:
        raise ValueError('Drag a box to choose a zoom region.')
    ax, ay = int(pts[0, 0]), int(pts[0, 1])
    bx, by = int(pts[-1, 0]), int(pts[-1, 1])
    if bx == ax or by == ay:
        raise ValueError('Drag a larger zoom region.')
    # Clamp the dragged end corner toward the anchor so width and height stay within max_side.
    if abs(bx - ax) + 1 > max_side:
        bx = ax + (max_side - 1) if bx > ax else ax - (max_side - 1)
    if abs(by - ay) + 1 > max_side:
        by = ay + (max_side - 1) if by > ay else ay - (max_side - 1)
    x1, x2 = max(0, min(ax, bx)), min(width, max(ax, bx) + 1)
    y1, y2 = max(0, min(ay, by)), min(height, max(ay, by) + 1)
    return [int(x1), int(y1), int(x2), int(y2)]


def centered_box(image, point, max_side=MAX_ZOOM_SIDE):
    """Half-open [x1, y1, x2, y2] window of at most max_side x max_side centered on point."""
    height, width = image.shape[:2]
    px, py = (int(v) for v in clip(image, [point])[0])
    w, h = min(width, max_side), min(height, max_side)
    x1 = max(0, min(width - w, px - w // 2))
    y1 = max(0, min(height - h, py - h // 2))
    return [int(x1), int(y1), int(x1 + w), int(y1 + h)]


def place_crop(shape, crop_mask, box):
    """Embed a boolean mask from box [x1, y1, x2, y2] back into full-image coordinates."""
    x1, y1, x2, y2 = (int(v) for v in box)
    crop = np.asarray(crop_mask, bool)
    expected = (y2 - y1, x2 - x1)
    if crop.shape != expected:
        raise ValueError(f'Crop mask shape {crop.shape} does not match zoom region {expected}.')
    full = np.zeros(shape[:2], bool)
    full[y1:y2, x1:x2] = crop
    return full


def box_object(image, points):
    """GrabCut inside a dragged box. Runs on a crop around the box for speed."""
    height, width = image.shape[:2]
    points = clip(image, points)
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    if x2 <= x1 or y2 <= y1:
        raise ValueError('Drag a larger box.')
    if x1 == 0 and y1 == 0 and x2 == width - 1 and y2 == height - 1:
        raise ValueError('Leave some background outside the box.')
    mx, my = max(8, (x2 - x1) // 4), max(8, (y2 - y1) // 4)
    cx1, cy1, cx2, cy2 = max(0, x1 - mx), max(0, y1 - my), min(width, x2 + 1 + mx), min(height, y2 + 1 + my)
    crop = np.ascontiguousarray(image[cy1:cy2, cx1:cx2])
    labels = np.zeros(crop.shape[:2], np.uint8)
    rect = (int(x1 - cx1), int(y1 - cy1), int(x2 - x1 + 1), int(y2 - y1 + 1))
    cv2.grabCut(crop, labels, rect, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
    mask = np.zeros((height, width), bool)
    mask[cy1:cy2, cx1:cx2] = np.isin(labels, [cv2.GC_FGD, cv2.GC_PR_FGD])
    return mask


def box_zoom_object(image, box):
    """Run Smart box (GrabCut) using a zoom region [x1, y1, x2, y2] as the foreground box with full-image context."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise ValueError('Zoom region is too small for Smart box.')
    px1, py1, px2, py2 = x1, y1, x2 - 1, y2 - 1
    if px1 == 0 and py1 == 0 and px2 == width - 1 and py2 == height - 1:
        if width < 4 or height < 4:
            raise ValueError('Leave some background outside the box.')
        px1, py1, px2, py2 = 1, 1, width - 2, height - 2
    raw = box_object(image, [(px1, py1), (px2, py2)])
    mask = np.zeros((height, width), bool)
    mask[y1:y2, x1:x2] = raw[y1:y2, x1:x2]
    return mask


def object_zoom_box(state, obj, pad_ratio=0.2):
    """Target half-open [x1, y1, x2, y2] box for Zoom to object: recorded annotation zoom_box or padded mask bbox."""
    width, height = int(state['width']), int(state['height'])
    saved = obj.get('zoom_box')
    if isinstance(saved, (list, tuple)) and len(saved) == 4:
        x1, y1, x2, y2 = (int(v) for v in saved)
        if 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height:
            return [x1, y1, x2, y2]
    mask = decode_mask(obj['mask'])
    if not mask.any():
        return [0, 0, width, height]
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    pad = max(16, int(round(max(w, h) * pad_ratio)))
    return [max(0, x - pad), max(0, y - pad), min(width, x + w + pad), min(height, y + h + pad)]


def apply_mask(state, mask, class_id, object_id=None, subtract=False, zoom_box=None):
    result = copy.deepcopy(state)
    if not mask.any():
        raise ValueError('The selection is empty. Adjust the settings or draw a region.')
    recorded_box = [int(v) for v in zoom_box] if zoom_box is not None else None
    if object_id:
        obj = next(o for o in result['objects'] if o['id'] == object_id)
        previous = decode_mask(obj['mask'])
        mask = previous & ~mask if subtract else previous | mask
        if not mask.any():
            raise ValueError('This removes the entire object. Use Delete object instead.')
        obj['mask'] = encode_mask(mask)
        if recorded_box is not None:
            obj['zoom_box'] = recorded_box
    else:
        entry = {'id': uuid.uuid4().hex, 'class_id': class_id, 'mask': encode_mask(mask)}
        if recorded_box is not None:
            entry['zoom_box'] = recorded_box
        result['objects'].append(entry)
    result.update(status='in progress', negative=False)
    return result


def hex_rgb(color):
    color = color.lstrip('#')
    return [int(color[n:n+2], 16) for n in (0, 2, 4)]


def overlay(shape, objects, colors):
    """RGBA label layer for the canvas; colors maps class ID to '#RRGGBB'."""
    layer = np.zeros((*shape[:2], 4), dtype='uint8')
    for obj in objects:
        layer[decode_mask(obj['mask'])] = hex_rgb(colors[obj['class_id']]) + [255]
    return layer


def composite(image, objects, colors, opacity=0.45, outline=False, *, preview=False):
    """Display-only blend of labels over an image. Never saved as a label."""
    result = image.astype(np.float32)
    masks = []
    for obj in objects:
        mask = decode_mask(obj['mask'])
        if preview and mask.shape != image.shape[:2]:
            mask = cv2.resize(mask.view(np.uint8), image.shape[1::-1], interpolation=cv2.INTER_NEAREST).view(bool)
        color = np.array(hex_rgb(colors[obj['class_id']]), np.float32)
        if outline:
            masks.append((mask, color))
        result[mask] = result[mask] * (1 - opacity) + color * opacity
    result = result.round().astype('uint8')
    if outline:
        thickness = max(2, round(max(image.shape[:2]) / 400))
        for mask, color in masks:
            contours, _ = cv2.findContours(mask.astype('uint8'), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(result, contours, -1, [int(c) for c in color], thickness)
    return result


STRIP = 2048  # rows per strip for channel arithmetic, to bound memory on very large images


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def greenness(image):
    """Excess green, 2G - R - B, scaled to 0-255. 127 is neutral (white, gray, black, glare); green leaves read higher.

    Integer arithmetic, so the canvas preview computes exactly the same values.
    """
    out = np.empty(image.shape[:2], np.uint8)
    for y in range(0, image.shape[0], STRIP):
        r, g, b = (image[y:y + STRIP, :, n].astype(np.int16) for n in range(3))
        out[y:y + STRIP] = (2 * g - r - b + 510) // 4
    return out


def channel_values(image, channel='gray'):
    """The 8-bit values a threshold compares: brightness ('gray') or greenness ('excess_green')."""
    if channel == 'gray':
        return gray(image)
    if channel == 'excess_green':
        return greenness(image)
    raise ValueError(f'Unknown threshold channel: {channel}')


def otsu(image, channel='gray'):
    return int(cv2.threshold(channel_values(image, channel), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0])


def foreground(image, cutoff, darker=True, channel='gray'):
    """Pixels on the object side of the cutoff; darker matches MATS THRESH_BINARY_INV."""
    values = channel_values(image, channel)
    return values <= cutoff if darker else values > cutoff


def component(mask, point):
    """The 4-connected part of mask containing point (x, y), or None."""
    x, y = (int(v) for v in point)
    if not mask[y, x]:
        return None
    fill = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), np.uint8)
    cv2.floodFill(mask.astype(np.uint8), fill, (x, y), 1, 0, 0, 4 | cv2.FLOODFILL_MASK_ONLY | (1 << 8))
    return fill[1:-1, 1:-1].astype(bool)


def region_at(image, point, cutoff, darker=True, exclude=None, channel='gray'):
    """The threshold region under a click, or None when the click is not on one.

    exclude holds pixels that may not be picked, such as those of existing objects.
    """
    mask = foreground(image, cutoff, darker, channel)
    return component(mask if exclude is None else mask & ~exclude, point)


def color_region(image, point, tolerance, background=None, exclude=None):
    """Select the connected region within a CIELAB distance of the sampled pixel."""
    x, y = point
    samples = [image[y, x]]
    if background is not None:
        bx, by = background
        samples.append(image[by, bx])
    colors = cv2.cvtColor(np.array([samples], dtype=np.float32) / 255, cv2.COLOR_RGB2LAB)[0]
    eligible = np.empty(image.shape[:2], dtype=bool)
    rows = max(1, 262144 // image.shape[1])
    for start in range(0, image.shape[0], rows):
        strip = slice(start, start + rows)
        lab = cv2.cvtColor(image[strip].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        delta = lab - colors[0]
        distance = np.einsum('...i,...i->...', delta, delta)
        eligible[strip] = distance <= tolerance ** 2
        if background is not None:
            delta = lab - colors[1]
            eligible[strip] &= distance < np.einsum('...i,...i->...', delta, delta)
    if exclude is not None:
        eligible &= ~exclude
    return component(eligible, point)


def regions(image, cutoff, darker=True, min_pixels=1, largest_only=False, skip_edges=True, channel='gray'):
    """Every threshold region of at least min_pixels, or only the largest (as MATS keeps)."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        foreground(image, cutoff, darker, channel).astype(np.uint8), connectivity=4)
    height, width = labels.shape
    keep = []
    for n in range(1, count):
        x, y, w, h, area = stats[n]
        if area < max(1, min_pixels):
            continue
        if skip_edges and (x == 0 or y == 0 or x + w == width or y + h == height):
            continue
        keep.append(n)
    if largest_only and keep:
        keep = [max(keep, key=lambda n: stats[n, cv2.CC_STAT_AREA])]
    return [labels == n for n in keep]


def holes(mask):
    """Background pixels enclosed by the mask: those the outside cannot reach."""
    mask = np.asarray(mask, bool)
    result = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return result
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    outside = np.pad(~mask[y1:y2, x1:x2], 1, constant_values=True).astype(np.uint8)
    fill = np.zeros((outside.shape[0] + 2, outside.shape[1] + 2), np.uint8)
    cv2.floodFill(outside, fill, (0, 0), 1, 0, 0, 4 | cv2.FLOODFILL_MASK_ONLY | (1 << 8))
    result[y1:y2, x1:x2] = (outside.astype(bool) & ~fill[1:-1, 1:-1].astype(bool))[1:-1, 1:-1]
    return result


def hole_percents(mask, inside=None):
    """Hole labels (n is the nth hole; 0 is not a hole) and each hole's share of the object, in percent.

    A hole's share is its area over the object's outline area: the mask plus all of its holes. Shares are the
    same on a shrunken working copy and at full resolution.
    """
    inside = holes(mask) if inside is None else inside
    if not inside.any():
        return np.zeros(inside.shape, np.int32), np.zeros(0)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(inside.astype(np.uint8), connectivity=4)
    outline = np.count_nonzero(mask) + np.count_nonzero(inside)
    return labels, 100 * stats[1:, cv2.CC_STAT_AREA] / outline


def fill_holes(mask, max_percent=100):
    """Flash fill: the mask with its enclosed holes filled, only holes up to max_percent of the object.

    100 fills every hole. Larger holes, such as insect damage, stay when the limit is below their share.
    """
    mask = np.asarray(mask, bool)
    inside = holes(mask)
    if max_percent >= 100 or not inside.any():
        return mask | inside
    labels, percents = hole_percents(mask, inside)
    return mask | np.isin(labels, np.flatnonzero(percents <= max_percent) + 1)


def hole_sizes(mask):
    """Each enclosed hole's share of the object, in percent, largest first."""
    return sorted(hole_percents(np.asarray(mask, bool))[1].tolist(), reverse=True)


def _limit_message(max_percent, subject):
    return (f'{subject} {max_percent:g}% of the object or smaller. Raise the hole size limit, or click inside a '
            'hole with the Flash fill tool to fill just that one.')


def hole_at(mask, point):
    return component(holes(mask), point)


def flash_fill(state, point=None, max_percent=100, object_id=None):
    """Fill holes up to max_percent of each object in every object, in one selected object, or in the clicked
    object, or fill only the clicked hole, whatever its size.

    Returns the new state and the ID of the object filled (None for all objects).
    """
    result = copy.deepcopy(state)
    if object_id is not None:
        obj = next((o for o in result['objects'] if o['id'] == object_id), None)
        if obj is None:
            raise ValueError('Select an object first.')
        mask = decode_mask(obj['mask'])
        if not holes(mask).any():
            raise ValueError('This object has no enclosed holes.')
        extra = fill_holes(mask, max_percent) & ~mask
        if not extra.any():
            raise ValueError(_limit_message(max_percent, 'None of its holes is'))
        obj['mask'] = encode_mask(mask | extra)
        result['status'] = 'in progress'
        return result, obj['id']
    if point is None:
        filled = found = 0
        for obj in result['objects']:
            mask = decode_mask(obj['mask'])
            found += bool(holes(mask).any())
            new = fill_holes(mask, max_percent)
            if (new != mask).any():
                obj['mask'] = encode_mask(new)
                filled += 1
        if not filled:
            raise ValueError(_limit_message(max_percent, 'No hole is') if found else 'No object has enclosed holes.')
        result['status'] = 'in progress'
        return result, None
    x, y = (int(v) for v in point)
    masks = [(obj, decode_mask(obj['mask'])) for obj in reversed(result['objects'])]
    clicked = next(((obj, mask) for obj, mask in masks if mask[y, x]), None)
    if clicked:
        obj, mask = clicked
        if not holes(mask).any():
            raise ValueError('This object has no enclosed holes.')
        extra = fill_holes(mask, max_percent) & ~mask
        if not extra.any():
            raise ValueError(_limit_message(max_percent, 'None of its holes is'))
    else:
        target = next(((obj, mask, hole) for obj, mask in masks
                       if (hole := hole_at(mask, point)) is not None), None)
        if target is None:
            raise ValueError('Click an object, or inside one of its holes.')
        obj, mask, extra = target
    obj['mask'] = encode_mask(mask | extra)
    result['status'] = 'in progress'
    return result, obj['id']


def dust_percents(mask):
    """Connected component labels, the largest component's label, and each component's share of the object (%)."""
    mask = np.asarray(mask, bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    if count <= 1:
        return labels, 0, np.zeros(0)
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(np.argmax(areas)) + 1
    return labels, largest, 100 * areas / areas.sum()


def dust_sizes(mask):
    """Each disconnected piece's share of the object (excluding the largest piece), in percent, largest first."""
    _, largest, percents = dust_percents(mask)
    if len(percents) <= 1:
        return []
    return sorted((float(p) for n, p in enumerate(percents, 1) if n != largest), reverse=True)


def remove_dust(mask, max_percent=100):
    """Remove 4-connected pieces up to max_percent of the object, always keeping the largest piece.

    100 keeps only the largest connected component. Larger disconnected parts stay when max_percent is below
    their share of the object.
    """
    mask = np.asarray(mask, bool)
    labels, largest, percents = dust_percents(mask)
    if len(percents) <= 1 or max_percent <= 0:
        return mask.copy()
    if max_percent >= 100:
        return labels == largest
    keep = [n for n, p in enumerate(percents, 1) if n == largest or p > max_percent]
    return np.isin(labels, keep)


def clear_dust(state, object_id=None, max_percent=100):
    """Remove disconnected dust up to max_percent of each object in one object or every object."""
    result = copy.deepcopy(state)
    targets = ([next((o for o in result['objects'] if o['id'] == object_id), None)]
               if object_id is not None else result['objects'])
    if object_id is not None and targets[0] is None:
        raise ValueError('Select an object first.')
    cleaned = found = 0
    for obj in targets:
        mask = decode_mask(obj['mask'])
        if dust_sizes(mask):
            found += 1
            new = remove_dust(mask, max_percent)
            if (new != mask).any():
                obj['mask'] = encode_mask(new)
                cleaned += 1
    if not cleaned:
        if found:
            subject = 'None of its extra parts is' if object_id is not None else 'No extra part is'
            raise ValueError(f'{subject} {max_percent:g}% of the object or smaller. Raise the dust size limit to '
                             'remove larger pieces.')
        raise ValueError('This object has no disconnected pieces.' if object_id is not None else
                         'No object has disconnected pieces.')
    result['status'] = 'in progress'
    return result


def _disk(radius):
    r = max(1, int(radius))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _local_lab(lab, seed, sigma):
    """Smooth local CIELAB average of seed pixels across the crop, falling back to seed median far from seed."""
    fallback = np.median(lab[seed], axis=0)
    weight = seed.astype(np.float32)
    num = cv2.GaussianBlur(lab * weight[..., None], (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    den = cv2.GaussianBlur(weight, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    valid = den > 1e-4
    out = np.broadcast_to(fallback, lab.shape).copy()
    out[valid] = num[valid] / den[valid, None]
    return out


def encode_rle_bytes(grid):
    """Lossless base64 (run_length_uint16_le, value_uint8) RLE of a 2D uint8 grid, for exact browser decoding."""
    flat = np.asarray(grid, dtype=np.uint8).ravel()
    if not flat.size:
        return ''
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], changes))
    lengths = np.diff(np.concatenate((starts, [flat.size])))
    vals = flat[starts]
    if (lengths > 65535).any():
        out_len, out_val = [], []
        for length, val in zip(lengths.tolist(), vals.tolist()):
            while length > 65535:
                out_len.append(65535)
                out_val.append(val)
                length -= 65535
            out_len.append(length)
            out_val.append(val)
        lengths = np.asarray(out_len, dtype='<u2')
        vals = np.asarray(out_val, dtype=np.uint8)
    else:
        lengths = lengths.astype('<u2')
    packed = np.empty(lengths.size, dtype=[('n', '<u2'), ('v', 'u1')])
    packed['n'] = lengths
    packed['v'] = vals
    return base64.b64encode(packed.tobytes()).decode('ascii')


def decode_rle_bytes(rle, height, width):
    """Inverse of encode_rle_bytes, returning a (height, width) uint8 array."""
    if not rle:
        return np.empty((height, width), dtype=np.uint8)
    raw = base64.b64decode(rle)
    packed = np.frombuffer(raw, dtype=[('n', '<u2'), ('v', 'u1')])
    return np.repeat(packed['v'], packed['n']).reshape((height, width))


def edge_snap_field(image, mask, max_reach=20, exclude=None):
    """Continuous 0..100 geodesic CIELAB edge-snap threshold map around mask.

    Returns (x, y, cost_uint8) on a tight bounding box around mask + max_reach:
      - 0 on mask itself (included at slider = 0)
      - 1..100 on 4-connected bordering pixels in increasing order of minimax color/distance cost
      - 255 on unreachable, excluded, hole, or foreign-color pixels (never included for slider <= 100)
    """
    mask = np.asarray(mask, bool)
    r = int(max_reach)
    if not mask.any() or r <= 0:
        return 0, 0, np.empty((0, 0), dtype=np.uint8)
    ys, xs = np.nonzero(mask)
    pad = 2 * r + 6
    y1, y2 = max(0, int(ys.min()) - pad), min(image.shape[0], int(ys.max()) + 1 + pad)
    x1, x2 = max(0, int(xs.min()) - pad), min(image.shape[1], int(xs.max()) + 1 + pad)
    sub_mask = mask[y1:y2, x1:x2]
    sub_img = image[y1:y2, x1:x2]
    sub_exc = np.zeros_like(sub_mask) if exclude is None else (np.asarray(exclude, bool)[y1:y2, x1:x2] & ~sub_mask)

    dilated = cv2.dilate(sub_mask.astype(np.uint8), _disk(r)) > 0
    inside_holes = holes(sub_mask)
    if inside_holes.any():
        _, h_labels = cv2.connectedComponents(inside_holes.astype(np.uint8), connectivity=4)
        surviving = np.unique(h_labels[inside_holes & ~dilated])
        protected_holes = inside_holes & ~np.isin(h_labels, surviving[surviving > 0])
    else:
        protected_holes = inside_holes

    band = dilated & ~sub_mask & ~sub_exc & ~protected_holes
    # Tight slice covering sub_mask | dilated so the browser payload stays minimal.
    active_ys, active_xs = np.nonzero(sub_mask | dilated)
    by1, by2 = int(active_ys.min()), int(active_ys.max()) + 1
    bx1, bx2 = int(active_xs.min()), int(active_xs.max()) + 1
    if not band.any():
        cost_u8 = np.where(sub_mask[by1:by2, bx1:bx2], np.uint8(0), np.uint8(255))
        return x1 + bx1, y1 + by1, cost_u8

    k3 = np.ones((3, 3), np.uint8)
    core = cv2.erode(sub_mask.astype(np.uint8), k3) > 0
    if core.any():
        core_inner = core & ~(cv2.erode(core.astype(np.uint8), _disk(max(4, r))) > 0)
        thin = sub_mask & ~(cv2.dilate(core.astype(np.uint8), k3) > 0)
        fg_seed = core_inner | thin
    else:
        fg_seed = sub_mask
    if not fg_seed.any():
        fg_seed = sub_mask

    outer = cv2.dilate(sub_mask.astype(np.uint8), _disk(2 * r + 4)) > 0
    bg_seed = outer & ~dilated & ~sub_exc
    if not bg_seed.any():
        bg_seed = ~dilated & ~sub_exc

    lab = cv2.cvtColor(sub_img.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    sigma = float(max(4, r + 2))
    local_fg = _local_lab(lab, fg_seed, sigma)
    dfg = np.linalg.norm(lab - local_fg, axis=-1)
    dist = cv2.distanceTransform((~sub_mask).astype(np.uint8), cv2.DIST_L2, 3)

    step_cost = np.full(sub_mask.shape, np.inf, dtype=np.float32)
    if bg_seed.any():
        local_bg = _local_lab(lab, bg_seed, sigma)
        dbg = np.linalg.norm(lab - local_bg, axis=-1)
        raw_contrast = np.linalg.norm(local_fg - local_bg, axis=-1)
        contrast = np.maximum(raw_contrast, 8.0)
        ratio = dfg / (dfg + dbg + 1e-6)
        # Triangle-inequality excess blocks foreign third-color objects (such as white tags next to green leaves).
        detour = np.maximum(0.0, dfg + dbg - contrast - 12.0) / contrast
        low_contrast = np.maximum(0.0, (5.0 - raw_contrast) / 5.0)
        c_color = ratio + detour + low_contrast
        scaled = np.clip((c_color[band] - 0.15) / 0.78, 0.01, 2.5) * 100.0
    else:
        scaled = np.clip(dfg[band] / 25.0, 0.01, 2.5) * 100.0
    step_cost[band] = np.maximum(1.0, scaled + 1.0 * np.maximum(0.0, dist[band] - 1.0))

    # Exact 4-connected minimax path relaxation on the tight active slice.
    s_mask = sub_mask[by1:by2, bx1:bx2]
    s_step = step_cost[by1:by2, bx1:bx2]
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    reach = np.full(s_mask.shape, np.inf, dtype=np.float32)
    reach[s_mask] = 0.0
    for _ in range(2 * r + 8):
        nxt = np.minimum(reach, np.maximum(cv2.erode(reach, cross), s_step))
        if np.array_equal(nxt, reach):
            break
        reach = nxt

    cost_u8 = np.full(s_mask.shape, 255, dtype=np.uint8)
    cost_u8[s_mask] = 0
    reachable = (~s_mask) & (reach <= 100.0)
    cost_u8[reachable] = np.ceil(np.clip(reach[reachable], 1.0, 100.0)).astype(np.uint8)
    return x1 + bx1, y1 + by1, cost_u8


def snap_from_field(shape, box_xy, cost_uint8, level):
    """Boolean (H, W) mask at snap slider level (0..100) from an edge_snap_field tuple."""
    full = np.zeros(shape[:2], dtype=bool)
    if not cost_uint8.size:
        return full
    bx, by = int(box_xy[0]), int(box_xy[1])
    h, w = cost_uint8.shape
    cutoff = int(np.clip(level, 0, 100))
    full[by:by + h, bx:bx + w] = cost_uint8 <= cutoff
    return full


def grow_edge(image, mask, radius=20, level=70, tolerance=30.0, exclude=None):
    """Expand mask up to radius pixels into 4-connected bordering pixels up to snap strength level (0..100).

    Catches missed fine tips and edge pixels without adding a background halo, jumping across gaps, annexing
    third-color tags, or closing enclosed holes.
    """
    mask = np.asarray(mask, bool)
    if not mask.any() or int(radius) <= 0 or int(level) <= 0:
        return mask.copy()
    bx, by, cost_u8 = edge_snap_field(image, mask, max_reach=radius, exclude=exclude)
    return snap_from_field(mask.shape, (bx, by), cost_u8, level)


def snap_edge(state, image, object_id=None, radius=20, level=70):
    """Grow one object's or every object's boundary into matching bordering pixels without overlapping others."""
    result = copy.deepcopy(state)
    targets = ([next((o for o in result['objects'] if o['id'] == object_id), None)]
               if object_id is not None else result['objects'])
    if object_id is not None and targets[0] is None:
        raise ValueError('Select an object first.')
    if not targets:
        raise ValueError('No objects to snap.')
    masks = {o['id']: decode_mask(o['mask']) for o in result['objects']}
    occupied = np.zeros(image.shape[:2], bool)
    for m in masks.values():
        occupied |= m
    changed = 0
    for obj in targets:
        current = masks[obj['id']]
        grown = grow_edge(image, current, radius=radius, level=level, exclude=occupied & ~current)
        if (grown != current).any():
            masks[obj['id']] = grown
            occupied |= grown
            obj['mask'] = encode_mask(grown)
            changed += 1
    if not changed:
        raise ValueError("No bordering pixels match this object's edge color. Raise Edge snap or Max reach "
                         "if missed tips extend farther out." if object_id is not None else
                         "No bordering pixels match any object's edge color.")
    result['status'] = 'in progress'
    return result


def threshold_border(image, mask, cutoff, darker=True, reach=15, exclude=None, channel='gray'):
    """Expand mask into 4-connected threshold foreground pixels within reach pixels of mask's outer boundary.

    Preserves enclosed holes in mask (Flash fill handles holes separately) and ignores disconnected background
    specks or pixels belonging to exclude.
    """
    mask = np.asarray(mask, bool)
    r = int(reach)
    if not mask.any() or r <= 0:
        return mask.copy()
    ys, xs = np.nonzero(mask)
    pad = r + 2
    y1, y2 = max(0, int(ys.min()) - pad), min(image.shape[0], int(ys.max()) + 1 + pad)
    x1, x2 = max(0, int(xs.min()) - pad), min(image.shape[1], int(xs.max()) + 1 + pad)
    sub_mask = mask[y1:y2, x1:x2]
    sub_img = image[y1:y2, x1:x2]
    sub_exc = np.zeros_like(sub_mask) if exclude is None else (np.asarray(exclude, bool)[y1:y2, x1:x2] & ~sub_mask)

    dilated = cv2.dilate(sub_mask.astype(np.uint8), _disk(r)) > 0
    band = dilated & ~sub_mask & ~sub_exc & ~holes(sub_mask)
    if not band.any():
        return mask.copy()
    candidates = band & foreground(sub_img, cutoff, darker=darker, channel=channel)
    if not candidates.any():
        return mask.copy()

    eligible = sub_mask | candidates
    _, comp = cv2.connectedComponents(eligible.astype(np.uint8), connectivity=4)
    grown_sub = np.isin(comp, np.unique(comp[sub_mask]))
    if (grown_sub == sub_mask).all():
        return mask.copy()
    out = mask.copy()
    out[y1:y2, x1:x2] = grown_sub
    return out


def add_threshold_border(state, image, object_id, cutoff, darker=True, reach=15, channel='gray',
                         flash=False, max_hole_percent=100, box=None):
    """Add connected thresholded border pixels within reach pixels to the selected object."""
    result = copy.deepcopy(state)
    obj = next((o for o in result['objects'] if o['id'] == object_id), None)
    if obj is None:
        raise ValueError('Select an object first.')
    full_mask = decode_mask(obj['mask'])
    other = np.zeros(image.shape[:2], bool)
    for item in result['objects']:
        if item['id'] != object_id:
            other |= decode_mask(item['mask'])

    if box is not None:
        x1, y1, x2, y2 = (int(v) for v in box)
        view_mask = full_mask[y1:y2, x1:x2]
        if not view_mask.any():
            raise ValueError('The selected object is outside the current zoom region.')
        grown_view = threshold_border(image[y1:y2, x1:x2], view_mask, cutoff, darker=darker, reach=reach,
                                      exclude=other[y1:y2, x1:x2], channel=channel)
        new_mask = full_mask.copy()
        new_mask[y1:y2, x1:x2] = grown_view
    else:
        new_mask = threshold_border(image, full_mask, cutoff, darker=darker, reach=reach, exclude=other,
                                    channel=channel)

    if flash:
        new_mask = fill_holes(new_mask, max_hole_percent) & ~other
    if (new_mask == full_mask).all():
        raise ValueError('No highlighted threshold pixels border the selected object. Move the threshold, switch '
                         'Darker/Lighter or Greenness, or raise Border reach.')
    obj['mask'] = encode_mask(new_mask)
    result['status'] = 'in progress'
    return result


def object_at(state, point):
    """ID of the topmost object under point, or None."""
    x, y = (int(v) for v in point)
    return next((obj['id'] for obj in reversed(state['objects']) if decode_mask(obj['mask'])[y, x]), None)


def erase(state, mask, object_id=None):
    """Remove pixels from one object, or from every object the stroke touches."""
    result = copy.deepcopy(state)
    kept, touched = [], False
    for obj in result['objects']:
        if object_id in (None, obj['id']):
            previous = decode_mask(obj['mask'])
            if (previous & mask).any():
                touched = True
                remaining = previous & ~mask
                if not remaining.any():
                    continue
                obj['mask'] = encode_mask(remaining)
        kept.append(obj)
    if not touched:
        raise ValueError('The eraser missed the selected object.' if object_id else
                         'The eraser did not touch any object.')
    result['objects'] = kept
    result['status'] = 'in progress'
    return result


def outlines(mask):
    """Outer and hole contours as (x, y) paths on pixel centers, for the canvas."""
    contours, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    return [(cv2.approxPolyDP(c, 0.75, True).reshape(-1, 2) + 0.5).tolist() for c in contours]


def apply_transform(array, kind, bounds=None):
    """One Prepare image step. Images and masks share it, and so do full-resolution runs (with scaled bounds)."""
    if kind == 'Rotate left':
        return np.rot90(array)
    if kind == 'Rotate right':
        return np.rot90(array, -1)
    if kind == 'Flip horizontal':
        return np.fliplr(array)
    if kind == 'Crop':
        x1, y1, x2, y2 = bounds
        return array[y1:y2, x1:x2]
    raise ValueError(f'Unknown image transform: {kind}')


def transform(project, state, kind, bounds=None):
    result = copy.deepcopy(state)
    image = project.array(state)
    def change(array):
        return apply_transform(array, kind, bounds)
    image = change(image).copy()
    if not image.size:
        raise ValueError('Crop has no area.')
    result['image'] = project.write_working(image)
    result['height'], result['width'] = image.shape[:2]
    retained = []
    for obj in result['objects']:
        mask = change(decode_mask(obj['mask'])).copy()
        if mask.any():
            obj['mask'] = encode_mask(mask)
            obj.pop('zoom_box', None)
            retained.append(obj)
    result['objects'] = retained
    result['transforms'].append({'kind': kind, 'bounds': bounds})
    result['status'] = 'needs work'
    return result
