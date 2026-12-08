"""Count and measure many separate objects -- seeds -- in one mask.

The leaf path keeps one object per image: :func:`mats.core.clean_leaf_mask`
closes small gaps and keeps the largest contour, and the pre-cleanup path keeps
the largest piece. Seed counting needs every object instead, so it never uses
either. :func:`find_objects` labels each white component, rejects debris much
smaller than a typical object, and -- with ``split="watershed"`` -- splits
touching objects along the valleys of the distance transform:

- Markers are the h-maxima of the distance transform: peaks that stand at least
  ``split_depth`` times the typical object's inscribed radius above the saddle
  joining them to any higher peak. A single seed with an irregular outline keeps
  one marker; two seeds that touch at a narrow neck get one each.
- Each marker then floods its blob from the highest distance down (watershed by
  immersion), so the cut between two seeds runs along their neck. Every blob
  pixel goes to exactly one object; splitting never adds or removes area.
- Thin protrusions (stalks, hairs, one-pixel bridges) are trimmed first by a
  morphological opening sized to the typical object, so a stalk neither lengthens
  a seed nor joins two seeds.
- Only after splitting is a hole filled, and only when one object alone surrounds
  it (a glint on a seed). A gap enclosed by a ring of touching seeds stays
  background: filling it first would fuse the ring into one object.

:func:`measure_object` measures one object with the template's per-axis scale
applied to its outline *before* any rotated measure, so anisotropic pixels never
skew a seed's length or width:

- length and width are the long and short sides of the minimum-area rotated
  rectangle around the object's pixels;
- perimeter follows the boundary pixel centres, and circularity is
  ``4 pi area / perimeter^2`` (a digital disk scores about 0.93, not 1);
- roundness and aspect ratio follow ImageJ: the ellipse with the object's second
  moments, scaled to the object's area, gives ``roundness = 4 area / (pi major^2)``
  and ``aspect_ratio = major / minor``.

Imports numpy and OpenCV only -- never torch -- so the offline tests can import it
without :mod:`mats.core`.
"""

import math

import cv2
import numpy as np

from .mask_settings import (
    MIN_AREA_FRAC_DEFAULT, SPLIT_STRENGTH_DEFAULT,
    checked_min_area_frac, checked_split_method, checked_split_strength,
)

# A peak is a separate object only when it stands at least this fraction of the
# typical inscribed radius above the saddle joining it to a higher peak.
SPLIT_DEPTH_DEFAULT = 0.10
# ...and when its own inscribed radius is at least this fraction of the typical
# one, so a speck stuck to a seed never becomes an object of its own.
SPLIT_PEAK_FLOOR = 0.5
# A blob is split only when its area is at least this multiple of a single
# object's (the median area of blobs with one peak). A waisted seed can show two
# peaks, but it never holds the area of two seeds.
SPLIT_MIN_AREA_DEFAULT = 1.4
# Stronger presets retain shallower peaks and allow smaller overlapping groups
# relative to an isolated seed. These are experimental, not species calibrations.
# Keep the radius floor unchanged so small attached specks do not become markers.
SPLIT_PRESETS = {
    "standard": (SPLIT_DEPTH_DEFAULT, SPLIT_MIN_AREA_DEFAULT),
    "strong": (0.05, 1.2),
    "aggressive": (0.02, 1.1),
}
# Protrusions thinner than about this fraction of the typical inscribed radius --
# a seed's stalk, a hair, a one-pixel bridge between two seeds -- are trimmed
# before counting, with a 1 px minimum. At 300 dpi a 5 mm seed's inscribed radius
# is about 17 px, so the trim is 1 px: it leaves a seed's own outline almost
# untouched but keeps a stalk out of its length.
TRIM_FRAC = 0.06
# A hole one object alone surrounds is filled (a glint on a seed) up to this
# multiple of the typical object's area.
HOLE_MAX_FRAC = 1.0

_EIGHT = np.ones((3, 3), np.uint8)
# The four corners of a pixel, relative to its centre.
_PIXEL_CORNERS = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])


def _white(mask):
    return (np.asarray(mask) > 127).astype(np.uint8)


def _weighted_median(values, weights):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def typical_area(areas):
    """Area of the object a random foreground pixel belongs to (area-weighted median).

    Many tiny specks carry little foreground, so they cannot drag this down the way
    they drag down a plain median.
    """
    areas = np.asarray(areas, dtype=np.float64)
    if not areas.size:
        return 0.0
    return _weighted_median(areas, areas)


def _reconstruct(marker, mask):
    """Grayscale reconstruction by dilation of ``marker`` under ``mask``."""
    current = np.minimum(marker, mask)
    while True:
        grown = np.minimum(cv2.dilate(current, _EIGHT), mask)
        if np.array_equal(grown, current):
            return current
        current = grown


def peak_markers(dist, depth, floor):
    """Label the h-maxima of ``dist`` that reach at least ``floor``.

    Returns ``(count, labels)``: labels 1..count mark one connected peak region
    each, 0 elsewhere.
    """
    # The h-maxima transform flattens every dome shallower than ``depth``; its
    # regional maxima are the markers. Taking the peak pixels of ``dist`` instead
    # would give a flat-ridged ellipse several equal, unconnected maxima.
    hmax = _reconstruct(np.maximum(dist - depth, 0).astype(np.float32), dist)
    eps = np.float32(1e-3)
    regional = (hmax - _reconstruct(hmax - eps, hmax)) > eps / 2
    peaks = regional & (hmax + depth >= floor)
    count, labels = cv2.connectedComponents(peaks.astype(np.uint8), connectivity=8)
    return count - 1, labels


def flood_from_markers(dist, blob, markers):
    """Grow ``markers`` over ``blob`` from the highest ``dist`` down; return int labels.

    Watershed by immersion on the distance transform: at each integer level, every
    label grows into the unlabelled blob pixels at or above that level that touch
    it. A pixel two labels reach at once goes to the label whose marker centre is
    nearer, so the cut between two equal seeds runs down the middle of their neck.
    """
    count = int(markers.max())
    rows, cols = np.nonzero(markers)
    ids = markers[rows, cols]
    size = np.maximum(np.bincount(ids, minlength=count + 1), 1)
    centre_x = np.bincount(ids, weights=cols, minlength=count + 1) / size
    centre_y = np.bincount(ids, weights=rows, minlength=count + 1) / size
    unset = np.float32(count + 1)

    labels = markers.astype(np.float32)
    for level in np.unique(np.floor(dist[blob]))[::-1]:
        allowed = blob & (dist >= level)
        while True:
            high = cv2.dilate(labels, _EIGHT)
            new = allowed & (labels == 0) & (high > 0)
            if not new.any():
                break
            low = cv2.erode(np.where(labels > 0, labels, unset), _EIGHT)
            new_rows, new_cols = np.nonzero(new)
            hi = high[new].astype(np.int64)
            lo = low[new].astype(np.int64)
            to_hi = (new_cols - centre_x[hi]) ** 2 + (new_rows - centre_y[hi]) ** 2
            to_lo = (new_cols - centre_x[lo]) ** 2 + (new_rows - centre_y[lo]) ** 2
            labels[new] = np.where(to_lo < to_hi, lo, hi)
    return labels.astype(np.int32)


def fill_enclosed_holes(objects_image, max_hole_px):
    """Fill each background hole that one object alone surrounds, with that object.

    A glint inside a seed is filled; a gap enclosed by several touching seeds stays
    background, so it never counts towards any seed's area. Holes larger than
    ``max_hole_px`` stay open. Returns a new label image.
    """
    filled = objects_image.copy()
    black = (objects_image == 0).astype(np.uint8)
    count, holes, stats, _ = cv2.connectedComponentsWithStats(black, connectivity=4)
    height, width = black.shape
    x, y, w, h = (stats[:, index] for index in range(4))
    interior = (x > 0) & (y > 0) & (x + w < width) & (y + h < height)
    interior &= stats[:, cv2.CC_STAT_AREA] <= max_hole_px
    interior[0] = False
    if not interior.any():
        return filled
    as_float = objects_image.astype(np.float32)
    unset = np.float32(objects_image.max() + 1)
    high = cv2.dilate(as_float, _EIGHT).astype(np.int64)
    low = cv2.erode(np.where(objects_image > 0, as_float, unset), _EIGHT).astype(np.int64)
    in_hole = interior[holes]
    hole_ids = holes[in_hole]
    hole_high = np.zeros(count, np.int64)
    hole_low = np.full(count, int(unset), np.int64)
    np.maximum.at(hole_high, hole_ids, high[in_hole])
    # Hole pixels away from the rim see only background (0); ignore them for the minimum.
    rim = in_hole & (high > 0)
    np.minimum.at(hole_low, holes[rim], low[rim])
    one_object = interior & (hole_high > 0) & (hole_high == hole_low)
    fill = one_object[holes]
    filled[fill] = hole_high[holes[fill]]
    return filled


def _per_label_max(labels, values, count):
    maxima = np.zeros(count, dtype=np.float64)
    np.maximum.at(maxima, labels.ravel(), values.ravel())
    return maxima


def trim_protrusions(white, radius_px):
    """Open a 0/1 mask with a disk of ``radius_px``: drop parts thinner than the disk."""
    size = 2 * int(radius_px) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel)


def find_objects(mask, *, split="watershed", min_area_frac=MIN_AREA_FRAC_DEFAULT,
                 split_depth=None, split_min_area=None,
                 trim=True, edge_px=0, split_strength=SPLIT_STRENGTH_DEFAULT):
    """Label every object in ``mask``, splitting touching ones when asked.

    ``split_strength`` selects standard, strong or aggressive watershed markers.
    Stronger settings retain shallower peaks and relax the minimum blob area;
    they can over-split irregular seeds and cannot recover fully hidden seeds.
    Explicit ``split_depth`` / ``split_min_area`` override the preset values.
    The strength has no effect with ``split='none'``.

    Returns a dict:

    - ``labels``: int32 image, 0 for background and 1..n for objects numbered in
      reading order of their centroids (top to bottom, then left to right);
    - ``objects``: one dict per object with ``object_id``, ``blob_id`` (the
      connected component it came from), ``split`` (its blob held more than one
      object), ``edge_clipped`` (it comes within ``edge_px`` of the image edge),
      ``possible_cluster`` (it was not split but has the area of several objects),
      ``area_px`` and ``centroid`` ``(x, y)``;
    - ``rejected``: bounding boxes ``(x, y, w, h)`` of debris below
      ``min_area_frac`` times the typical object area;
    - ``blob_count``, ``area_estimate`` (the area-based count cross-check, or
      ``None``), ``typical_area_px`` and ``seed_radius_px``.
    """
    split = checked_split_method(split)
    split_strength = checked_split_strength(split_strength)
    preset_depth, preset_area = SPLIT_PRESETS[split_strength]
    split_depth = preset_depth if split_depth is None else split_depth
    split_min_area = preset_area if split_min_area is None else split_min_area
    if not math.isfinite(split_depth) or split_depth <= 0:
        raise ValueError("split depth must be finite and above 0")
    if not math.isfinite(split_min_area) or split_min_area < 1:
        raise ValueError("split minimum area must be finite and at least 1")
    min_area_frac = checked_min_area_frac(min_area_frac)
    white = _white(mask)
    height, width = white.shape
    empty = {
        "labels": np.zeros(white.shape, np.int32), "objects": [], "rejected": [],
        "blob_count": 0, "area_estimate": 0, "typical_area_px": 0.0, "seed_radius_px": 0.0,
    }
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    if count <= 1:
        return empty

    areas = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    reference = typical_area(areas[1:])
    keep = areas >= min_area_frac * reference
    keep[0] = False
    if trim and keep.any():
        # Size the trim to the objects, then label the trimmed mask afresh.
        dist = cv2.distanceTransform(white, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        radius = float(np.median(_per_label_max(labels, dist, count)[keep]))
        white = trim_protrusions(white, max(1, int(round(TRIM_FRAC * radius))))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
        areas = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
        reference = typical_area(areas[1:])
        keep = areas >= min_area_frac * reference
        keep[0] = False
    rejected = [tuple(int(v) for v in stats[i, :4]) for i in range(1, count) if not keep[i]]
    if not keep.any():
        return {**empty, "rejected": rejected, "typical_area_px": reference}

    dist = cv2.distanceTransform(white, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    radii = _per_label_max(labels, dist, count)
    seed_radius = float(np.median(radii[keep]))
    depth = split_depth * seed_radius
    floor = SPLIT_PEAK_FLOOR * seed_radius

    # First pass: each blob's crop and peaks.
    blobs = []
    for blob in np.flatnonzero(keep):
        x, y, w, h = (int(v) for v in stats[blob, :4])
        x0, y0 = max(x - 1, 0), max(y - 1, 0)
        x1, y1 = min(x + w + 1, width), min(y + h + 1, height)
        inside = labels[y0:y1, x0:x1] == blob
        markers_count, markers, blob_dist = 0, None, None
        if split == "watershed":
            blob_dist = np.where(inside, dist[y0:y1, x0:x1], 0).astype(np.float32)
            markers_count, markers = peak_markers(blob_dist, depth, floor)
        blobs.append((blob, (x0, y0, x1, y1), inside, markers_count, markers, blob_dist))
    one_peak = [areas[blob] for blob, _, _, peaks, _, _ in blobs if peaks <= 1]
    min_split_px = split_min_area * float(np.median(one_peak)) if one_peak else 0.0

    # Second pass: split blobs with several peaks and the area of several objects.
    objects_image = np.zeros(white.shape, np.int32)
    pieces = []          # (blob label, number of objects in that blob)
    next_label = 1
    # Unsplit blobs with the area of several objects: likely an overlapping clump.
    possible_clusters = set()
    for blob, (x0, y0, x1, y1), inside, markers_count, markers, blob_dist in blobs:
        if min_split_px and markers_count <= 1 and areas[blob] >= min_split_px:
            possible_clusters.add(blob)
        if areas[blob] < min_split_px:
            markers_count = 1
        if markers_count <= 1:
            objects_image[y0:y1, x0:x1][inside] = next_label
            pieces.append((blob, 1))
            next_label += 1
            continue
        flooded = flood_from_markers(blob_dist, inside, markers)
        region = objects_image[y0:y1, x0:x1]
        region[inside] = flooded[inside] + (next_label - 1)
        pieces.extend((blob, markers_count) for _ in range(markers_count))
        next_label += markers_count

    # Split first, fill after: a gap enclosed by several seeds must stay open.
    objects_image = fill_enclosed_holes(objects_image, HOLE_MAX_FRAC * reference)
    total = next_label
    flat = objects_image.ravel()
    rows, cols = np.divmod(np.arange(flat.size), width)
    object_area = np.bincount(flat, minlength=total).astype(np.float64)
    cx = np.bincount(flat, weights=cols, minlength=total) / np.maximum(object_area, 1)
    cy = np.bincount(flat, weights=rows, minlength=total) / np.maximum(object_area, 1)
    xmin = np.full(total, width, np.int64)
    ymin = np.full(total, height, np.int64)
    xmax = np.zeros(total, np.int64)
    ymax = np.zeros(total, np.int64)
    np.minimum.at(xmin, flat, cols)
    np.minimum.at(ymin, flat, rows)
    np.maximum.at(xmax, flat, cols)
    np.maximum.at(ymax, flat, rows)

    # Number objects, and the blobs they came from, in reading order.
    order = sorted(range(1, total), key=lambda label: (cy[label], cx[label]))
    relabel = np.zeros(total, np.int32)
    blob_ids = {}
    objects = []
    for object_id, label in enumerate(order, start=1):
        relabel[label] = object_id
        blob, pieces_in_blob = pieces[label - 1]
        blob_id = blob_ids.setdefault(blob, len(blob_ids) + 1)
        edge_clipped = bool(
            xmin[label] <= edge_px or ymin[label] <= edge_px
            or xmax[label] >= width - 1 - edge_px or ymax[label] >= height - 1 - edge_px
        )
        objects.append({
            "object_id": object_id,
            "blob_id": blob_id,
            "split": pieces_in_blob > 1,
            "edge_clipped": edge_clipped,
            "possible_cluster": blob in possible_clusters,
            "area_px": int(object_area[label]),
            "centroid": (float(cx[label]), float(cy[label])),
            "bbox": (int(xmin[label]), int(ymin[label]),
                     int(xmax[label] - xmin[label] + 1), int(ymax[label] - ymin[label] + 1)),
        })

    return {
        "labels": relabel[objects_image],
        "objects": objects,
        "rejected": rejected,
        "blob_count": int(keep.sum()),
        "area_estimate": area_estimate_count(
            [areas[blob] for blob in np.flatnonzero(keep)],
            [areas[blob] for blob, pieces_in_blob in dict(pieces).items() if pieces_in_blob == 1],
        ),
        "typical_area_px": reference,
        "seed_radius_px": seed_radius,
    }


def area_estimate_count(blob_areas, single_areas):
    """Count each blob as ``round(area / median single-object area)``, at least 1.

    An independent cross-check on the watershed count: where the two disagree,
    blobs were over- or under-split. ``None`` when no blob held a single object.
    """
    if not len(single_areas):
        return None
    single = float(np.median(single_areas))
    return int(sum(max(1, int(round(area / single))) for area in blob_areas))


def measure_object(object_mask, px_per_cm_width=None, px_per_cm_height=None):
    """Measure one object's binary mask (or crop of it).

    Returns pixel measures (``area_px``, ``length_px``, ``width_px``), the
    scale-free shape measures, and -- when both scales are given -- ``area_cm2``,
    ``length_cm``, ``width_cm`` and ``perimeter_cm`` (otherwise ``None``).
    Without a scale, the shape measures assume square pixels.
    """
    white = _white(object_mask) if object_mask.dtype != bool else object_mask.astype(np.uint8)
    area_px = int(white.sum())
    scaled = bool(px_per_cm_width and px_per_cm_height)
    sx = 1.0 / px_per_cm_width if scaled else 1.0
    sy = 1.0 / px_per_cm_height if scaled else 1.0
    result = {
        "area_px": area_px, "length_px": None, "width_px": None,
        "area_cm2": None, "length_cm": None, "width_cm": None, "perimeter_cm": None,
        "circularity": None, "roundness": None, "aspect_ratio": None,
    }
    if not area_px:
        return result

    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    centres = np.concatenate([c.reshape(-1, 2) for c in contours]).astype(np.float64)
    corners = (centres[:, None, :] + _PIXEL_CORNERS[None]).reshape(-1, 2)

    def _rect_sides(points):
        (_, _), (side_a, side_b), _ = cv2.minAreaRect(points.astype(np.float32))
        return max(side_a, side_b), min(side_a, side_b)

    result["length_px"], result["width_px"] = (float(v) for v in _rect_sides(corners))
    scale = np.array([sx, sy])
    length, width = (float(v) for v in _rect_sides(corners * scale))
    perimeter = float(sum(
        cv2.arcLength((c.reshape(-1, 2) * scale).astype(np.float32).reshape(-1, 1, 2), True)
        for c in contours
    ))
    area = area_px * sx * sy

    moments = cv2.moments(white, binaryImage=True)
    # Pixel moments plus each pixel's own spread (1/12 per axis), then the scale.
    cxx = (moments["mu20"] / moments["m00"] + 1 / 12) * sx * sx
    cyy = (moments["mu02"] / moments["m00"] + 1 / 12) * sy * sy
    cxy = moments["mu11"] / moments["m00"] * sx * sy
    spread = math.sqrt(((cxx - cyy) / 2) ** 2 + cxy ** 2)
    major = 4 * math.sqrt((cxx + cyy) / 2 + spread)
    minor = 4 * math.sqrt(max((cxx + cyy) / 2 - spread, 0.0))
    if major > 0 and minor > 0:
        # ImageJ scales the fitted ellipse to the object's own area.
        fit = math.sqrt(area / (math.pi * major * minor / 4))
        major, minor = major * fit, minor * fit
        result["roundness"] = 4 * area / (math.pi * major ** 2)
        result["aspect_ratio"] = major / minor
    if perimeter > 0:
        result["circularity"] = 4 * math.pi * area / perimeter ** 2
    if scaled:
        result.update(area_cm2=area, length_cm=length, width_cm=width, perimeter_cm=perimeter)
    return result


def measure_objects(found, px_per_cm_width=None, px_per_cm_height=None):
    """Measure every object :func:`find_objects` returned; one dict per object."""
    labels = found["labels"]
    measured = []
    for obj in found["objects"]:
        x, y, w, h = obj["bbox"]
        crop = (labels[y:y + h, x:x + w] == obj["object_id"]).astype(np.uint8) * 255
        measured.append({**obj, **measure_object(crop, px_per_cm_width, px_per_cm_height)})
    return measured


def objects_overlay(image, found):
    """Draw numbered object outlines on a copy of ``image`` (BGR).

    Whole objects are outlined green, objects split from a touching group orange,
    unsplit objects with the area of several (possible clumps) magenta, and
    objects at the image edge red; rejected debris is boxed in grey.
    """
    overlay = image.copy()
    labels = found["labels"]
    if not found["objects"]:
        for x, y, w, h in found["rejected"]:
            cv2.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), (160, 160, 160), 1)
        return overlay
    as_float = labels.astype(np.float32)
    edges = (labels > 0) & (cv2.dilate(as_float, _EIGHT) != cv2.erode(as_float, _EIGHT))
    radius = max(found["seed_radius_px"], 1.0)
    thickness = max(1, int(round(radius / 12)))
    if thickness > 1:
        edges = cv2.dilate(edges.astype(np.uint8), _EIGHT, iterations=thickness - 1).astype(bool)
    colours = np.zeros((len(found["objects"]) + 1, 3), np.uint8)
    for obj in found["objects"]:
        colours[obj["object_id"]] = (
            (0, 0, 255) if obj["edge_clipped"]
            else (255, 0, 255) if obj["possible_cluster"]
            else (0, 140, 255) if obj["split"]
            else (0, 200, 0)
        )
    # Thickened edges spill onto the background; colour them by the nearest object.
    nearest = cv2.dilate(as_float, _EIGHT, iterations=thickness).astype(np.int32)
    overlay[edges] = colours[np.where(labels > 0, labels, nearest)[edges]]
    for x, y, w, h in found["rejected"]:
        cv2.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), (160, 160, 160), thickness)
    font_scale = max(0.3, radius / 30)
    for obj in found["objects"]:
        cx, cy = obj["centroid"]
        text = str(obj["object_id"])
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        origin = (int(round(cx - tw / 2)), int(round(cy + th / 2)))
        cv2.putText(overlay, text, origin, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), thickness + 2, cv2.LINE_AA)
        cv2.putText(overlay, text, origin, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (0, 0, 0), thickness, cv2.LINE_AA)
    return overlay
