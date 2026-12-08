# flake8: noqa
# pyright: reportMissingImports=false
# Standard library imports
import math
import os
import re
import csv
import json
import threading
from itertools import combinations
import concurrent.futures
from pathlib import Path
from . import __version__

# Some ops (e.g. antialiased bicubic upsampling in RF-DETR preprocessing) are not
# yet implemented for Apple's MPS backend. Enabling this fallback runs only those
# missing ops on CPU. Must be set before torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# Third-party libraries
import numpy as np
import cv2

# Optional "enhanced QR reading" backends. The default install decodes QR codes
# with OpenCV only (no system libraries). Installing the optional extra --
#   pip install "mats-morpho[qr]"
# -- adds the pyzbar and qreader fallbacks, which recover marginal codes (glare,
# skew, blur) that OpenCV misses. pyzbar additionally needs the system library
# `zbar`. Both are imported behind a guard so a lightweight install runs fine
# without either one.
try:
    from pyzbar.pyzbar import decode as _pyzbar_decode
except Exception:  # pragma: no cover - optional dependency (and its system lib)
    _pyzbar_decode = None

try:
    from qreader import QReader as _QReader
except Exception:  # pragma: no cover - optional dependency
    _QReader = None

# Template-dimension parsing lives in its own dependency-light module so the
# Template Creator page can import it without pulling in torch/rfdetr/cv2.
# Re-exported here to preserve the historical `core.parse_template_dimensions` API.
from .dimensions import TEMPLATE_DIM_PATTERN, parse_template_dimensions

# Scale math and results-row construction live in their own dependency-light
# module so they can be unit-tested without importing torch/rfdetr/cv2.
# Re-exported here to preserve the historical `core.RESULTS_FIELDNAMES` etc. API.
from .scaling import (
    RESULTS_FIELDNAMES,
    COMPACT_RESULTS_FIELDNAMES,
    NA_VALUE,
    full_results_fieldnames,
    compact_results_fieldnames,
    px_per_cm_axes,
    measurement_na_row,
    measurement_row,
    converted_measurement_row,
    compact_measurement_row,
    validate_results_unit,
    px_per_cm_from_dpi,
    seed_summary_fieldnames,
    seed_object_fieldnames,
    seed_summary_na_row,
    converted_seed_summary_row,
    converted_seed_object_row,
)

# Threshold presets live in a dependency-light module so the CLI parser can
# validate them without importing torch. Re-exported for `core.THRESHOLD_LEVELS`.
from .thresholds import THRESHOLD_LEVELS

# Pre-cleanup measurements drop pieces touching the border or far from the leaf,
# then, at a clean size above 0, small specks and holes.
from .mask_cleanup import clear_margin, raw_measurement_mask
from .mask_settings import (
    ACQUISITION_DEFAULT,
    CLEAN_MARGIN_DEFAULT,
    CLEAN_SIZE_DEFAULT,
    MIN_AREA_FRAC_DEFAULT,
    OBJECT_MODE_DEFAULT,
    SPLIT_DEFAULT,
    SPLIT_STRENGTH_DEFAULT,
    STRAY_GAP_DEFAULT,
    checked_acquisition,
    checked_clean_margin,
    checked_clean_size,
    checked_min_area_frac,
    checked_object_mode,
    checked_scan_dpi,
    checked_split_method,
    checked_split_strength,
    checked_stray_gap,
)

# Seed counting: every object in the mask, not just the largest.
from .mask_cleanup import margin_width
from .objects import find_objects, measure_objects, objects_overlay

# Checkpoint resolution and constants live in mats.paths; re-exported for API
# compatibility with callers that read core.RF_DETR_MARKER_CHECKPOINT etc.
from .paths import (
    RF_DETR_MARKER_CHECKPOINT,
    BIREFNET_CHECKPOINT,
    _resolve_checkpoint,
)
from .devices import available_cpu_workers, birefnet_device_report, worker_risk_report

RF_DETR_MARKER_RESOLUTION = 1120
RF_DETR_MARKER_POSITIONAL_ENCODING_SIZE = 44
RF_DETR_MARKER_CONFIDENCE = 0.5
RF_DETR_MARKER_PAD_COLOR = (0, 0, 0)
BIREFNET_IMAGE_SIZE = 2048
BIREFNET_THRESHOLD = 0.5
BIREFNET_MEAN = [0.485, 0.456, 0.406]
BIREFNET_STD = [0.229, 0.224, 0.225]
TARGET_BOX_SUFFIX = "_target_box"
_MARKER_MODELS = {}
_MARKER_MODEL_LOCK = threading.Lock()
_MARKER_INFERENCE_LOCKS = {}
_MARKER_INFERENCE_LOCKS_GUARD = threading.Lock()
_BIREFNET_MODELS = {}
_BIREFNET_MODEL_LOCK = threading.Lock()

def resolve_rfdetr_device(device_override=None):
    if device_override is not None:
        return device_override
    forced_device = os.environ.get("RF_DETR_DEVICE")
    if forced_device:
        return forced_device.lower()
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return "mps"
    return "cpu"


def get_marker_model(device_override=None):
    """Lazy-load one RF-DETR model per requested device."""
    device = resolve_rfdetr_device(device_override)
    if device not in _MARKER_MODELS:
        with _MARKER_MODEL_LOCK:
            if device in _MARKER_MODELS:
                return _MARKER_MODELS[device]
            from . import weights
            from rfdetr import RFDETRLarge

            checkpoint = weights.ensure_weight("rf-detr")  # resolves or auto-fetches once
            model = RFDETRLarge(
                resolution=RF_DETR_MARKER_RESOLUTION,
                # Trial 00168 was trained at 1120 px with a learned 44 x 44
                # positional-embedding grid, interpolated during inference.
                positional_encoding_size=RF_DETR_MARKER_POSITIONAL_ENCODING_SIZE,
                num_classes=1,
                pretrain_weights=str(checkpoint),
                device=device,
            )
            if device != "mps":
                try:
                    model.optimize_for_inference()
                except Exception as exc:
                    print(f"RF-DETR optimize_for_inference() skipped on {device}: {exc}")
            _MARKER_MODELS[device] = model
    return _MARKER_MODELS[device]


def _marker_inference_lock(device):
    """Return the single inference lane used by a CUDA/MPS RF-DETR model."""
    if not (str(device).startswith("cuda") or str(device) == "mps"):
        return None
    with _MARKER_INFERENCE_LOCKS_GUARD:
        return _MARKER_INFERENCE_LOCKS.setdefault(str(device), threading.Lock())


def pad_to_square_for_rfdetr(
    pil_img,
    target_size=RF_DETR_MARKER_RESOLUTION,
    fill=RF_DETR_MARKER_PAD_COLOR,
):
    from PIL import Image

    orig_w, orig_h = pil_img.size
    scale = target_size / max(orig_w, orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))
    resized = pil_img.resize((new_w, new_h), Image.BILINEAR)

    pad_left = (target_size - new_w) // 2
    pad_top = (target_size - new_h) // 2

    canvas = Image.new("RGB", (target_size, target_size), fill)
    canvas.paste(resized, (pad_left, pad_top))

    pad_info = {
        "orig_w": orig_w,
        "orig_h": orig_h,
        "scale": scale,
        "pad_left": pad_left,
        "pad_top": pad_top,
    }
    return canvas, pad_info


def unpad_xyxy(xyxy, pad_info):
    boxes = np.asarray(xyxy, dtype=np.float32)
    single_box = boxes.ndim == 1
    boxes = boxes.reshape(-1, 4).copy()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_info["pad_left"]) / pad_info["scale"]
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_info["pad_top"]) / pad_info["scale"]
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, pad_info["orig_w"])
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, pad_info["orig_h"])
    return boxes[0] if single_box else boxes


def detect_marker_geometry(image_bgr, confidence=RF_DETR_MARKER_CONFIDENCE, device_override=None):
    from PIL import Image

    pil_img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    padded_img, pad_info = pad_to_square_for_rfdetr(pil_img)
    device = resolve_rfdetr_device(device_override)
    model = get_marker_model(device_override)
    inference_lock = _marker_inference_lock(device)
    if inference_lock is None:
        detections = model.predict(padded_img, threshold=confidence)
    else:
        # Hybrid Otsu workers share a single GPU model. Serializing only this
        # inference call prevents concurrent VRAM pressure while CPU stages of
        # other images continue in parallel.
        with inference_lock:
            detections = model.predict(padded_img, threshold=confidence)
    xyxy = np.asarray(detections.xyxy, dtype=np.float32)
    if xyxy.size == 0:
        return np.empty((0, 2), dtype=np.int32), np.empty((0, 4), dtype=np.int32)

    mapped_xyxy = unpad_xyxy(xyxy, pad_info)
    centers = np.column_stack(
        (
            (mapped_xyxy[:, 0] + mapped_xyxy[:, 2]) / 2.0,
            (mapped_xyxy[:, 1] + mapped_xyxy[:, 3]) / 2.0,
        )
    )
    return np.rint(centers).astype(np.int32), np.rint(mapped_xyxy).astype(np.int32)


def detect_marker_centers(image_bgr, confidence=RF_DETR_MARKER_CONFIDENCE, device_override=None):
    centers, _ = detect_marker_geometry(image_bgr, confidence=confidence, device_override=device_override)
    return centers


def resolve_birefnet_device(device_override=None):
    import torch

    if device_override is not None:
        return torch.device(device_override)
    report = birefnet_device_report()
    if report.severity == "error":
        raise RuntimeError(report.detail)
    return torch.device(report.device)


def get_birefnet_model(device_override=None):
    """Lazy-load one locally installed fine-tuned BiRefNet model per device.

    The model definition ships with MATS.  A selected BiRefNet run therefore
    never retrieves remote model code or upstream weights; it only uses the
    locally resolved MATS checkpoint.
    """
    device = resolve_birefnet_device(device_override)
    cache_key = str(device)
    if cache_key not in _BIREFNET_MODELS:
        with _BIREFNET_MODEL_LOCK:
            if cache_key in _BIREFNET_MODELS:
                return _BIREFNET_MODELS[cache_key]
            from . import weights
            from .birefnet_runtime import require_birefnet_dependencies
            from .models.birefnet import create_birefnet_model

            require_birefnet_dependencies()
            checkpoint = weights.require_local_weight("birefnet")
            import torch

            model = create_birefnet_model()
            ckpt = torch.load(
                str(checkpoint),
                map_location=device,
                weights_only=True,
            )
            state_dict = ckpt.get("model_state_dict", ckpt)
            model.load_state_dict(state_dict, strict=True)
            model = model.to(device)
            model.eval()
            _BIREFNET_MODELS[cache_key] = model
    return _BIREFNET_MODELS[cache_key]


def _preprocess_birefnet_image(image_bgr, image_size=BIREFNET_IMAGE_SIZE):
    import torch
    from PIL import Image

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb).convert("RGB")
    pil_img = pil_img.resize((image_size, image_size), Image.BILINEAR)
    tensor = torch.from_numpy(np.array(pil_img)).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(BIREFNET_MEAN).view(3, 1, 1)
    std = torch.tensor(BIREFNET_STD).view(3, 1, 1)
    tensor = (tensor - mean) / std
    return tensor.unsqueeze(0)


def predict_birefnet_mask(
    image_bgr,
    image_size=BIREFNET_IMAGE_SIZE,
    threshold=BIREFNET_THRESHOLD,
    device_override=None,
):
    """Predict a single-channel 0/255 leaf foreground mask for a BGR image."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        model = get_birefnet_model(device_override)
        device = resolve_birefnet_device(device_override)
        orig_h, orig_w = image_bgr.shape[:2]
        inp = _preprocess_birefnet_image(image_bgr, image_size=image_size).to(device)

        outputs = model(inp)
        pred = outputs[-1] if isinstance(outputs, (list, tuple)) else outputs
        pred = torch.sigmoid(pred)
        pred = F.interpolate(
            pred,
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        )
        return (pred[0, 0].cpu().numpy() > threshold).astype(np.uint8) * 255

# QReader instantiation downloads a detector model, so defer it until an
# enhanced decode is actually needed (and only if the optional extra is present).
_qreader_instance = None


def _get_qreader():
    """Return a cached QReader, or None when the enhanced extra isn't installed."""
    global _qreader_instance
    if _QReader is None:
        return None
    if _qreader_instance is None:
        try:
            _qreader_instance = _QReader()
        except Exception:  # pragma: no cover - depends on optional model/runtime state
            return None
    return _qreader_instance


# True when the optional "enhanced QR reading" extra (pyzbar/qreader) is usable.
def _enhanced_qr_available():
    return _pyzbar_decode is not None or _QReader is not None


def available_qr_backend_fields():
    """Return trace columns for QR decoders usable in this Python process."""
    fields = ["qr_opencv"]
    if _pyzbar_decode is not None:
        fields.append("qr_pyzbar_zbar")
    if _QReader is not None:
        fields.append("qr_qreader")
    return tuple(fields)


def _three_pronged_qr_with_trace(gray_img, backend_fields=None):
    """Decode a QR code and record every available fallback's outcome."""
    backend_fields = (
        available_qr_backend_fields() if backend_fields is None else tuple(backend_fields)
    )
    trace = {field: "unused" for field in backend_fields}
    retval = False
    readby = "FAIL"

    # First attempt with OpenCV -- always available, the lightweight default.
    qcd = cv2.QRCodeDetector()
    try:
        retval, decoded_info, points, _straight_qrcode = qcd.detectAndDecodeMulti(gray_img)
    except Exception:  # pragma: no cover - OpenCV runtime failure
        retval, decoded_info, points = False, None, None
    if "qr_opencv" in trace:
        trace["qr_opencv"] = "success" if retval else "failed"
    if retval:
        points = points.squeeze().astype(np.int64)
        readby = "OpenCV"
        return retval, decoded_info, points, readby, trace

    # Enhanced backends (optional "mats-morpho[qr]" extra). If OpenCV fails and
    # pyzbar is installed, try it next.
    if "qr_pyzbar_zbar" in trace:
        try:
            decoded_objects = _pyzbar_decode(gray_img)
        except Exception:  # pragma: no cover - optional native decoder failure
            decoded_objects = ()
        if decoded_objects:
            for obj in decoded_objects:
                try:
                    decoded_info = obj.data.decode("utf-8")
                    points = np.array([[p.x, p.y] for p in obj.polygon])
                except (AttributeError, UnicodeDecodeError):
                    continue
                retval = True
                readby = "pyzbar"
                trace["qr_pyzbar_zbar"] = "success"
                return retval, decoded_info, points, readby, trace
        trace["qr_pyzbar_zbar"] = "failed"

    # If pyzbar fails or is unavailable, try qreader when it's installed.
    if "qr_qreader" in trace:
        _qr = _get_qreader()
    else:
        _qr = None
    if _qr is not None:
        try:
            decoded_values = _qr.detect_and_decode(image=gray_img) or ()
            decoded_list = _qr.detect(image=gray_img) or ()
        except Exception:  # pragma: no cover - optional model/runtime failure
            decoded_values = ()
            decoded_list = ()
        if isinstance(decoded_values, str):
            decoded_values = (decoded_values,)
        for decoded_info, detected in zip(decoded_values, decoded_list):
            if not decoded_info or not isinstance(detected, dict):
                continue
            points = detected.get("quad_xy")
            if points is None:
                continue
            try:
                points = np.asarray(points).astype(np.int64).squeeze()
            except (TypeError, ValueError):
                continue
            retval = True
            readby = "qreader"
            trace["qr_qreader"] = "success"
            return retval, decoded_info, points, readby, trace
    if "qr_qreader" in trace:
        trace["qr_qreader"] = "failed"

    return retval, None, None, readby, trace


def three_pronged_qr(gray_img):
    """Return the legacy four-value QR decode result without trace details."""
    retval, decoded_info, points, readby, _trace = _three_pronged_qr_with_trace(gray_img)
    return retval, decoded_info, points, readby

# Order markers in clockwise order, starting with top left
def order_points_clockwise(pts):
    # sort the points based on their x-coordinates
    xSorted = pts[np.argsort(pts[:, 0]), :]

    # grab the left-most and right+most points from the sorted
    # x+roodinate points
    leftMost = xSorted[:2, :]
    rightMost = xSorted[2:, :]

    # now, sort the left-most coordinates according to their
    # y+coordinates so we can grab the top+left and bottom+left
    # points, respectively
    leftMost = leftMost[np.argsort(leftMost[:, 1]), :]
    (tl, bl) = leftMost

    # now, sort the right-most coordinates according to their
    # y-coordinates so we can grab the top-right and bottom-right
    # points, respectively
    rightMost = rightMost[np.argsort(rightMost[:, 1]), :]
    (tr, br) = rightMost

    # return the coordinates in top-left, top-right,
    # bottom-right, and bottom-left order
    return np.array([tl, tr, br, bl], dtype="int32")

# Perspective transform function
def perspective_transform(image, corners):
    def order_corner_points(corners):
        # Convert to numpy array for easier manipulation
        corners = np.array(corners, dtype="float32").squeeze()

        # Initialize a list of coordinates that will be ordered
        rect = np.zeros((4, 2), dtype="float32")

        # The top-left point will have the smallest sum, whereas the bottom-right point will have the largest sum
        s = corners.sum(axis=1)
        rect[0] = corners[np.argmin(s)]  # Top-left has the smallest sum
        rect[2] = corners[np.argmax(s)]  # Bottom-right has the largest sum

        # The top-right point will have the smallest difference, whereas the bottom-left will have the largest difference
        diff = np.diff(corners, axis=1)
        rect[1] = corners[np.argmin(diff)]  # Top-right has the smallest difference
        rect[3] = corners[np.argmax(diff)]  # Bottom-left has the largest difference
        top_l, top_r, bottom_r, bottom_l = rect[0], rect[1], rect[2], rect[3]
        return (top_l, top_r, bottom_r, bottom_l)

    # Order points in clockwise order
    ordered_corners = order_corner_points(corners)
    top_l, top_r, bottom_r, bottom_l = ordered_corners

    # Determine width of new image which is the max distance between 
    # (bottom right and bottom left) or (top right and top left) x-coordinates
    width_A = np.sqrt(((bottom_r[0] - bottom_l[0]) ** 2) + ((bottom_r[1] - bottom_l[1]) ** 2))
    width_B = np.sqrt(((top_r[0] - top_l[0]) ** 2) + ((top_r[1] - top_l[1]) ** 2))
    width = max(int(width_A), int(width_B))

    # Determine height of new image which is the max distance between 
    # (top right and bottom right) or (top left and bottom left) y-coordinates
    height_A = np.sqrt(((top_r[0] - bottom_r[0]) ** 2) + ((top_r[1] - bottom_r[1]) ** 2))
    height_B = np.sqrt(((top_l[0] - bottom_l[0]) ** 2) + ((top_l[1] - bottom_l[1]) ** 2))
    height = max(int(height_A), int(height_B))

    # Construct new points to obtain top-down view of image in 
    # top_r, top_l, bottom_l, bottom_r order
    dimensions = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], 
                    [0, height - 1]], dtype = "float32")

    # Convert to Numpy format
    ordered_corners = np.array(ordered_corners, dtype="float32")

    # Find perspective transform matrix
    matrix = cv2.getPerspectiveTransform(ordered_corners, dimensions)

    # Return the transformed image
    return cv2.warpPerspective(image, matrix, (width, height))


def apply_affine_transform(points, mat):
    """Apply a 2x3 affine transform (from cv2.getRotationMatrix2D) to Nx2 points."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if pts.size == 0:
        return pts
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    hom = np.hstack([pts, ones])
    transformed = hom @ mat.T
    return transformed

def find_best_corner_points(coordinates_array):
    if len(coordinates_array) > 4:
        min_variance = float('inf')

        # Iterate through all combinations of four points
        for combination in combinations(coordinates_array, 4):
            combination = np.array(combination)
            # Calculate the pairwise distances
            dists = [np.linalg.norm(combination[i] - combination[j]) for i in range(4) for j in range(i + 1, 4)]
            variance = np.var(dists)
            if variance < min_variance:
                min_variance = variance
                corner_points = combination
        return order_points_clockwise(corner_points)
    else:
        return order_points_clockwise(coordinates_array)


def get_input_images(input_dir):
    try:
        # Ensure the input directory exists
        if not os.path.isdir(input_dir):
            raise ValueError(f"The directory {input_dir} does not exist or is not a directory.")
        else:
            # List only valid image files in the directory (skip hidden files like .DS_Store)
            valid_exts = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}
            input_images = []
            for f in os.listdir(input_dir):
                if f.startswith('.'):
                    continue
                p = os.path.join(input_dir, f)
                if not os.path.isfile(p):
                    continue
                _, ext = os.path.splitext(f)
                if ext.lower() not in valid_exts:
                    continue
                input_images.append(p)
            return input_images
    except Exception:
        return []


def is_target_box_image(input_image):
    file_stem = os.path.splitext(os.path.basename(input_image))[0]
    return TARGET_BOX_SUFFIX in file_stem


def target_box_sample_id(input_image):
    file_stem = os.path.splitext(os.path.basename(input_image))[0]
    if file_stem.endswith(TARGET_BOX_SUFFIX):
        return file_stem[:-len(TARGET_BOX_SUFFIX)]
    return file_stem.replace(TARGET_BOX_SUFFIX, "", 1)


# Resolutions that image writers record when they know nothing about the real
# one; a scan carrying one of these has no trustworthy DPI.
PLACEHOLDER_DPI = frozenset({1, 72, 96})


def read_image_dpi(input_image):
    """Return the ``(x, y)`` resolution recorded in an image file, in dots per inch.

    Returns ``None`` when the file records none, or only a placeholder such as
    72 or 96 dpi, which writers store by default and which says nothing about the
    scanner. Resizing a scan without updating its resolution also makes this
    wrong, so ``--scan-dpi`` always takes precedence.
    """
    from PIL import Image

    try:
        with Image.open(input_image) as image:
            dpi = image.info.get("dpi")
        dpi_x, dpi_y = float(dpi[0]), float(dpi[1])
    except Exception:
        return None
    if not (math.isfinite(dpi_x) and math.isfinite(dpi_y)) or dpi_x <= 0 or dpi_y <= 0:
        return None
    if round(dpi_x) in PLACEHOLDER_DPI or round(dpi_y) in PLACEHOLDER_DPI:
        return None
    return dpi_x, dpi_y


def threshold_mask(target_box, threshold_value):
    gray_img = cv2.cvtColor(target_box, cv2.COLOR_BGR2GRAY)
    if threshold_value is None:
        _, binary_mask = cv2.threshold(
            gray_img,
            0,
            255,
            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
        )
    else:
        _, binary_mask = cv2.threshold(
            gray_img,
            threshold_value,
            255,
            cv2.THRESH_BINARY_INV,
        )
    return binary_mask


def white_out_marker_boxes(image_bgr, marker_boxes):
    whitefilled_image = image_bgr.copy()
    if marker_boxes.size == 0:
        return whitefilled_image

    img_h, img_w = whitefilled_image.shape[:2]
    for x1, y1, x2, y2 in marker_boxes.astype(int):
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w - 1, x2), min(img_h - 1, y2)
        whitefilled_image[y1:y2 + 1, x1:x2 + 1] = 255
    return whitefilled_image


def clean_leaf_mask(binary_mask, *, fill_holes=True):
    # Re-join tiny breaks using morphological closing (dilate then erode).
    h, w = binary_mask.shape[:2]
    k = max(3, min(11, ((min(h, w) // 300) * 2) + 3))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    binary_mask = cv2.morphologyEx(
        binary_mask, cv2.MORPH_CLOSE, kernel, iterations=2
    )

    # Keep only the largest object, which should be the leaf.
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)
        largest_mask = np.zeros(binary_mask.shape, dtype=np.uint8)
        cv2.drawContours(largest_mask, [largest_contour], -1, (255), thickness=cv2.FILLED)
        binary_mask = (
            largest_mask if fill_holes else cv2.bitwise_and(binary_mask, largest_mask)
        )

    return binary_mask


def unfilled_leaf_mask(raw_mask, clean_margin=CLEAN_MARGIN_DEFAULT):
    """MATS cleanup without flash fill, after clearing the template's edge margin.

    Used by Remove flashfill. The margin goes first so the printed box outline
    can never be kept as, or joined to, the largest object.
    """
    return clean_leaf_mask(clear_margin(raw_mask, clean_margin), fill_holes=False)


def keep_largest_mask_component(binary_mask):
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_contour) <= 0:
        return None

    largest_mask = np.zeros(binary_mask.shape, dtype=np.uint8)
    cv2.drawContours(largest_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
    return largest_mask


MASK_METHODS = ("threshold", "birefnet")


def resolve_mask_methods(mask_method):
    """Normalize a mask-method choice into an ordered tuple of methods.

    Accepts ``"threshold"``, ``"birefnet"``, ``"both"``, or an iterable of
    method names. Duplicates are dropped; order follows the input, except that
    ``"both"`` expands to ``MASK_METHODS`` order.
    """
    if isinstance(mask_method, str):
        methods = MASK_METHODS if mask_method == "both" else (mask_method,)
    else:
        methods = tuple(dict.fromkeys(mask_method or ()))
    if not methods:
        raise ValueError("choose at least one mask method")
    unknown = [method for method in methods if method not in MASK_METHODS]
    if unknown:
        raise ValueError(f"Unknown segmentation method: {unknown[0]}")
    return methods


def method_suffixed_path(path, method):
    """Insert ``_{method}`` before the extension: results.csv -> results_threshold.csv."""
    root, ext = os.path.splitext(path)
    return f"{root}_{method}{ext}"


def create_leaf_mask(target_box, mask_method, threshold_value, device_override=None):
    _, cleaned = segment_leaf(target_box, mask_method, threshold_value, device_override)
    return cleaned


def segment_leaf(target_box, mask_method, threshold_value, device_override=None, cleanup=True):
    """Return the binary segmentation before and after measurement cleanup.

    ``cleanup=False`` skips the single-leaf cleanup and returns ``(raw, None)``;
    seed counting measures every object, so it never keeps only the largest.
    """
    if mask_method == "threshold":
        raw = threshold_mask(target_box, threshold_value)
    elif mask_method == "birefnet":
        raw = predict_birefnet_mask(target_box, device_override=device_override)
    else:
        raise ValueError(f"Unknown segmentation method: {mask_method}")
    if not np.any(raw):
        return None, None
    return raw, clean_leaf_mask(raw.copy()) if cleanup else None


def build_overlay_image(target_box, binary_mask, color=(255, 0, 255), alpha=0.4):
    mask_bool = binary_mask.astype(bool)
    tint = np.full_like(target_box, color, dtype=target_box.dtype)
    blended = cv2.addWeighted(target_box, 1.0 - alpha, tint, alpha, 0)
    overlay = target_box.copy()
    overlay[mask_bool] = blended[mask_bool]
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    thickness = max(2, min(6, min(target_box.shape[:2]) // 300))
    cv2.drawContours(overlay, contours, -1, color, thickness)
    return overlay


def build_cutout_image(target_box, binary_mask):
    return cv2.bitwise_and(target_box, target_box, mask=binary_mask)


def leaf_bounding_rect(binary_mask):
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_contour) <= 0:
        return None
    return cv2.boundingRect(largest_contour)


def measurement_bounding_rect(binary_mask, measurement_source="cleaned"):
    if measurement_source == "cleaned":
        return leaf_bounding_rect(binary_mask)
    if measurement_source != "pre-cleanup":
        raise ValueError("measurement_source must be 'cleaned' or 'pre-cleanup'")
    ys, xs = np.nonzero(binary_mask == 255)
    if not len(xs):
        return None
    x, y = int(xs.min()), int(ys.min())
    return x, y, int(xs.max()) - x + 1, int(ys.max()) - y + 1


def draw_measurement_axes(target_box, binary_mask, measurement_source="cleaned"):
    rect = measurement_bounding_rect(binary_mask, measurement_source)
    if rect is None:
        return None

    x, y, w, h = rect
    if w <= 0 or h <= 0:
        return None

    annotated = target_box.copy()
    x2 = x + w - 1
    y2 = y + h - 1
    center_x = x + (w // 2)
    center_y = y + (h // 2)
    thickness = max(3, min(15, min(target_box.shape[:2]) // 180))

    cv2.line(annotated, (x, center_y), (x2, center_y), (0, 255, 0), thickness, cv2.LINE_AA)
    cv2.line(annotated, (center_x, y), (center_x, y2), (255, 0, 255), thickness, cv2.LINE_AA)
    return annotated


def save_measurement_axes_image(output_dir, file_name, target_box, binary_mask):
    if output_dir is False:
        return

    annotated = draw_measurement_axes(target_box, binary_mask)
    if annotated is None:
        return

    output_path = os.path.join(output_dir, f"{file_name}_measurement_axes.jpg")
    cv2.imwrite(output_path, annotated)


def measurement_row_from_mask(
    sample_id,
    binary_mask,
    px_per_cm_width,
    px_per_cm_height,
    measurement_source="cleaned",
):
    if measurement_source not in ("cleaned", "pre-cleanup"):
        raise ValueError("measurement_source must be 'cleaned' or 'pre-cleanup'")
    if px_per_cm_width is None or px_per_cm_height is None:
        return measurement_na_row(sample_id, "SCALE: physical dimensions unavailable")
    if px_per_cm_width <= 0 or px_per_cm_height <= 0:
        return measurement_na_row(sample_id, "SCALE: physical dimensions unavailable")

    white_pixels = int(np.sum(binary_mask == 255))
    if white_pixels == 0:
        return measurement_na_row(sample_id, "LEAF_MASK: leaf not detected")

    rect = measurement_bounding_rect(binary_mask, measurement_source)
    if rect is None:
        return measurement_na_row(sample_id, "LEAF_MASK: leaf contour not detected")

    _x, _y, w, h = rect
    return measurement_row(sample_id, white_pixels, w, h, px_per_cm_width, px_per_cm_height)


def write_results_csv(
    result_rows,
    results_path,
    qr_backend_fields=(),
    results_unit="cm",
):
    results_dir = os.path.dirname(os.path.abspath(results_path))
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
    with open(results_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=full_results_fieldnames(qr_backend_fields, results_unit),
        )
        writer.writeheader()
        writer.writerows(
            converted_measurement_row(row, results_unit) for row in result_rows
        )


def write_compact_results_csv(result_rows, results_path, results_unit="cm"):
    results_dir = os.path.dirname(os.path.abspath(results_path))
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
    with open(results_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=compact_results_fieldnames(results_unit),
        )
        writer.writeheader()
        writer.writerows(
            compact_measurement_row(row, results_unit) for row in result_rows
        )


def objects_results_path(results_path):
    """The per-object CSV beside a seed summary CSV: seeds.csv -> seeds_objects.csv."""
    root, ext = os.path.splitext(results_path)
    return f"{root}_objects{ext}"


def write_seed_summary_csv(summary_rows, results_path, qr_backend_fields=(), results_unit="cm"):
    results_dir = os.path.dirname(os.path.abspath(results_path))
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
    with open(results_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=[*seed_summary_fieldnames(results_unit), *qr_backend_fields],
        )
        writer.writeheader()
        writer.writerows(
            converted_seed_summary_row(row, results_unit) for row in summary_rows
        )


def write_seed_objects_csv(object_rows, results_path, results_unit="cm"):
    results_dir = os.path.dirname(os.path.abspath(results_path))
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
    with open(results_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=seed_object_fieldnames(results_unit))
        writer.writeheader()
        writer.writerows(converted_seed_object_row(row, results_unit) for row in object_rows)


def default_worker_count(input_images, output_mode, mask_method, acquisition=ACQUISITION_DEFAULT):
    cpu_default = max(1, available_cpu_workers() // 2)
    if input_images:
        cpu_default = min(cpu_default, len(input_images))
    all_target_boxes = bool(input_images) and all(is_target_box_image(p) for p in input_images)
    # Scans and precomputed target boxes are never marker-detected.
    needs_rfdetr = not all_target_boxes and acquisition != "scan"
    needs_birefnet = output_mode == "masks" and mask_method == "birefnet"

    if needs_birefnet and resolve_birefnet_device().type in {"cuda", "mps"}:
        return 1, "BiRefNet is using GPU/MPS"

    if needs_rfdetr and resolve_rfdetr_device() in {"cuda", "mps"}:
        return 1, "RF-DETR is using GPU/MPS"

    if output_mode == "masks" and mask_method == "threshold" and all_target_boxes:
        return cpu_default, "thresholding precomputed target boxes on CPU"

    if output_mode == "masks" and mask_method == "threshold" and acquisition == "scan":
        return cpu_default, "thresholding scans on CPU"

    return cpu_default, "CPU default"


def failure_report_row(input_image, result=None, exception=None):
    sample_id = os.path.splitext(os.path.basename(input_image))[0]
    status = ""
    if result:
        sample_id = result.get("sample_id", sample_id)
        status = result.get("status", "")
    if exception is not None:
        status = f"EXCEPTION: {exception}"

    if ":" in status:
        stage, failure_mode = status.split(":", 1)
        stage = stage.strip()
        failure_mode = failure_mode.strip()
    else:
        stage = status.strip()
        failure_mode = status.strip()

    return {
        "sample_id": sample_id,
        "input_image": input_image,
        "stage": stage,
        "failure_mode": failure_mode,
        "status": status,
    }


def warning_report_rows(input_image, result):
    rows = []
    for status in result.get("warnings", []) if result else []:
        rows.append(failure_report_row(
            input_image,
            result={
                "sample_id": result.get("sample_id"),
                "status": status,
            },
        ))
    return rows


def write_failure_report(failure_rows, output_dir, file_name="leaf_morpho_failures.csv"):
    if not failure_rows:
        return None

    report_dir = output_dir if output_dir is not False else os.getcwd()
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, file_name)
    fieldnames = ["sample_id", "input_image", "stage", "failure_mode", "status"]
    with open(report_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(failure_rows)
    return report_path


def _na(value):
    return NA_VALUE if value is None else value


def seed_result_rows(sample_id, found, measured, scale_axes, calibration_source, status="ok"):
    """Return ``(summary_row, object_rows)`` in centimeters for one counted image.

    Means cover whole objects only: an object split from a touching group, cut by
    the image edge, or big enough to be an unsplit clump is counted, but its
    outline is not one whole seed's.
    """
    scaled = scale_axes is not None
    object_rows = []
    for obj in measured:
        centre_x, centre_y = obj["centroid"]
        object_rows.append({
            "sample_id": sample_id,
            "object_id": obj["object_id"],
            "blob_id": obj["blob_id"],
            "split": obj["split"],
            "edge_clipped": obj["edge_clipped"],
            "possible_cluster": obj["possible_cluster"],
            "centroid_x_px": round(centre_x, 2),
            "centroid_y_px": round(centre_y, 2),
            "area_cm2": _na(obj["area_cm2"]),
            "length_cm": _na(obj["length_cm"]),
            "width_cm": _na(obj["width_cm"]),
            "perimeter_cm": _na(obj["perimeter_cm"]),
            "circularity": _na(obj["circularity"]),
            "roundness": _na(obj["roundness"]),
            "aspect_ratio": _na(obj["aspect_ratio"]),
            "area_px": obj["area_px"],
            "length_px": _na(obj["length_px"]),
            "width_px": _na(obj["width_px"]),
        })
    whole = [
        obj for obj in measured
        if not (obj["split"] or obj["edge_clipped"] or obj["possible_cluster"])
    ]

    def _mean(key):
        if not scaled or not whole:
            return NA_VALUE
        return sum(obj[key] for obj in whole) / len(whole)

    summary_row = {
        "sample_id": sample_id,
        "count": len(measured),
        "count_measured": len(whole),
        "count_blobs": found["blob_count"],
        "count_split_objects": sum(1 for obj in measured if obj["split"]),
        "count_possible_clusters": sum(1 for obj in measured if obj["possible_cluster"]),
        "count_area_estimate": _na(found["area_estimate"]),
        "count_rejected": len(found["rejected"]),
        "count_edge_clipped": sum(1 for obj in measured if obj["edge_clipped"]),
        "mean_area_cm2": _mean("area_cm2"),
        "mean_length_cm": _mean("length_cm"),
        "mean_width_cm": _mean("width_cm"),
        "px_per_cm_width": scale_axes[0] if scaled else NA_VALUE,
        "px_per_cm_height": scale_axes[1] if scaled else NA_VALUE,
        "calibration_source": calibration_source if scaled else "none",
        "status": status,
    }
    return summary_row, object_rows


# Leaf image process function
def leaf_morpho(
    input_image,
    output_dir,
    template_dimensions=None,
    leaf_model_version=None,
    physical_dimensions=None,
    output_mode="masks",
    mask_method="threshold",
    threshold_value=THRESHOLD_LEVELS["medium"],
    save_measurement_axes=True,
    execution_device="auto",
    qr_backend_fields=None,
    export_options=None,
    measurement_source="cleaned",
    stray_gap=STRAY_GAP_DEFAULT,
    clean_margin=CLEAN_MARGIN_DEFAULT,
    clean_size=CLEAN_SIZE_DEFAULT,
    object_mode=OBJECT_MODE_DEFAULT,
    acquisition=ACQUISITION_DEFAULT,
    split_touching=SPLIT_DEFAULT,
    min_area_frac=MIN_AREA_FRAC_DEFAULT,
    scan_dpi=None,
    split_strength=SPLIT_STRENGTH_DEFAULT,
):
    if measurement_source not in ("cleaned", "pre-cleanup"):
        raise ValueError("measurement_source must be 'cleaned' or 'pre-cleanup'")
    if output_mode != "masks" and measurement_source == "pre-cleanup":
        raise ValueError("pre-cleanup measurements require output_mode='masks'")
    stray_gap = checked_stray_gap(stray_gap)
    clean_margin = checked_clean_margin(clean_margin)
    clean_size = _checked_run_clean_size(clean_size, measurement_source)
    if physical_dimensions is not None:
        template_dimensions = physical_dimensions
    object_mode, acquisition, split_touching, min_area_frac, scan_dpi = _checked_seed_settings(
        object_mode, acquisition, split_touching, min_area_frac, scan_dpi,
        template_dimensions=template_dimensions, output_mode=output_mode,
        measurement_source=measurement_source,
    )
    split_strength = checked_split_strength(split_strength)
    multi_objects = object_mode == "multi"
    na_row = seed_summary_na_row if multi_objects else measurement_na_row
    if execution_device not in {"auto", "cpu", "hybrid"}:
        raise ValueError("execution_device must be 'auto', 'cpu', or 'hybrid'")
    device_override = "cpu" if execution_device == "cpu" else None
    calibration = (
        {"source": "provided", "dimensions": list(template_dimensions)}
        if template_dimensions is not None else None
    )
    is_target_box_input = is_target_box_image(input_image)
    if is_target_box_input:
        file_name = target_box_sample_id(input_image)
    else:
        file_name = os.path.splitext(os.path.basename(input_image))[0]

    if acquisition == "scan":
        qr_backend_fields = ()          # a scan's scale never comes from a QR code
    elif qr_backend_fields is None:
        qr_backend_fields = (
            available_qr_backend_fields() if template_dimensions is None else ()
        )
    else:
        qr_backend_fields = tuple(qr_backend_fields)
    qr_trace = {field: "not_reached" for field in qr_backend_fields}
    methods = resolve_mask_methods(mask_method)
    # With several measurement methods, each writes its own suffixed files and
    # gets its own result; a single method keeps the original file names.
    multi = len(methods) > 1
    options = export_options or {}
    pre_cleanup_methods = tuple(options.get("pre_cleanup_methods", ()))
    artifacts = []
    preview_artifacts = []
    warnings = []

    def _save(kind, image, suffix, method=None, sink=None):
        if output_dir is False:
            return
        path = os.path.join(output_dir, f"{file_name}{suffix}")
        try:
            if not cv2.imwrite(path, image):
                raise OSError("image writer returned false")
        except Exception as exc:
            (warnings if sink is None else sink).append(
                f"EXPORT: {kind} could not be written: {exc}"
            )
            return
        artifacts.append({"path": path, "sample_id": file_name, "kind": kind, "method": method})

    def _save_preview(kind, image, suffix, method=None):
        preview_dir = options.get("preview_dir")
        if not preview_dir:
            return
        path = os.path.join(preview_dir, f"{file_name}{suffix}")
        try:
            if cv2.imwrite(path, image):
                preview_artifacts.append({
                    "path": path, "sample_id": file_name, "kind": kind, "method": method,
                })
        except Exception:
            # Preview availability must not change a specimen's measurement.
            pass

    def _segment_target(target_box):
        """Segment once per method; return its selected measurement mask."""
        segmented = {}
        for method in dict.fromkeys(methods + pre_cleanup_methods):
            measured = method in methods
            # Method-specific warnings stay with that method's result in a
            # multi-method run; otherwise they share the image's warning list.
            method_warnings = [] if measured and multi else warnings
            try:
                raw, cleaned = segment_leaf(
                    target_box, method, threshold_value, device_override,
                    cleanup=not multi_objects,
                )
            except Exception as exc:
                if measured:
                    segmented[method] = (None, str(exc), method_warnings, None)
                else:
                    warnings.append(f"EXPORT: {method} pre-cleanup mask failed: {exc}")
                continue
            if raw is None and multi_objects and measured:
                # An empty mask is a counted image with no objects, not a failure.
                raw = np.zeros(target_box.shape[:2], dtype=np.uint8)
            if raw is None:
                if measured:
                    segmented[method] = (None, None, method_warnings, None)
                else:
                    warnings.append(f"EXPORT: {method} detected no leaf")
                continue
            if method in pre_cleanup_methods:
                _save("pre_cleanup", raw, f"_mask_precleanup_{method}.png", method, method_warnings)
            if not measured:
                continue
            if multi_objects:
                _segment_objects(target_box, method, raw, segmented, method_warnings)
                continue
            # The pre-cleanup export above stays the literal raw mask; the
            # measurement clears the edge margin, drops stray pieces, and at a
            # clean size above 0 removes small specks and fills small holes.
            measurement_mask = (
                raw_measurement_mask(raw, clean_margin, stray_gap, clean_size)
                if measurement_source == "pre-cleanup" else cleaned
            )
            segmented[method] = (measurement_mask, None, method_warnings, None)
            suffix = f"_{method}" if multi else ""
            # The explorer re-cleans the raw mask with each specimen's settings.
            _save_preview(
                "preview_raw_mask", raw, f"_preview_raw_mask{suffix}.png", method
            )
            if measurement_source == "pre-cleanup" or not options.get("cleaned_masks", True):
                _save_preview(
                    "preview_mask", measurement_mask, f"_preview_mask{suffix}.png", method
                )
            if options.get("cleaned_masks", True):
                _save("mask", cleaned, f"_mask{suffix}.png", method, method_warnings)
            if options.get("axes", save_measurement_axes):
                try:
                    axes = draw_measurement_axes(target_box, measurement_mask, measurement_source)
                    if axes is not None:
                        _save("axes", axes, f"_measurement_axes{suffix}.jpg", method, method_warnings)
                except Exception as exc:
                    method_warnings.append(f"EXPORT: axes failed: {exc}")
            if options.get("overlay", False):
                try:
                    _save("overlay", build_overlay_image(target_box, measurement_mask),
                          f"_overlay{suffix}.jpg", method, method_warnings)
                except Exception as exc:
                    method_warnings.append(f"EXPORT: overlay failed: {exc}")
            if options.get("cutout", False):
                try:
                    _save("cutout", build_cutout_image(target_box, measurement_mask),
                          f"_cutout{suffix}.jpg", method, method_warnings)
                except Exception as exc:
                    method_warnings.append(f"EXPORT: cutout failed: {exc}")
        return segmented

    def _segment_objects(target_box, method, raw, segmented, method_warnings):
        """Find every object in ``raw``; the template's printed outline is cleared first."""
        edge = margin_width(raw.shape, clean_margin) if acquisition == "template" else 0
        mask = clear_margin(raw, clean_margin if edge else 0)
        found = find_objects(
            mask, split=split_touching, split_strength=split_strength,
            min_area_frac=min_area_frac, edge_px=edge,
        )
        # The measured mask: objects only, debris gone, holes inside one object filled.
        measurement_mask = np.where(found["labels"] > 0, 255, 0).astype(np.uint8)
        segmented[method] = (measurement_mask, None, method_warnings, found)
        suffix = f"_{method}" if multi else ""
        if options.get("cleaned_masks", True):
            _save("mask", measurement_mask, f"_mask{suffix}.png", method, method_warnings)
        if options.get("objects_overlay", True):
            try:
                _save("objects_overlay", objects_overlay(target_box, found),
                      f"_objects_overlay{suffix}.jpg", method, method_warnings)
            except Exception as exc:
                method_warnings.append(f"EXPORT: objects overlay failed: {exc}")
        if options.get("overlay", False):
            try:
                _save("overlay", build_overlay_image(target_box, measurement_mask),
                      f"_overlay{suffix}.jpg", method, method_warnings)
            except Exception as exc:
                method_warnings.append(f"EXPORT: overlay failed: {exc}")
        if options.get("cutout", False):
            try:
                _save("cutout", build_cutout_image(target_box, measurement_mask),
                      f"_cutout{suffix}.jpg", method, method_warnings)
            except Exception as exc:
                method_warnings.append(f"EXPORT: cutout failed: {exc}")

    def _with_qr_trace(result_row):
        if not qr_trace:
            return result_row
        return {**result_row, **qr_trace}

    def _combined_warnings(extra_warnings):
        combined = list(warnings)
        if extra_warnings is not None and extra_warnings is not warnings:
            combined.extend(extra_warnings)
        return combined

    def _fail(stage: str, msg: str, extra_warnings=None):
        status = f'{stage}: {msg}'
        return {
            'sample_id': file_name,
            'status': status,
            'result_row': _with_qr_trace(na_row(file_name, status)),
            'artifacts': artifacts,
            'preview_artifacts': preview_artifacts,
            'warnings': _combined_warnings(extra_warnings),
        }

    def _ok(result_row, extra_warnings=None, object_rows=None):
        result = {
            'sample_id': file_name,
            'status': 'ok',
            'result_row': _with_qr_trace(result_row),
            'artifacts': artifacts,
            'preview_artifacts': preview_artifacts,
        }
        if object_rows is not None:
            result['object_rows'] = object_rows
        if calibration is not None:
            result['calibration'] = calibration
        combined_warnings = _combined_warnings(extra_warnings)
        if combined_warnings:
            result['warnings'] = combined_warnings
        return result

    def _measured(stage, segmented, scale_axes, scale_status, calibration_source="template"):
        """Measure each method's mask against the shared scale.

        One method returns its result directly; several return
        ``{'method_results': {method: result}}`` for the batch to split.
        """
        results = {}
        for method in methods:
            measurement_mask, error, method_warnings, found = segmented[method]
            if measurement_mask is None:
                results[method] = _fail(stage, error or "leaf not detected", method_warnings)
                continue
            if multi_objects:
                try:
                    measured = measure_objects(found, *(scale_axes or (None, None)))
                    summary_row, object_rows = seed_result_rows(
                        file_name, found, measured, scale_axes, calibration_source,
                        "ok" if scale_axes is not None else scale_status,
                    )
                except Exception as exc:
                    print(f"[leaf_morpho] ERROR '{input_image}' at {stage} ({method}): {exc}")
                    results[method] = _fail(stage, f"unexpected error: {exc}", method_warnings)
                    continue
                if scale_axes is None:
                    # The count stands; only physical sizes are missing.
                    method_warnings.append(scale_status)
                results[method] = _ok(summary_row, method_warnings, object_rows)
                continue
            try:
                if scale_axes is None:
                    row = measurement_na_row(file_name, scale_status)
                else:
                    row = measurement_row_from_mask(
                        file_name, measurement_mask, *scale_axes, measurement_source
                    )
            except Exception as exc:
                print(f"[leaf_morpho] ERROR '{input_image}' at {stage} ({method}): {exc}")
                results[method] = _fail(stage, f"unexpected error: {exc}", method_warnings)
                continue
            results[method] = _ok(row, method_warnings)
        if not multi:
            return results[methods[0]]
        return {
            'sample_id': file_name, 'artifacts': artifacts,
            'preview_artifacts': preview_artifacts, 'method_results': results,
        }

    stage = "START"
    scale_failure = None

    try:
        # Read image
        stage = "READ_IMAGE"
        image = cv2.imread(input_image, cv2.IMREAD_COLOR)
        if image is None:
            return _fail(stage, "failed to read image (unsupported/corrupt)")

        if acquisition == "scan":
            # A flatbed scan: the whole image is measured, scaled by its DPI.
            target_box = image
            stage = "LEAF_MASK"
            segmented = _segment_target(target_box)
            if scan_dpi is not None:
                dpi, dpi_source = (scan_dpi, scan_dpi), "override"
            else:
                dpi = read_image_dpi(input_image)
                dpi_source = "metadata" if dpi is not None else None
            calibration = {
                "source": "scan_dpi",
                "dpi": list(dpi) if dpi is not None else None,
                "dpi_source": dpi_source,
            }
            return _measured(
                stage,
                segmented,
                px_per_cm_from_dpi(*dpi) if dpi is not None else None,
                "SCALE: scan DPI unavailable; pass --scan-dpi",
                calibration_source=f"dpi-{dpi_source}" if dpi is not None else "none",
            )

        if is_target_box_input:
            target_box = image
            _save_preview("preview_target_box", target_box, "_preview_target_box.png")
            if output_mode == "target-boxes":
                return _ok(measurement_na_row(file_name, "OUTPUT_MODE: target-boxes only"))

            stage = "LEAF_MASK"
            segmented = _segment_target(target_box)

            if template_dimensions is None:
                scale_axes = None
                scale_status = (
                    "SCALE: target_box input requires --sheet-dimensions or legacy --template-dimensions"
                )
            else:
                width, height, unit = template_dimensions
                scale_axes = px_per_cm_axes(target_box.shape[:2], width, height, unit)
                scale_status = "SCALE: invalid calibration dimensions"

            return _measured(stage, segmented, scale_axes, scale_status)

        masked_img = image.copy()

        # Convert the image to grayscale (either masked or full)
        gray_img = cv2.cvtColor(masked_img, cv2.COLOR_BGR2GRAY)

        # Calibration: prefer a provided marker-centre area; otherwise read the QR.
        width = height = unit = None
        qr_points = None
        decoded_info = None

        if template_dimensions is not None:
            width, height, unit = template_dimensions
        else:
            # Find the QR code only when no manual calibration is supplied.
            stage = "QR_READ"
            retval, decoded_info, qr_points, _readby, qr_trace = _three_pronged_qr_with_trace(
                gray_img,
                qr_backend_fields,
            )

            # Extract QR elements
            if not retval:
                hint = ("supply the printed sheet size (CLI --sheet-dimensions, e.g. "
                        "--sheet-dimensions 12x12in, or in the GUI untick 'Variable "
                        "dimensions' and enter the finished sheet size) "
                        "to measure without a QR code")
                if not _enhanced_qr_available():
                    hint += ('; for tougher codes, install enhanced QR reading:  '
                             'pip install "mats-morpho[qr]"')
                print(f"[leaf_morpho] WARN '{input_image}': QR code not found/readable -- {hint}.")
                warnings.append(f"{stage}: QR not found/readable")
                scale_failure = f"{stage}: QR not found/readable"
                decoded_info = None
                qr_points = None
            elif isinstance(decoded_info, tuple):
                decoded_info = decoded_info[0] if decoded_info else None

            if decoded_info is not None:
                if not isinstance(decoded_info, str) or not decoded_info:
                    print(f"[leaf_morpho] WARN '{input_image}': QR decode empty/invalid; continuing without QR rotation")
                    scale_failure = "QR_READ: QR decode empty/invalid"
                    warnings.append(scale_failure)
                    qr_points = None
                else:
                    qr_parse_ok = True
                    # Use regex to extract all text before the first 'x'
                    match1 = re.match(r'^(\d+\.?\d*)(?=[a-zA-Z])', decoded_info)
                    if match1:
                        width = float(match1.group())
                    else:
                        scale_failure = "QR_PARSE: failed to parse width"
                        warnings.append(scale_failure)
                        qr_parse_ok = False

                    # run the following regex on decoded_info (?<=x)(\d+\.?\d*)(?=[a-zA-Z])
                    match2 = re.search(r'(?<=x)(\d+\.?\d*)(?=[a-zA-Z])', decoded_info)
                    if match2:
                        height = float(match2.group())
                    else:
                        scale_failure = "QR_PARSE: failed to parse height"
                        warnings.append(scale_failure)
                        qr_parse_ok = False

                    # Find units encoded in the QR payload (in or cm). This matters for px/cm scaling.
                    unit_m = re.search(r'(in|cm)', decoded_info)
                    unit = unit_m.group(1) if unit_m else None

                    if qr_parse_ok and unit is not None:
                        calibration = {
                            "source": "qr",
                            "dimensions": [width, height, unit],
                        }

                    if not qr_parse_ok:
                        qr_points = None
            else:
                qr_points = None
                if scale_failure is None:
                    scale_failure = "QR_READ: QR not found/readable"

        # Find four markers with local RF-DETR.
        stage = "MARKERS_PREDICT"
        coordinates_array, marker_boxes = detect_marker_geometry(
            masked_img,
            device_override=device_override,
        )

        # If markers are missing, skip (not a valid frame for measurements)
        if coordinates_array.size == 0 or len(coordinates_array) < 4:
            return _fail("MARKERS", "markers not detected (need 4)")

        whitefilled_img = white_out_marker_boxes(masked_img, marker_boxes)

        # Assign points
        center_x = int(np.mean(coordinates_array[:, 0]))
        center_y = int(np.mean(coordinates_array[:, 1]))
        centroid = (center_x, center_y)

        # Estimate rotation. If QR is unavailable (manual template size), skip rotation.
        qr_center = None
        if qr_points is not None:
            x1 = np.mean(qr_points[:, 0]).astype(np.int64)
            y1 = np.mean(qr_points[:, 1]).astype(np.int64)
            qr_center = (x1, y1)

        if qr_center is not None:
            delta_x = centroid[1] - qr_center[1]
            delta_y = qr_center[0] - centroid[0]
            angle_radians = np.arctan2(delta_y, delta_x)
            degrees = np.rad2deg(angle_radians)
        else:
            degrees = 0.0

        # Get rotation matrix
        mat = cv2.getRotationMatrix2D(centroid, degrees, scale=1)

        # Rotate the image
        rotated_img = cv2.warpAffine(whitefilled_img, mat, (whitefilled_img.shape[1], whitefilled_img.shape[0]))

        # Rotate the previously detected marker coordinates instead of rerunning inference
        rotated_coords = apply_affine_transform(coordinates_array, mat)
        if rotated_coords.size == 0:
            return _fail("MARKERS", "markers not detected post-rotation")
        coordinates_array = np.rint(rotated_coords).astype(np.int32)

        # Convert the image to RGB format
        cv2.cvtColor(rotated_img, cv2.COLOR_BGR2RGB)

        # Find best corner points from rotated image
        ordered_corner_points = find_best_corner_points(coordinates_array)

        stage = "TARGET_BOX"
        target_box = perspective_transform(rotated_img, ordered_corner_points)
        if target_box is None or target_box.size == 0:
            return _fail(stage, "failed to compute target box")

        if "threshold" in methods or not options.get("target_boxes", True):
            _save_preview("preview_target_box", target_box, "_preview_target_box.png")

        if options.get("target_boxes", True):
            _save("target_box", target_box, "_target_box.jpg")

        if output_mode == "target-boxes":
            return _ok(measurement_na_row(file_name, "OUTPUT_MODE: target-boxes only"), warnings)

        stage = "LEAF_MASK"
        segmented = _segment_target(target_box)

        scale_axes = px_per_cm_axes(target_box.shape[:2], width, height, unit)
        return _measured(
            stage,
            segmented,
            scale_axes,
            scale_failure or "SCALE: physical dimensions unavailable",
        )

    except Exception as e:
        print(f"[leaf_morpho] ERROR '{input_image}' at {stage}: {e}")
        return _fail(stage, f"unexpected error: {e}")


def _process_batch_image(
    input_image,
    output_dir,
    template_dimensions,
    output_mode,
    mask_method,
    threshold_value,
    save_measurement_axes,
    export_options,
    execution_device,
    qr_backend_fields,
):
    result = leaf_morpho(
        input_image,
        output_dir,
        template_dimensions,
        None,
        None,
        output_mode,
        mask_method,
        threshold_value,
        save_measurement_axes,
        execution_device,
        qr_backend_fields,
        export_options=export_options,
        measurement_source=export_options.get("measurement_source", "cleaned"),
        stray_gap=export_options.get("stray_gap", STRAY_GAP_DEFAULT),
        clean_margin=export_options.get("clean_margin", CLEAN_MARGIN_DEFAULT),
        clean_size=export_options.get("clean_size", CLEAN_SIZE_DEFAULT),
        object_mode=export_options.get("object_mode", OBJECT_MODE_DEFAULT),
        acquisition=export_options.get("acquisition", ACQUISITION_DEFAULT),
        split_touching=export_options.get("split_touching", SPLIT_DEFAULT),
        split_strength=export_options.get("split_strength", SPLIT_STRENGTH_DEFAULT),
        min_area_frac=export_options.get("min_area_frac", MIN_AREA_FRAC_DEFAULT),
        scan_dpi=export_options.get("scan_dpi"),
    )
    return input_image, result, None


def _checked_run_clean_size(clean_size, measurement_source):
    """Validate a run's clean size; above 0 it needs pre-cleanup measurements."""
    clean_size = checked_clean_size(clean_size)
    if clean_size and measurement_source != "pre-cleanup":
        raise ValueError("clean_size requires measurement_source='pre-cleanup'")
    return clean_size


def _checked_seed_settings(object_mode, acquisition, split_touching, min_area_frac, scan_dpi,
                           *, template_dimensions, output_mode, measurement_source):
    """Validate a run's seed-counting settings together; return them normalized."""
    object_mode = checked_object_mode(object_mode)
    acquisition = checked_acquisition(acquisition)
    split_touching = checked_split_method(split_touching)
    min_area_frac = checked_min_area_frac(min_area_frac)
    if scan_dpi is not None:
        scan_dpi = checked_scan_dpi(scan_dpi)
        if acquisition != "scan":
            raise ValueError("scan_dpi requires acquisition='scan'")
    if acquisition == "scan":
        if template_dimensions is not None:
            raise ValueError(
                "scan acquisition takes its scale from the scan's DPI; "
                "do not pass template dimensions"
            )
        if output_mode != "masks":
            raise ValueError("scan acquisition requires output_mode='masks'")
    if object_mode == "multi":
        if measurement_source != "cleaned":
            raise ValueError(
                "object_mode='multi' measures every object and cannot use "
                "measurement_source='pre-cleanup'"
            )
        if output_mode != "masks":
            raise ValueError("object_mode='multi' requires output_mode='masks'")
    return object_mode, acquisition, split_touching, min_area_frac, scan_dpi


def run_leaf_morpho_batch(
    input_images,
    output_dir,
    results_path,
    template_dimensions=None,
    output_mode="masks",
    mask_method="threshold",
    threshold_value=None,
    workers=None,
    progress_callback=None,
    write_failures=False,
    compact_csv=True,
    save_measurement_axes=False,
    csv_update_interval=50,
    serialize_model_inference=True,
    execution_device="auto",
    worker_safety_check=False,
    break_glass_acknowledged=False,
    birefnet_parallel_acknowledged=False,
    results_unit="cm",
    export_options=None,
    measurement_source="cleaned",
    stray_gap=STRAY_GAP_DEFAULT,
    clean_margin=CLEAN_MARGIN_DEFAULT,
    clean_size=CLEAN_SIZE_DEFAULT,
    printed_sheet_dimensions=None,
    object_mode=OBJECT_MODE_DEFAULT,
    acquisition=ACQUISITION_DEFAULT,
    split_touching=SPLIT_DEFAULT,
    min_area_frac=MIN_AREA_FRAC_DEFAULT,
    scan_dpi=None,
    split_strength=SPLIT_STRENGTH_DEFAULT,
):
    """Run the leaf morphometrics pipeline with per-image error isolation.

    ``execution_device='cpu'`` explicitly routes RF-DETR and BiRefNet to CPU.
    ``hybrid`` keeps RF-DETR on its automatic accelerator while allowing the
    CPU-only Otsu and measurement stages to fan out across workers. ``auto``
    preserves serial accelerator selection. When ``worker_safety_check`` is
    enabled, counts above 75% of the available CPU allocation require an
    explicit ``break_glass_acknowledged`` override. CPU-parallel BiRefNet
    additionally requires its own explicit acknowledgement.

    ``mask_method`` may name several methods (``"both"`` or a sequence). Each
    image is then marker-detected once and measured once per method, and each
    method gets its own results CSV and failure log, suffixed ``_{method}``
    (``results_threshold.csv``). ``by_method`` holds the per-method summary;
    top-level ``succeeded``/``failed`` count images, where an image succeeds
    only when every method measured it.

    ``measurement_source='pre-cleanup'`` measures each method's raw mask after
    clearing a ``clean_margin`` percent band along the target-box edge and
    dropping pieces that touch that band or lie more than ``stray_gap`` times the
    leaf's bounding-box diagonal from it (``mask_cleanup.clean_raw_mask``). A
    ``clean_size`` above 0 (pre-cleanup only) then removes white specks and fills
    enclosed holes whose inscribed radius is below that many pixels
    (``mask_cleanup.raw_measurement_mask``).

    ``object_mode='multi'`` counts and measures every object in each image -- seeds
    -- instead of one leaf (:mod:`mats.objects`). ``results_path`` then holds one
    summary row per image (``count`` and the means of whole objects), and a second
    CSV beside it, ``<name>_objects.csv``, holds one row per object.
    ``split_touching='watershed'`` splits touching objects; ``split_strength``
    selects standard, strong or aggressive splitting. ``min_area_frac`` sets
    the debris cutoff. ``acquisition='scan'`` measures a flatbed scan with no
    template: the whole image is segmented and scaled by ``scan_dpi`` or, failing
    that, the resolution recorded in each file. Without either, objects are still
    counted and measured in pixels, never in invented physical units.
    """
    input_images = list(input_images or [])
    if printed_sheet_dimensions is not None and template_dimensions is None:
        raise ValueError("printed_sheet_dimensions requires derived template_dimensions")
    if measurement_source not in ("cleaned", "pre-cleanup"):
        raise ValueError("measurement_source must be 'cleaned' or 'pre-cleanup'")
    stray_gap = checked_stray_gap(stray_gap)
    clean_margin = checked_clean_margin(clean_margin)
    clean_size = _checked_run_clean_size(clean_size, measurement_source)
    object_mode, acquisition, split_touching, min_area_frac, scan_dpi = _checked_seed_settings(
        object_mode, acquisition, split_touching, min_area_frac, scan_dpi,
        template_dimensions=template_dimensions, output_mode=output_mode,
        measurement_source=measurement_source,
    )
    split_strength = checked_split_strength(split_strength)
    multi_objects = object_mode == "multi"
    na_row = seed_summary_na_row if multi_objects else measurement_na_row
    methods = resolve_mask_methods(mask_method)
    if output_mode != "masks" and measurement_source == "pre-cleanup":
        raise ValueError("pre-cleanup measurements require output_mode='masks'")
    if output_mode != "masks":
        # Target-box runs never segment, so they keep a single, unsuffixed CSV.
        methods = methods[:1]
    multi = len(methods) > 1
    options = dict(export_options or {})
    options["measurement_source"] = measurement_source
    options["stray_gap"] = stray_gap
    options["clean_margin"] = clean_margin
    options["clean_size"] = clean_size
    options["object_mode"] = object_mode
    options["acquisition"] = acquisition
    options["split_touching"] = split_touching
    options["split_strength"] = split_strength
    options["min_area_frac"] = min_area_frac
    options["scan_dpi"] = scan_dpi
    if options.get("preview_dir"):
        os.makedirs(options["preview_dir"], exist_ok=True)
    pre_cleanup = tuple(dict.fromkeys(options.get("pre_cleanup_methods", ())))
    if any(method not in MASK_METHODS for method in pre_cleanup):
        raise ValueError("pre_cleanup_methods must contain only threshold or birefnet")
    options["pre_cleanup_methods"] = pre_cleanup if output_mode == "masks" else ()
    needs_birefnet = output_mode == "masks" and (
        "birefnet" in methods or "birefnet" in options["pre_cleanup_methods"]
    )
    sample_ids = [target_box_sample_id(p) if is_target_box_image(p)
                  else os.path.splitext(os.path.basename(p))[0] for p in input_images]
    sample_keys = [sample_id.casefold() for sample_id in sample_ids]
    if len(sample_keys) != len(set(sample_keys)):
        raise ValueError("Input images contain duplicate sample IDs; use unique basenames")
    if execution_device not in {"auto", "cpu", "hybrid"}:
        raise ValueError("execution_device must be 'auto', 'cpu', or 'hybrid'")
    validate_results_unit(results_unit)
    if execution_device == "hybrid" and needs_birefnet:
        raise ValueError("hybrid execution is currently supported for Otsu thresholding only")
    if output_dir is not False:
        os.makedirs(output_dir, exist_ok=True)

    # Full QR-mode output records only the backends installed for this run.
    # Compact CSVs deliberately remain compact, and manual calibration does not
    # invoke the QR reader at all.
    qr_backend_fields = (
        available_qr_backend_fields()
        if template_dimensions is None and not compact_csv and acquisition != "scan"
        else ()
    )

    if workers is None:
        workers, worker_reason = default_worker_count(
            input_images, output_mode, "birefnet" if needs_birefnet else methods[0],
            acquisition,
        )
    else:
        worker_reason = "user override"
    workers = max(1, int(workers))
    if worker_safety_check:
        worker_risk = worker_risk_report(workers, available_cpu_workers())
        if workers > worker_risk.available_workers:
            raise ValueError(
                f"Requested {workers} workers, but only {worker_risk.available_workers} are available."
            )
        if worker_risk.requires_break_glass and not break_glass_acknowledged:
            raise ValueError(
                f"{workers} workers uses {worker_risk.utilization:.0%} of the available CPU allocation. "
                "High-risk worker counts require break-glass acknowledgement."
            )
        if needs_birefnet and workers > 1 and execution_device == "cpu" and not birefnet_parallel_acknowledged:
            raise ValueError(
                "CPU-parallel BiRefNet requires a separate break-glass acknowledgement."
            )
    all_target_boxes = bool(input_images) and all(is_target_box_image(p) for p in input_images)
    needs_rfdetr = not all_target_boxes and acquisition != "scan"
    if (
        serialize_model_inference
        and execution_device == "auto"
        and workers > 1
        and (needs_birefnet or needs_rfdetr)
    ):
        workers = 1
        worker_reason = f"{worker_reason}; serialized for model-backed UI inference"

    succeeded = 0
    failed = 0
    processed = 0
    artifacts = []
    preview_artifacts = []
    # One tally per measurement method: its rows, failures, and output files.
    tallies = {
        method: {
            "succeeded": 0,
            "failed": 0,
            "failure_rows": [],
            "result_rows": [],
            "calibration_by_sample": {},
            "results_path": (
                method_suffixed_path(results_path, method)
                if multi and results_path else results_path
            ),
            "object_rows": [],
        }
        for method in methods
    }
    for tally in tallies.values():
        tally["objects_path"] = (
            objects_results_path(tally["results_path"])
            if multi_objects and tally["results_path"] else None
        )

    def _write_results(tally):
        if multi_objects:
            # Seed counting ignores the leaf CSV schemas: one summary row per
            # image, and one row per object in the CSV beside it.
            write_seed_summary_csv(
                tally["result_rows"], tally["results_path"], qr_backend_fields, results_unit
            )
            write_seed_objects_csv(tally["object_rows"], tally["objects_path"], results_unit)
        elif compact_csv:
            write_compact_results_csv(tally["result_rows"], tally["results_path"], results_unit)
        else:
            write_results_csv(
                tally["result_rows"],
                tally["results_path"],
                qr_backend_fields,
                results_unit,
            )

    def _record_method(tally, input_image, result, exception):
        """Record one method's outcome for an image; return whether it succeeded."""
        if exception is not None:
            tally["failed"] += 1
            tally["failure_rows"].append(failure_report_row(input_image, exception=exception))
            sample_id = os.path.splitext(os.path.basename(input_image))[0]
            row = na_row(sample_id, f"EXCEPTION: {exception}")
            row.update({field: "not_reached" for field in qr_backend_fields})
            tally["result_rows"].append(row)
            return False
        if result and result.get("result_row"):
            tally["result_rows"].append(result["result_row"])
            tally["object_rows"].extend(result.get("object_rows") or ())
            if result.get("calibration") is not None:
                tally["calibration_by_sample"][result["sample_id"]] = result["calibration"]
            if result.get("status") == "ok":
                tally["succeeded"] += 1
                tally["failure_rows"].extend(warning_report_rows(input_image, result))
                return True
            tally["failed"] += 1
            tally["failure_rows"].append(failure_report_row(input_image, result=result))
            tally["failure_rows"].extend(warning_report_rows(input_image, result))
            return False
        tally["failed"] += 1
        tally["failure_rows"].append(failure_report_row(
            input_image,
            result={"status": "UNKNOWN: no result returned"},
        ))
        sample_id = os.path.splitext(os.path.basename(input_image))[0]
        row = na_row(sample_id, "UNKNOWN: no result returned")
        row.update({field: "not_reached" for field in qr_backend_fields})
        tally["result_rows"].append(row)
        return False

    def _record_result(input_image, result, exception=None):
        nonlocal succeeded, failed, processed
        if exception is None and result:
            artifacts.extend(result.get("artifacts", ()))
            preview_artifacts.extend(result.get("preview_artifacts", ()))
        # A multi-method result carries one result per method; anything else
        # (a single method, or a failure before segmentation) applies to all.
        method_results = (result or {}).get("method_results") or {
            method: result for method in methods
        }
        outcomes = [
            _record_method(tallies[method], input_image, method_results.get(method), exception)
            for method in methods
        ]
        if all(outcomes):
            succeeded += 1
        else:
            failed += 1

        processed += 1
        if results_path and processed % csv_update_interval == 0:
            for tally in tallies.values():
                _write_results(tally)
        if progress_callback is not None:
            progress_callback({
                "processed": processed,
                "total": len(input_images),
                "succeeded": succeeded,
                "failed": failed,
                "current_image": input_image,
            })

    if workers == 1:
        for input_image in input_images:
            try:
                _, result, _ = _process_batch_image(
                    input_image,
                    output_dir,
                    template_dimensions,
                    output_mode,
                    methods,
                    threshold_value,
                    save_measurement_axes,
                    options,
                    execution_device,
                    qr_backend_fields,
                )
                _record_result(input_image, result)
            except Exception as exc:
                _record_result(input_image, None, exc)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _process_batch_image,
                    input_image,
                    output_dir,
                    template_dimensions,
                    output_mode,
                    methods,
                    threshold_value,
                    save_measurement_axes,
                    options,
                    execution_device,
                    qr_backend_fields,
                ): input_image
                for input_image in input_images
            }

            for future in concurrent.futures.as_completed(futures):
                input_image = futures[future]
                try:
                    _, result, _ = future.result()
                    _record_result(input_image, result)
                except Exception as exc:
                    _record_result(input_image, None, exc)

    if results_path:
        for method, tally in tallies.items():
            _write_results(tally)
            artifacts.append({"path": tally["results_path"], "sample_id": None,
                              "kind": "results_csv", "method": method})
            if tally["objects_path"]:
                artifacts.append({"path": tally["objects_path"], "sample_id": None,
                                  "kind": "objects_csv", "method": method})
            metadata_path = f"{tally['results_path']}.meta.json"
            metadata = {
                "mats_version": __version__,
                "measurement_source": measurement_source,
                "mask_method": method,
                "results_unit": results_unit,
                "csv_schema": "compact" if compact_csv else "full",
                "source_images": {
                    sample_id: os.path.basename(path)
                    for sample_id, path in zip(sample_ids, input_images)
                },
                "calibration_input": (
                    {"source": "printed_sheet", "dimensions": list(printed_sheet_dimensions)}
                    if printed_sheet_dimensions is not None else
                    {"source": "provided_calibration_area", "dimensions": list(template_dimensions)}
                    if template_dimensions is not None else {"source": "qr"}
                ),
                "calibration_by_sample": tally["calibration_by_sample"],
            }
            if output_mode == "masks" and (
                method == "threshold" or "threshold" in options["pre_cleanup_methods"]
            ):
                metadata["threshold_value"] = threshold_value
                metadata["threshold_mode"] = "otsu" if threshold_value is None else "fixed"
            if measurement_source == "pre-cleanup":
                metadata["clean_margin"] = clean_margin
                metadata["stray_gap"] = stray_gap
                metadata["clean_size"] = clean_size
            # Seed-counting settings are recorded only when used, so a leaf run's
            # sidecar is unchanged.
            if acquisition == "scan":
                metadata["acquisition"] = acquisition
                metadata["scan_dpi"] = scan_dpi
                metadata["calibration_input"] = {
                    "source": "scan_dpi_override" if scan_dpi is not None else "scan_dpi_metadata",
                    "dpi": scan_dpi,
                }
            if multi_objects:
                metadata["object_mode"] = object_mode
                metadata["split_touching"] = split_touching
                metadata["split_strength"] = split_strength
                metadata["min_area_frac"] = min_area_frac
                metadata["objects_csv"] = os.path.basename(tally["objects_path"])
            with open(metadata_path, "w", encoding="utf-8") as metadata_file:
                json.dump(metadata, metadata_file, indent=2)
                metadata_file.write("\n")
            artifacts.append({"path": metadata_path, "sample_id": None,
                              "kind": "results_metadata", "method": method})

    for method, tally in tallies.items():
        tally["failure_report_path"] = None
        if write_failures:
            tally["failure_report_path"] = write_failure_report(
                tally["failure_rows"],
                output_dir,
                (method_suffixed_path("leaf_morpho_failures.csv", method)
                 if multi else "leaf_morpho_failures.csv"),
            )
            if tally["failure_report_path"]:
                artifacts.append({"path": tally["failure_report_path"], "sample_id": None,
                                  "kind": "failure_log", "method": method if multi else None})

    by_method = {
        method: {
            "succeeded": tally["succeeded"],
            "failed": tally["failed"],
            "results_path": tally["results_path"],
            "failure_report_path": tally["failure_report_path"],
            "failure_rows": tally["failure_rows"],
            "result_rows": tally["result_rows"],
            "compact_rows": [
                converted_seed_summary_row(row, results_unit) if multi_objects
                else compact_measurement_row(row, results_unit)
                for row in tally["result_rows"]
            ],
            "objects_path": tally["objects_path"],
            "object_rows": tally["object_rows"],
        }
        for method, tally in tallies.items()
    }
    summary = {
        "succeeded": succeeded,
        "failed": failed,
        "processed": processed,
        "total": len(input_images),
        "methods": methods,
        "by_method": by_method,
        "artifacts": artifacts,
        "preview_artifacts": preview_artifacts,
        "results_unit": results_unit,
        "measurement_source": measurement_source,
        "clean_margin": clean_margin,
        "stray_gap": stray_gap,
        "clean_size": clean_size,
        "object_mode": object_mode,
        "acquisition": acquisition,
        "split_touching": split_touching,
        "split_strength": split_strength,
        "scan_dpi": scan_dpi,
        "qr_backend_fields": qr_backend_fields,
        "workers": workers,
        "worker_reason": worker_reason,
        "execution_device": execution_device,
    }
    if not multi:
        # Single-method callers read these top-level keys. They are left out of
        # a multi-method summary so that reading one fails loudly.
        summary.update(
            (key, by_method[methods[0]][key])
            for key in ("results_path", "failure_report_path", "failure_rows",
                        "result_rows", "compact_rows", "objects_path", "object_rows")
        )
    return summary
