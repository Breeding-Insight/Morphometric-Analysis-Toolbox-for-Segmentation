"""Settings for masks that are never flash-filled.

The clean margin clears a band along the target-box edge, where the template's
printed box outline lands after perspective correction. The stray gap sets how
far a mask piece may sit from the leaf before it counts as stray. The clean size
is the radius, in pixels, below which white specks are removed and enclosed black
holes are filled (Clean image); 0 turns that off. The seed-counting settings
(object mode, acquisition, split method, scan DPI) are validated here too.

Deliberately dependency-light: this module imports only the standard library so
that the CLI parser and the Streamlit app can validate the settings without
importing :mod:`mats.mask_cleanup` (numpy, OpenCV) or :mod:`mats.core`. Keep it
that way -- do not add heavy imports here.
"""

import math
import numbers

# Percent of the target box's shorter side, cleared along every edge.
CLEAN_MARGIN_DEFAULT = 1.0
CLEAN_MARGIN_MAX = 10.0

# A fraction of the leaf's bounding-box diagonal.
STRAY_GAP_DEFAULT = 0.25
STRAY_GAP_MAX = 10.0

# Inscribed radius in pixels; 0 means Clean image is off.
CLEAN_SIZE_DEFAULT = 0
CLEAN_SIZE_MAX = 50


def _checked_number(value, name, maximum):
    message = f"{name} must be a number 0-{maximum:g} (got {value!r})"
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not (math.isfinite(number) and 0 <= number <= maximum):
        raise ValueError(message)
    return number


def checked_clean_margin(value):
    """Return ``value`` as a float from 0 to ``CLEAN_MARGIN_MAX``, else raise ``ValueError``."""
    return _checked_number(value, "clean margin", CLEAN_MARGIN_MAX)


def checked_stray_gap(value):
    """Return ``value`` as a float from 0 to ``STRAY_GAP_MAX``, else raise ``ValueError``."""
    return _checked_number(value, "stray gap", STRAY_GAP_MAX)


def checked_clean_size(value):
    """Return ``value`` as an int from 0 to ``CLEAN_SIZE_MAX`` px, else raise ``ValueError``.

    Accepts an integer or its decimal text (as the CLI passes it); a fractional
    radius is rejected rather than rounded.
    """
    message = f"clean size must be a whole number of pixels 0-{CLEAN_SIZE_MAX} (got {value!r})"
    if isinstance(value, bool):
        raise ValueError(message)
    if isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            raise ValueError(message) from None
    if not isinstance(value, numbers.Integral) or not 0 <= value <= CLEAN_SIZE_MAX:
        raise ValueError(message)
    return int(value)


# Seed counting. The object mode sets how many objects one image holds: one
# specimen (the leaf path) or many separate objects, each counted and measured.
# The acquisition sets where the scale comes from: the printed template's
# markers, or a flatbed scan's resolution (DPI). Touching objects are split by
# watershed unless told not to.
OBJECT_MODES = ("single", "multi")
OBJECT_MODE_DEFAULT = "single"
ACQUISITIONS = ("template", "scan")
ACQUISITION_DEFAULT = "template"
SPLIT_METHODS = ("watershed", "none")
SPLIT_DEFAULT = "watershed"
SPLIT_STRENGTHS = ("standard", "strong", "aggressive")
SPLIT_STRENGTH_DEFAULT = "standard"

# A candidate object smaller than this fraction of the typical object's area is
# debris: counted as rejected, never as an object.
MIN_AREA_FRAC_DEFAULT = 0.25
MIN_AREA_FRAC_MAX = 1.0

# Upper bound on a scan resolution, in dots per inch.
SCAN_DPI_MAX = 20000


def _checked_choice(value, name, choices):
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)} (got {value!r})")
    return value


def checked_object_mode(value):
    """Return ``value`` if it is one of ``OBJECT_MODES``, else raise ``ValueError``."""
    return _checked_choice(value, "object mode", OBJECT_MODES)


def checked_acquisition(value):
    """Return ``value`` if it is one of ``ACQUISITIONS``, else raise ``ValueError``."""
    return _checked_choice(value, "acquisition", ACQUISITIONS)


def checked_split_method(value):
    """Return ``value`` if it is one of ``SPLIT_METHODS``, else raise ``ValueError``."""
    return _checked_choice(value, "split method", SPLIT_METHODS)


def checked_split_strength(value):
    """Validate the watershed sensitivity preset without importing image libraries."""
    return _checked_choice(value, "split strength", SPLIT_STRENGTHS)


def checked_min_area_frac(value):
    """Return ``value`` as a float from 0 to ``MIN_AREA_FRAC_MAX``, else raise ``ValueError``."""
    return _checked_number(value, "minimum area fraction", MIN_AREA_FRAC_MAX)


def checked_scan_dpi(value):
    """Return ``value`` as a float above 0 and up to ``SCAN_DPI_MAX``, else raise ``ValueError``."""
    number = _checked_number(value, "scan DPI", SCAN_DPI_MAX)
    if number <= 0:
        raise ValueError(f"scan DPI must be above 0 (got {value!r})")
    return number
