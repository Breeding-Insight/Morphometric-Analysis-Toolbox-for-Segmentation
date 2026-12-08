"""Seed-counting settings and CSV schema -- standard library only, no numpy."""

import pytest

from mats.mask_settings import (
    MIN_AREA_FRAC_MAX,
    SCAN_DPI_MAX,
    checked_acquisition,
    checked_min_area_frac,
    checked_object_mode,
    checked_scan_dpi,
    checked_split_method,
    checked_split_strength,
)
from mats.scaling import (
    NA_VALUE,
    converted_seed_object_row,
    converted_seed_summary_row,
    px_per_cm_from_dpi,
    seed_object_fieldnames,
    seed_summary_fieldnames,
    seed_summary_na_row,
)


@pytest.mark.parametrize("check, good, bad", [
    (checked_object_mode, ("single", "multi"), ("seeds", "", None)),
    (checked_acquisition, ("template", "scan"), ("flatbed", None)),
    (checked_split_method, ("watershed", "none"), ("distance", None)),
    (checked_split_strength, ("standard", "strong", "aggressive"), ("maximum", None)),
])
def test_choice_settings(check, good, bad):
    for value in good:
        assert check(value) == value
    for value in bad:
        with pytest.raises(ValueError):
            check(value)


def test_scan_dpi_must_be_positive_and_bounded():
    assert checked_scan_dpi("600") == 600.0
    assert checked_scan_dpi(1200) == 1200.0
    for value in (0, -300, SCAN_DPI_MAX + 1, "nan", "inf", True, "abc"):
        with pytest.raises(ValueError):
            checked_scan_dpi(value)


def test_min_area_fraction_range():
    assert checked_min_area_frac("0") == 0.0
    assert checked_min_area_frac(MIN_AREA_FRAC_MAX) == MIN_AREA_FRAC_MAX
    with pytest.raises(ValueError):
        checked_min_area_frac(MIN_AREA_FRAC_MAX + 0.1)


def test_dpi_scale_is_per_axis():
    assert px_per_cm_from_dpi(254, 508) == pytest.approx((100.0, 200.0))
    assert px_per_cm_from_dpi(None, 600) is None
    assert px_per_cm_from_dpi(600, 0) is None


def test_seed_fieldnames_carry_the_unit():
    summary = seed_summary_fieldnames("mm")
    assert summary[:2] == ["sample_id", "count"]
    assert {"mean_area_mm2", "mean_length_mm", "px_per_mm_width", "status"} <= set(summary)
    objects = seed_object_fieldnames("mm")
    assert {"area_mm2", "length_mm", "width_mm", "perimeter_mm", "roundness",
            "circularity", "aspect_ratio", "area_px"} <= set(objects)
    with pytest.raises(ValueError):
        seed_summary_fieldnames("px")


def test_failed_image_has_no_count_never_zero():
    row = converted_seed_summary_row(seed_summary_na_row("s1", "MARKERS: none"), "cm")
    assert row["count"] == NA_VALUE
    assert row["status"] == "MARKERS: none"
    assert list(row) == seed_summary_fieldnames("cm")


def test_seed_rows_convert_lengths_and_areas():
    summary = converted_seed_summary_row({
        "sample_id": "s1", "count": 3, "mean_area_cm2": 0.2, "mean_length_cm": 0.5,
        "mean_width_cm": 0.3, "px_per_cm_width": 236.0, "px_per_cm_height": 236.0,
        "calibration_source": "dpi-override", "status": "ok",
    }, "mm")
    assert summary["count"] == 3
    assert summary["mean_area_mm2"] == pytest.approx(20.0)
    assert summary["mean_length_mm"] == pytest.approx(5.0)
    assert summary["px_per_mm_width"] == pytest.approx(23.6)
    obj = converted_seed_object_row({
        "sample_id": "s1", "object_id": 1, "area_cm2": 0.2, "length_cm": 0.5,
        "width_cm": NA_VALUE, "perimeter_cm": 1.6, "roundness": 0.7, "area_px": 900,
    }, "mm")
    assert obj["area_mm2"] == pytest.approx(20.0)
    assert obj["width_mm"] == NA_VALUE
    assert obj["perimeter_mm"] == pytest.approx(16.0)
    assert obj["roundness"] == 0.7
    assert list(obj) == seed_object_fieldnames("mm")
