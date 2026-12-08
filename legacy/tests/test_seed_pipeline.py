"""Seed counting through the real pipeline: flatbed scans and target boxes, no models."""

import csv
import json

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
from mats import core


def _seeds_image():
    """Three separate dark seeds, a touching pair, and a speck of dust on white."""
    image = np.full((300, 400, 3), 255, dtype=np.uint8)
    for centre in ((60, 60), (200, 220), (330, 60)):
        cv2.circle(image, centre, 20, (40, 40, 40), -1)
    cv2.circle(image, (150, 100), 20, (40, 40, 40), -1)
    cv2.circle(image, (182, 100), 20, (40, 40, 40), -1)
    image[260:266, 40:46] = 0
    return image


def _write_scan(path, dpi=None):
    Image = pytest.importorskip("PIL.Image")
    rgb = _seeds_image()[..., ::-1]
    kwargs = {"dpi": dpi} if dpi else {}
    Image.fromarray(rgb).save(path, **kwargs)
    return path


def _rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _scan_run(tmp_path, images, **kwargs):
    output = tmp_path / "out"
    return core.run_leaf_morpho_batch(
        [str(p) for p in images], str(output), str(output / "seeds.csv"),
        acquisition="scan", object_mode="multi", workers=1, compact_csv=False,
        write_failures=True, **kwargs,
    ), output


def test_scan_counts_seeds_and_writes_both_csvs(tmp_path):
    scan = _write_scan(tmp_path / "plate1.png", dpi=(254, 254))
    run, output = _scan_run(tmp_path, [scan], results_unit="mm")
    summary = _rows(output / "seeds.csv")
    objects = _rows(output / "seeds_objects.csv")
    assert len(summary) == 1
    row = summary[0]
    assert row["sample_id"] == "plate1" and row["status"] == "ok"
    assert row["count"] == "5" and row["count_split_objects"] == "2"
    assert row["count_blobs"] == "4" and row["count_rejected"] == "1"
    assert row["count_measured"] == "3" and row["count_area_estimate"] == "5"
    assert row["calibration_source"] == "dpi-metadata"
    # 254 dpi is 10 px/mm; a radius-20 disk is about 4.1 mm across.
    assert float(row["px_per_mm_width"]) == pytest.approx(10.0, rel=1e-3)
    assert float(row["mean_length_mm"]) == pytest.approx(4.1, abs=0.1)
    # count always equals the number of object rows for that image.
    assert len(objects) == int(row["count"])
    assert [r["object_id"] for r in objects] == ["1", "2", "3", "4", "5"]
    assert sum(r["split"] == "True" for r in objects) == 2
    assert {"area_mm2", "roundness", "circularity", "aspect_ratio"} <= set(objects[0])
    kinds = {item["kind"] for item in run["artifacts"]}
    assert {"results_csv", "objects_csv", "results_metadata", "objects_overlay", "mask"} <= kinds
    assert (output / "plate1_objects_overlay.jpg").is_file()
    assert run["objects_path"] == str(output / "seeds_objects.csv")
    assert len(run["object_rows"]) == 5


def test_scan_dpi_override_wins_and_is_recorded(tmp_path):
    scan = _write_scan(tmp_path / "plate1.png", dpi=(254, 254))
    _, output = _scan_run(tmp_path, [scan], scan_dpi=508)
    row = _rows(output / "seeds.csv")[0]
    assert row["calibration_source"] == "dpi-override"
    assert float(row["px_per_cm_width"]) == pytest.approx(200.0)
    metadata = json.loads((output / "seeds.csv.meta.json").read_text())
    assert metadata["acquisition"] == "scan" and metadata["scan_dpi"] == 508
    assert metadata["object_mode"] == "multi" and metadata["split_touching"] == "watershed"
    assert metadata["objects_csv"] == "seeds_objects.csv"
    assert metadata["calibration_by_sample"]["plate1"] == {
        "source": "scan_dpi", "dpi": [508, 508], "dpi_source": "override",
    }


@pytest.mark.parametrize("dpi", [None, (72, 72)])
def test_scan_without_a_trustworthy_dpi_still_counts_but_invents_no_units(tmp_path, dpi):
    scan = _write_scan(tmp_path / "plate1.png", dpi=dpi)
    run, output = _scan_run(tmp_path, [scan])
    row = _rows(output / "seeds.csv")[0]
    assert row["count"] == "5"
    assert row["mean_area_cm2"] == "NA" and row["px_per_cm_width"] == "NA"
    assert row["calibration_source"] == "none"
    assert row["status"].startswith("SCALE: scan DPI unavailable")
    objects = _rows(output / "seeds_objects.csv")
    assert all(r["area_cm2"] == "NA" and r["area_px"] != "NA" for r in objects)
    failures = _rows(output / "leaf_morpho_failures.csv")
    assert failures[0]["stage"] == "SCALE"
    assert run["succeeded"] == 1


def test_unreadable_image_has_no_count_and_is_logged(tmp_path):
    good = _write_scan(tmp_path / "good.png", dpi=(254, 254))
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    run, output = _scan_run(tmp_path, [good, bad])
    rows = {r["sample_id"]: r for r in _rows(output / "seeds.csv")}
    assert rows["good"]["count"] == "5"
    assert rows["bad"]["count"] == "NA" and rows["bad"]["status"].startswith("READ_IMAGE")
    assert {r["sample_id"] for r in _rows(output / "seeds_objects.csv")} == {"good"}
    assert run["failed"] == 1


def test_blank_mask_counts_zero_not_failure(tmp_path, monkeypatch):
    scan = _write_scan(tmp_path / "empty.png", dpi=(254, 254))
    monkeypatch.setattr(core, "threshold_mask",
                        lambda image, value: np.zeros(image.shape[:2], np.uint8))
    run, output = _scan_run(tmp_path, [scan])
    row = _rows(output / "seeds.csv")[0]
    assert row["count"] == "0" and row["status"] == "ok"
    assert _rows(output / "seeds_objects.csv") == []
    assert run["succeeded"] == 1


def test_split_none_counts_blobs(tmp_path):
    scan = _write_scan(tmp_path / "plate1.png", dpi=(254, 254))
    _, output = _scan_run(tmp_path, [scan], split_touching="none")
    row = _rows(output / "seeds.csv")[0]
    assert row["count"] == "4" and row["count_split_objects"] == "0"


@pytest.mark.parametrize("strength, expected", [("standard", 1), ("strong", 1), ("aggressive", 3)])
def test_split_strength_reaches_workers_and_metadata(tmp_path, strength, expected):
    image = np.full((160, 220, 3), 255, np.uint8)
    for x in (70, 86, 102):
        cv2.circle(image, (x, 70), 25, (40, 40, 40), -1)
    scan = tmp_path / "dense.png"
    assert cv2.imwrite(str(scan), image)
    run, output = _scan_run(tmp_path, [scan], split_strength=strength, scan_dpi=300)
    assert run["succeeded"] == 1
    row = _rows(output / "seeds.csv")[0]
    assert int(row["count"]) == expected
    assert len(_rows(output / "seeds_objects.csv")) == expected
    assert run["split_strength"] == strength
    metadata = json.loads((output / "seeds.csv.meta.json").read_text())
    assert metadata["split_strength"] == strength


def test_target_box_template_route_counts_inside_the_cleared_margin(tmp_path):
    image = _seeds_image()
    image[:3, :] = 0                       # the printed box outline at the edge
    path = tmp_path / "plate_target_box.png"
    assert cv2.imwrite(str(path), image)
    output = tmp_path / "out"
    core.run_leaf_morpho_batch(
        [str(path)], str(output), str(output / "seeds.csv"),
        template_dimensions=(40, 30, "cm"), object_mode="multi", workers=1,
        compact_csv=False,
    )
    row = _rows(output / "seeds.csv")[0]
    assert row["count"] == "5" and row["calibration_source"] == "template"
    assert float(row["px_per_cm_width"]) == pytest.approx(10.0)


def test_both_methods_write_suffixed_object_csvs(tmp_path, monkeypatch):
    scan = _write_scan(tmp_path / "plate1.png", dpi=(254, 254))
    monkeypatch.setattr(core, "predict_birefnet_mask",
                        lambda image, device_override=None: core.threshold_mask(image, None))
    run, output = _scan_run(tmp_path, [scan], mask_method="both")
    for method in ("threshold", "birefnet"):
        assert _rows(output / f"seeds_{method}.csv")[0]["count"] == "5"
        assert len(_rows(output / f"seeds_{method}_objects.csv")) == 5
        assert run["by_method"][method]["objects_path"].endswith(f"seeds_{method}_objects.csv")
    assert (output / "plate1_objects_overlay_threshold.jpg").is_file()


def test_scan_runs_never_need_marker_detection(tmp_path, monkeypatch):
    scan = _write_scan(tmp_path / "plate1.png", dpi=(254, 254))

    def no_markers(*args, **kwargs):
        raise AssertionError("scan acquisition must not run RF-DETR")

    monkeypatch.setattr(core, "detect_marker_geometry", no_markers)
    workers, reason = core.default_worker_count([str(scan)], "masks", "threshold", "scan")
    assert reason == "thresholding scans on CPU"
    run, output = _scan_run(tmp_path, [scan])
    assert run["succeeded"] == 1


@pytest.mark.parametrize("kwargs, message", [
    ({"object_mode": "multi", "measurement_source": "pre-cleanup"}, "pre-cleanup"),
    ({"object_mode": "multi", "output_mode": "target-boxes"}, "output_mode"),
    ({"acquisition": "scan", "template_dimensions": (10, 10, "cm")}, "template dimensions"),
    ({"scan_dpi": 600}, "scan_dpi requires"),
    ({"object_mode": "seeds"}, "object mode"),
])
def test_contradictory_seed_settings_are_rejected(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        core.run_leaf_morpho_batch([], str(tmp_path), str(tmp_path / "r.csv"), **kwargs)


def test_read_image_dpi_ignores_placeholders(tmp_path):
    assert core.read_image_dpi(str(_write_scan(tmp_path / "a.png", dpi=(600, 600)))) == (
        pytest.approx(600, abs=0.01), pytest.approx(600, abs=0.01))
    assert core.read_image_dpi(str(_write_scan(tmp_path / "b.jpg", dpi=(300, 300)))) == (300, 300)
    assert core.read_image_dpi(str(_write_scan(tmp_path / "c.jpg", dpi=(72, 72)))) is None
    assert core.read_image_dpi(str(_write_scan(tmp_path / "d.png"))) is None
    assert core.read_image_dpi(str(tmp_path / "missing.png")) is None


def test_default_leaf_runs_write_no_seed_outputs(tmp_path):
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    image[20:80, 20:80] = 0
    path = tmp_path / "leaf_target_box.png"
    assert cv2.imwrite(str(path), image)
    run = core.run_leaf_morpho_batch(
        [str(path)], str(tmp_path / "out"), str(tmp_path / "out" / "results.csv"),
        template_dimensions=(10, 10, "cm"), workers=1, compact_csv=False,
    )
    assert run["objects_path"] is None and run["object_rows"] == []
    assert not (tmp_path / "out" / "results_objects.csv").exists()
    metadata = json.loads((tmp_path / "out" / "results.csv.meta.json").read_text())
    assert "object_mode" not in metadata and "acquisition" not in metadata
