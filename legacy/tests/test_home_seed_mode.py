"""Seed counting in the Streamlit workbench: the two toggles and the results view."""

from pathlib import Path

import pytest

# CI installs with `--no-deps`; gate every heavy import so these skip there.
np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("streamlit")
cv2 = pytest.importorskip("cv2")
from streamlit.testing.v1 import AppTest
from mats.app.Home import EXPORT_FILE_TYPES, WORKSPACE_TAB_KEY


HOME_PAGE = Path(__file__).resolve().parents[1] / "src" / "mats" / "app" / "Home.py"


def _context(app):
    return app.session_state["diagnostics_context"]


def test_defaults_keep_the_leaf_workflow():
    app = AppTest.from_file(str(HOME_PAGE)).run(timeout=30)
    assert not app.exception
    context = _context(app)
    assert context["acquisition"] == "template" and context["object_mode"] == "single"
    assert context["scan_dpi"] is None
    assert app.text_input(key="measure_dimensions_text").value == "12x12in"


def test_flatbed_scan_replaces_the_template_scale():
    app = AppTest.from_file(str(HOME_PAGE)).run(timeout=30)
    app.segmented_control(key="acquisition").set_value("scan").run(timeout=30)
    assert not app.exception
    assert not any(box.key == "measure_dimensions_text" for box in app.text_input)
    assert app.checkbox(key="scan_dpi_from_file").value
    assert app.number_input(key="scan_dpi").disabled
    context = _context(app)
    assert context["template_dimensions"] is None and context["scan_dpi"] is None
    assert not context["use_qr"] and context["template_error"] is None
    assert not context["export_options"]["target_boxes"]
    assert app.checkbox(key="export_target_boxes").disabled

    app.checkbox(key="scan_dpi_from_file").set_value(False).run(timeout=30)
    app.number_input(key="scan_dpi").set_value(600.0).run(timeout=30)
    assert not app.exception
    assert _context(app)["scan_dpi"] == 600.0

    # The printed sheet size survives a round trip through the scan controls.
    app.segmented_control(key="acquisition").set_value("template").run(timeout=30)
    assert not app.exception
    assert app.text_input(key="measure_dimensions_text").value == "12x12in"
    assert _context(app)["template_dimensions"] is not None


def test_seed_counting_locks_out_single_specimen_options():
    app = AppTest.from_file(str(HOME_PAGE)).run(timeout=30)
    app.checkbox(key="measure_pre_cleanup").set_value(True).run(timeout=30)
    app.checkbox(key="export_axes").set_value(True).run(timeout=30)
    app.segmented_control(key="object_mode").set_value("multi").run(timeout=30)
    assert not app.exception
    assert app.checkbox(key="measure_pre_cleanup").disabled
    assert app.number_input(key="clean_size").disabled
    assert app.checkbox(key="export_axes").disabled
    assert app.checkbox(key="split_touching").value
    context = _context(app)
    assert context["object_mode"] == "multi"
    assert context["measurement_source"] == "cleaned"
    assert context["split_touching"] == "watershed"
    assert context["split_strength"] == "standard"
    assert not context["export_options"]["axes"]

    app.segmented_control(key="split_strength").set_value("aggressive").run(timeout=30)
    assert not app.exception
    assert _context(app)["split_strength"] == "aggressive"
    app.checkbox(key="split_touching").set_value(False).run(timeout=30)
    assert _context(app)["split_touching"] == "none"
    assert app.segmented_control(key="split_strength").disabled
    app.segmented_control(key="object_mode").set_value("single").run(timeout=30)
    app.segmented_control(key="object_mode").set_value("multi").run(timeout=30)
    app.checkbox(key="split_touching").set_value(True).run(timeout=30)
    assert app.segmented_control(key="split_strength").value == "aggressive"
    assert not app.segmented_control(key="split_strength").disabled


def test_launch_button_names_seed_counting():
    app = AppTest.from_file(str(HOME_PAGE))
    app.session_state[WORKSPACE_TAB_KEY] = "Analyze"
    app.session_state["object_mode"] = "multi"
    app.run(timeout=30)
    assert not app.exception
    assert app.button(key="run_leaf_morphometrics").label == "Run seed counting"


def test_scan_preflight_needs_no_markers_or_sheet_size():
    app = AppTest.from_file(str(HOME_PAGE)).run(timeout=30)
    app.segmented_control(key="acquisition").set_value("scan").run(timeout=30)
    app.segmented_control(key="object_mode").set_value("multi").run(timeout=30)
    assert not app.exception
    assert not any("Printed sheet size" in item.value for item in app.error)


def _seed_run(tmp_path):
    summary = tmp_path / "seed_results.csv"
    summary.write_text(
        "sample_id,count,count_measured,count_blobs,count_split_objects,"
        "count_possible_clusters,count_area_estimate,count_rejected,count_edge_clipped,"
        "mean_area_mm2,mean_length_mm,mean_width_mm,px_per_mm_width,px_per_mm_height,"
        "calibration_source,status\n"
        "plate1,297,177,226,119,1,305,6,0,9.79,4.81,2.93,11.81,11.81,dpi-metadata,ok\n"
        "plate2,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,READ_IMAGE: failed\n"
    )
    objects = tmp_path / "seed_results_objects.csv"
    objects.write_text("sample_id,object_id\nplate1,1\n")
    overlay = tmp_path / "plate1_objects_overlay.jpg"
    assert cv2.imwrite(str(overlay), np.full((20, 20, 3), 255, np.uint8))
    return {
        "succeeded": 1, "failed": 1, "total": 2, "workers": 1, "worker_reason": "test",
        "execution_device": "cpu", "output_path": str(tmp_path),
        "mask_methods": ("threshold",), "object_mode": "multi", "acquisition": "scan",
        "results_unit": "mm",
        "by_method": {"threshold": {
            "succeeded": 1, "failed": 1, "results_path": str(summary),
            "objects_path": str(objects),
            "failure_rows": [{"sample_id": "plate2", "status": "READ_IMAGE: failed"}],
            "failure_overflow": 0,
        }},
        "artifacts": [
            {"path": str(summary), "sample_id": None, "kind": "results_csv",
             "method": "threshold"},
            {"path": str(objects), "sample_id": None, "kind": "objects_csv",
             "method": "threshold"},
            {"path": str(overlay), "sample_id": "plate1", "kind": "objects_overlay",
             "method": "threshold"},
        ],
    }


def test_seed_results_show_counts_downloads_and_overlays(tmp_path):
    app = AppTest.from_file(str(HOME_PAGE))
    app.session_state[WORKSPACE_TAB_KEY] = "Analyze"
    app.session_state["last_run"] = _seed_run(tmp_path)
    app.run(timeout=30)
    assert not app.exception
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["Objects counted"] == "297"
    assert metrics["Images counted"] == "1"
    assert metrics["Possible unsplit clumps"] == "1"
    assert "Median leaf area" not in metrics
    labels = [button.label for button in app.download_button]
    assert labels == ["Download seed_results.csv", "Download seed_results_objects.csv"]
    assert app.selectbox(key="seed_overlay_sample_threshold").value == "plate1"


def test_adjust_explains_it_does_not_apply_to_seed_runs(tmp_path):
    app = AppTest.from_file(str(HOME_PAGE))
    app.session_state[WORKSPACE_TAB_KEY] = "Adjust"
    app.session_state["last_run"] = _seed_run(tmp_path)
    app.run(timeout=30)
    assert not app.exception
    assert any("not available for seed counting" in item.value for item in app.info)


def test_seed_outputs_are_exportable():
    kinds = {kind for kind, _ in EXPORT_FILE_TYPES}
    assert {"objects_csv", "objects_overlay"} <= kinds
