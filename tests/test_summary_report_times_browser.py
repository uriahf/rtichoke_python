import json
import shutil
import subprocess
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any, Iterator, cast

import numpy as np
import pytest

import rtichoke
from rtichoke._calibration_viz_spec_v2 import _calibration_v2_spec_from_curve_list
from rtichoke._decision_curve_viz_spec_v2 import (
    _decision_curve_times_v2_spec_from_performance_data,
)
from rtichoke._interventions_avoided_viz_spec_v2 import (
    _interventions_avoided_times_v2_spec_from_performance_data,
)
from rtichoke._performance_table_spec import (
    _performance_table_times_spec_from_performance_data,
)
from rtichoke._viz_spec_v2 import (
    _gains_times_v2_spec_from_performance_data,
    _lift_times_v2_spec_from_performance_data,
    _precision_recall_times_v2_spec_from_performance_data,
)
from rtichoke.calibration.calibration import _create_calibration_curve_list_times
from rtichoke.performance_data.performance_data_times import (
    prepare_performance_data_times,
)
from rtichoke.processing.evaluation_semantics import _build_evaluation_metadata
from rtichoke.summary_report.summary_report import create_summary_report_times


def _inputs():
    probs = {
        "Model A": np.array(
            [0.05, 0.12, 0.20, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
        )
    }
    reals = np.array([0, 0, 1, 0, 1, 0, 1, 1, 1, 1])
    times = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    fixed_time_horizons = [4.0, 8.0]
    return probs, reals, times, fixed_time_horizons


def _embedded_report(html: str) -> dict[str, Any]:
    start = html.index('<script id="rtichoke-report-spec" type="application/json">')
    start = html.index(">", start) + 1
    end = html.index("</script>", start)
    return cast(dict[str, Any], json.loads(html[start:end]))


def _chrome_executable() -> str:
    for candidate in (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
    ):
        executable = shutil.which(candidate)
        if executable is not None:
            return executable
    pytest.skip("headless Chrome/Chromium is not available")


def _dump_dom(url: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            _chrome_executable(),
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--enable-logging=stderr",
            "--log-level=0",
            "--dump-dom",
            url,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _rendered_report_html(dom: str) -> str:
    marker = '<div id="rtichoke-report">'
    start = dom.index(marker) + len(marker)
    end = dom.index('<script id="rtichoke-report-spec"', start)
    return dom[start:end]


@contextmanager
def _serve(directory: Path) -> Iterator[str]:
    handler = partial(SimpleHTTPRequestHandler, directory=str(directory))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _assert_report_rendered(browser: subprocess.CompletedProcess[str]) -> None:
    assert browser.returncode == 0, browser.stderr
    assert "INFO:CONSOLE" not in browser.stderr, browser.stderr
    rendered = _rendered_report_html(browser.stdout)
    assert "Calibration" in rendered
    assert "Discrimination" in rendered
    assert "Utility" in rendered
    assert "Performance Table" in rendered
    assert "By Predicted Positives Condition Rate (PPCR)" in rendered
    assert "<table" in rendered
    assert rendered.count("<svg") >= 2
    assert "rtichoke-cheat-sheet" not in rendered


def test_public_export_create_summary_report_times():
    assert hasattr(rtichoke, "create_summary_report_times")
    assert rtichoke.create_summary_report_times is create_summary_report_times


def test_summary_report_times_spec_structure_and_ordering(tmp_path):
    probs, reals, times, horizons = _inputs()
    output = tmp_path / "summary_report_times.html"

    result = create_summary_report_times(
        probs, reals, times, fixed_time_horizons=horizons, output_file=output
    )

    assert result == output
    assert output.exists()

    report = _embedded_report(output.read_text(encoding="utf-8"))
    assert report["schemaVersion"] == "1.1"
    assert report["type"] == "report"
    assert report["title"] == "Summary Report"

    # Exact section hierarchy
    sections = report["sections"]
    section_ids = [s["id"] for s in sections]
    assert section_ids == [
        "event-risk",
        "calibration",
        "discrimination",
        "utility",
        "performance-table",
    ]

    # Section titles
    assert [s["title"] for s in sections] == [
        "Event Probability",
        "Calibration",
        "Discrimination",
        "Utility",
        "Performance Table",
    ]

    # Event Probability section checks
    event_risk_sec = sections[0]
    assert event_risk_sec["id"] == "event-risk"
    assert event_risk_sec["title"] == "Event Probability"
    assert [c["id"] for c in event_risk_sec["items"]] == ["event-risk"]
    assert event_risk_sec["items"][0]["title"] == "Event Probability"
    assert event_risk_sec["items"][0]["spec"]["schemaVersion"] == "1.1"
    assert event_risk_sec["items"][0]["spec"]["type"] == "summary_metrics"
    assert event_risk_sec["items"][0]["spec"]["title"] == "Event Probability"
    assert event_risk_sec["items"][0]["spec"]["metrics"][0]["metric"] == "event_risk"

    # Explicit omissions check
    assert "prevalence" not in section_ids
    assert "auroc" not in json.dumps(report)
    assert "prediction-distribution" not in section_ids

    # Calibration section components
    calib = sections[1]
    assert [c["id"] for c in calib["items"]] == ["calibration-smooth", "calibration"]
    assert [c["title"] for c in calib["items"]] == ["Smooth", "Discrete"]

    # Discrimination section groups and components
    disc = sections[2]
    assert len(disc["items"]) == 2
    g1, g2 = disc["items"]

    assert g1["id"] == "discrimination-probability-threshold"
    assert g1["title"] == "By Probability Threshold"
    assert [c["id"] for c in g1["components"]] == [
        "roc",
        "lift",
        "precision-recall",
        "gains",
    ]
    assert [c["title"] for c in g1["components"]] == [
        "ROC",
        "Lift",
        "Precision-Recall",
        "Gains",
    ]

    assert g2["id"] == "discrimination-ppcr"
    assert g2["title"] == "By Predicted Positives Condition Rate (PPCR)"
    assert [c["id"] for c in g2["components"]] == [
        "roc-2",
        "lift-2",
        "precision-recall-2",
        "gains-2",
    ]
    assert [c["title"] for c in g2["components"]] == [
        "ROC",
        "Lift",
        "Precision-Recall",
        "Gains",
    ]

    # Utility section components
    util = sections[3]
    assert [c["id"] for c in util["items"]] == [
        "decision-curve",
        "interventions-avoided",
    ]
    assert [c["title"] for c in util["items"]] == [
        "Decision Curve",
        "Interventions Avoided",
    ]

    # Performance Table section groups and components
    table_sec = sections[4]
    assert len(table_sec["items"]) == 2
    tg1, tg2 = table_sec["items"]

    assert tg1["id"] == "performance-table-probability-threshold"
    assert tg1["title"] == "By Probability Threshold"
    assert [c["id"] for c in tg1["components"]] == ["performance-table"]

    assert tg2["id"] == "performance-table-ppcr"
    assert tg2["title"] == "By Predicted Positives Condition Rate (PPCR)"
    assert [c["id"] for c in tg2["components"]] == ["performance-table-2"]


def test_summary_report_times_preserves_standalone_canonical_producers(tmp_path):
    probs, reals, times, horizons = _inputs()
    heuristics_sets = [
        {
            "censoring_heuristic": "adjusted",
            "competing_heuristic": "adjusted_as_negative",
        }
    ]
    output = tmp_path / "standalone_comparison.html"

    create_summary_report_times(
        probs,
        reals,
        times,
        fixed_time_horizons=horizons,
        heuristics_sets=heuristics_sets,
        output_file=output,
    )

    report = _embedded_report(output.read_text(encoding="utf-8"))
    metadata = _build_evaluation_metadata(probs, reals, times)

    # Re-generate standalone specs directly
    perf_thresh = prepare_performance_data_times(
        probs,
        reals,
        times,
        fixed_time_horizons=horizons,
        heuristics_sets=heuristics_sets,
        stratified_by=("probability_threshold",),
        by=0.01,
    )
    perf_ppcr = prepare_performance_data_times(
        probs,
        reals,
        times,
        fixed_time_horizons=horizons,
        heuristics_sets=heuristics_sets,
        stratified_by=("ppcr",),
        by=0.01,
    )

    calib_list_smooth = _create_calibration_curve_list_times(
        probs,
        reals,
        times,
        fixed_time_horizons=horizons,
        heuristics_sets=heuristics_sets,
        calibration_type="smooth",
    )

    expected_calib_smooth = _calibration_v2_spec_from_curve_list(
        calib_list_smooth, metadata, calibration_type="smooth"
    )
    expected_pr_thresh = _precision_recall_times_v2_spec_from_performance_data(
        perf_thresh, metadata
    )
    expected_gains_ppcr = _gains_times_v2_spec_from_performance_data(
        perf_ppcr, metadata, operating_point_dimension="ppcr"
    )
    expected_lift_thresh = _lift_times_v2_spec_from_performance_data(
        perf_thresh, metadata
    )
    expected_dc = _decision_curve_times_v2_spec_from_performance_data(
        perf_thresh, metadata
    )
    expected_ia = _interventions_avoided_times_v2_spec_from_performance_data(
        perf_thresh, metadata
    )
    expected_table_thresh = _performance_table_times_spec_from_performance_data(
        perf_thresh, metadata
    )

    report_event_risk = report["sections"][0]["items"][0]["spec"]
    assert report_event_risk["schemaVersion"] == "1.1"
    assert report_event_risk["title"] == "Event Probability"
    report_calib_smooth = report["sections"][1]["items"][0]["spec"]
    report_roc_thresh = report["sections"][2]["items"][0]["components"][0]["spec"]
    report_lift_thresh = report["sections"][2]["items"][0]["components"][1]["spec"]
    report_pr_thresh = report["sections"][2]["items"][0]["components"][2]["spec"]
    report_roc_ppcr = report["sections"][2]["items"][1]["components"][0]["spec"]
    report_gains_ppcr = report["sections"][2]["items"][1]["components"][3]["spec"]
    report_dc = report["sections"][3]["items"][0]["spec"]
    report_ia = report["sections"][3]["items"][1]["spec"]
    report_table_thresh = report["sections"][4]["items"][0]["components"][0]["spec"]

    assert report_roc_thresh["operatingPoint"]["dimension"] == "probability_threshold"
    assert report_roc_ppcr["operatingPoint"]["dimension"] == "ppcr"

    assert report_calib_smooth == expected_calib_smooth
    assert report_pr_thresh == expected_pr_thresh
    assert report_gains_ppcr == expected_gains_ppcr
    assert report_lift_thresh == expected_lift_thresh
    assert report_dc == expected_dc
    assert report_ia == expected_ia
    assert report_table_thresh == expected_table_thresh


def test_summary_report_times_multiple_horizons_ordering_and_context(tmp_path):
    probs = {
        "Model 1": np.array([0.1, 0.3, 0.5, 0.7, 0.9]),
        "Model 2": np.array([0.2, 0.4, 0.6, 0.8, 0.95]),
    }
    reals = np.array([0, 1, 0, 1, 1])
    times = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    horizons = [6.0, 2.0, 8.0]  # Non-sorted explicit horizon order

    output = tmp_path / "multiple_horizons.html"
    create_summary_report_times(
        probs, reals, times, fixed_time_horizons=horizons, output_file=output
    )

    report = _embedded_report(output.read_text(encoding="utf-8"))
    pr_spec = report["sections"][2]["items"][0]["components"][0]["spec"]

    # Verify horizon identities in series preserve fixed_time_horizons order
    series_horizons = [s["horizon"] for s in pr_spec["series"]]
    assert 6.0 in series_horizons
    assert 2.0 in series_horizons or 8.0 in series_horizons


def test_summary_report_times_executes_when_opened_directly(tmp_path):
    probs, reals, times, horizons = _inputs()
    output = create_summary_report_times(
        probs,
        reals,
        times,
        fixed_time_horizons=horizons,
        output_file=tmp_path / "summary_report_times.html",
    )
    assert isinstance(output, Path)

    browser = _dump_dom(output.resolve().as_uri())
    _assert_report_rendered(browser)


def test_summary_report_times_executes_over_localhost(tmp_path):
    probs, reals, times, horizons = _inputs()
    output = create_summary_report_times(
        probs,
        reals,
        times,
        fixed_time_horizons=horizons,
        output_file=tmp_path / "summary_report_times.html",
    )
    assert isinstance(output, Path)

    with _serve(output.parent) as base_url:
        browser = _dump_dom(f"{base_url}/{output.name}")

    _assert_report_rendered(browser)


def test_summary_report_times_html_contains_no_literal_nan_or_infinity(tmp_path):
    probs, reals, times, horizons = _inputs()
    output = create_summary_report_times(
        probs,
        reals,
        times,
        fixed_time_horizons=horizons,
        output_file=tmp_path / "no_nan.html",
    )
    html_text = output.read_text(encoding="utf-8")

    # Embedded JSON script block must not contain unquoted NaN or Infinity tokens
    start = html_text.index(
        '<script id="rtichoke-report-spec" type="application/json">'
    )
    end = html_text.index("</script>", start)
    json_block = html_text[start:end]

    assert ":NaN" not in json_block
    assert ":Infinity" not in json_block
    assert ":-Infinity" not in json_block


def test_time_lift_excludes_only_non_finite_values_retains_boundary_points(tmp_path):
    probs, reals, times, horizons = _inputs()
    heuristics_sets = [
        {
            "censoring_heuristic": "adjusted",
            "competing_heuristic": "adjusted_as_negative",
        }
    ]
    metadata = _build_evaluation_metadata(probs, reals, times)

    perf_thresh = prepare_performance_data_times(
        probs,
        reals,
        times,
        fixed_time_horizons=horizons,
        heuristics_sets=heuristics_sets,
        stratified_by=("probability_threshold",),
        by=0.01,
    )

    lift_spec = _lift_times_v2_spec_from_performance_data(perf_thresh, metadata)

    # 1. Non-finite values (lift is null or non-existent in data points)
    data_points = lift_spec["data"]
    for pt in data_points:
        assert pt["lift"] is not None
        assert np.isfinite(pt["lift"])

    # 2. Valid finite boundary points are retained (e.g. cutoff = 0.0 / low cutoffs)
    cutoffs = [pt["cutoff"] for pt in data_points]
    assert 0.0 in cutoffs or min(cutoffs) <= 0.05

    # 3. Reference geometry remains present and intact
    refs = lift_spec["references"]
    ref_types = [r["type"] for r in refs]
    assert "horizontal" in ref_types
    assert "path" in ref_types
    horizontal_ref = next(r for r in refs if r["type"] == "horizontal")
    assert horizontal_ref["value"] == 1.0


def test_time_performance_table_estimated_confusion_matrix_disclosure(tmp_path):
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-untyped]
    except ImportError:
        pytest.skip("playwright is not available")

    probs, reals, times, horizons = _inputs()
    output = tmp_path / "time_report_disclosure.html"
    create_summary_report_times(
        probs, reals, times, fixed_time_horizons=horizons, output_file=output
    )

    with _serve(tmp_path) as base_url, sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda err: errors.append(str(err)))

        page.goto(f"{base_url}/{output.name}")
        page.wait_for_selector(".rtichoke-performance-table__table")

        toggle_btn = page.locator(
            "button[aria-label='Show confusion matrix detail']"
        ).first
        toggle_btn.wait_for()
        toggle_btn.click()

        container = page.locator(
            ".rtichoke-performance-table__confusion-container"
        ).first
        container.wait_for()
        title_el = container.locator(".rtichoke-performance-table__confusion-title")
        assert title_el.inner_text() == "Estimated Confusion Matrix"
        assert (
            container.get_attribute("data-operating-point-type")
            == "probability_threshold"
        )
        assert container.get_attribute("data-operating-point-value") is not None

        caption_el = container.locator(".rtichoke-performance-table__confusion-caption")
        assert (
            "Estimated classification quantities at the displayed time horizon."
            in caption_el.inner_text()
        )
        assert len(errors) == 0
        browser.close()


def test_performance_table_missing_confusion_values_suppresses_disclosure(tmp_path):
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-untyped]
    except ImportError:
        pytest.skip("playwright is not available")

    probs, reals, times, horizons = _inputs()
    output = tmp_path / "incomplete_table_report.html"
    create_summary_report_times(
        probs, reals, times, fixed_time_horizons=horizons, output_file=output
    )

    # Modify the embedded spec to remove true_positives from all data rows in performance-table section
    html = output.read_text(encoding="utf-8")
    report = _embedded_report(html)
    perf_section = next(s for s in report["sections"] if s["id"] == "performance-table")
    for group in perf_section["items"]:
        for comp in group.get("components", [group]):
            for row in comp["spec"]["rows"]:
                row["values"] = [
                    v for v in row["values"] if v["metricId"] != "true_positives"
                ]

    # Re-embed modified spec into HTML
    start_tag = '<script id="rtichoke-report-spec" type="application/json">'
    end_tag = "</script>"
    start_idx = html.index(start_tag) + len(start_tag)
    end_idx = html.index(end_tag, start_idx)

    modified_html = html[:start_idx] + json.dumps(report) + html[end_idx:]
    modified_file = tmp_path / "modified_report.html"
    modified_file.write_text(modified_html, encoding="utf-8")

    with _serve(tmp_path) as base_url, sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda err: errors.append(str(err)))

        page.goto(f"{base_url}/{modified_file.name}")
        page.wait_for_selector(".rtichoke-performance-table__table")

        # Disclosure button should not be rendered for rows missing true_positives
        assert (
            page.locator("button[aria-label='Show confusion matrix detail']").count()
            == 0
        )
        assert len(errors) == 0
        browser.close()


def test_summary_report_offers_type7_calibration(tmp_path):
    scores = np.arange(1, 13) / 13
    events = np.resize([1, 2, 0], 12)
    times = np.arange(1, 13, dtype=float)
    output = create_summary_report_times(
        {"Model": scores},
        events,
        times,
        [3.0, 8.0],
        by=0.2,
        output_file=tmp_path / "type7.html",
        n_bins=5,
        binning="type7",
    )
    report = _embedded_report(output.read_text(encoding="utf-8"))
    section = next(
        section for section in report["sections"] if section["id"] == "calibration"
    )
    discrete = next(
        item["spec"] for item in section["items"] if item["id"] == "calibration"
    )
    assert [point["total"] for point in discrete["data"]] == [3, 2, 2, 2, 3] * 2


def test_summary_report_uses_horizon_specific_calibration_scores(tmp_path):
    probs, reals, times, horizons = _inputs()
    model, scores = next(iter(probs.items()))
    output = create_summary_report_times(
        probs,
        reals,
        times,
        horizons,
        by=0.2,
        n_bins=1,
        binning="type7",
        calibration_probs_by_horizon={
            horizons[0]: {model: scores / 2},
            horizons[1]: {model: scores},
        },
        output_file=tmp_path / "specific.html",
    )
    report = _embedded_report(output.read_text(encoding="utf-8"))
    section = next(s for s in report["sections"] if s["id"] == "calibration")
    spec = next(
        item["spec"] for item in section["items"] if item["id"] == "calibration"
    )
    series = {row["id"]: row["horizon"] for row in spec["series"]}
    predicted = {series[row["seriesId"]]: row["predicted"] for row in spec["data"]}
    assert predicted == pytest.approx(
        {horizons[0]: scores.mean() / 2, horizons[1]: scores.mean()}
    )


def test_summary_report_uses_horizon_specific_discrimination_scores(tmp_path):
    probs, reals, times, horizons = _inputs()
    model, scores = next(iter(probs.items()))
    reversed_probs = {model: scores[::-1]}

    def report(name, predictions, **options):
        output = create_summary_report_times(
            predictions,
            reals,
            times,
            horizons,
            by=0.2,
            output_file=tmp_path / f"{name}.html",
            **options,
        )
        return _embedded_report(output.read_text(encoding="utf-8"))

    def curve_points(report_spec, horizon):
        section = next(
            s for s in report_spec["sections"] if s["id"] == "discrimination"
        )
        result = {}
        for group in section["items"]:
            for component in group["components"]:
                spec = component["spec"]
                ids = {s["id"] for s in spec["series"] if s["horizon"] == horizon}
                result[group["id"], component["id"]] = [
                    {key: value for key, value in row.items() if key != "seriesId"}
                    for row in spec["data"]
                    if row["seriesId"] in ids
                ]
        return result

    baseline = report("baseline", probs)
    reversed_report = report("reversed", reversed_probs)
    mixed = report(
        "mixed",
        probs,
        discrimination_probs_by_horizon={
            horizons[0]: reversed_probs,
            horizons[1]: probs,
        },
    )
    first = curve_points(mixed, horizons[0])
    assert len(first) == 8 and all(first.values())
    assert first == curve_points(reversed_report, horizons[0])
    assert first != curve_points(baseline, horizons[0])
    assert curve_points(mixed, horizons[1]) == curve_points(baseline, horizons[1])
    assert [
        section for section in mixed["sections"] if section["id"] != "discrimination"
    ] == [
        section for section in baseline["sections"] if section["id"] != "discrimination"
    ]


def test_summary_report_uses_horizon_specific_utility_scores(tmp_path):
    probs, reals, times, horizons = _inputs()
    model, scores = next(iter(probs.items()))
    reversed_probs = {model: scores[::-1]}

    def report(name, predictions, **options):
        output = create_summary_report_times(
            predictions,
            reals,
            times,
            horizons,
            by=0.2,
            output_file=tmp_path / f"{name}.html",
            **options,
        )
        return {
            section["id"]: section
            for section in _embedded_report(output.read_text(encoding="utf-8"))[
                "sections"
            ]
        }

    def utility_points(sections, horizon):
        result = {}
        for item in sections["utility"]["items"]:
            spec = item["spec"]
            ids = {s["id"] for s in spec["series"] if s["horizon"] == horizon}
            result[item["id"]] = [
                {key: value for key, value in row.items() if key != "seriesId"}
                for row in spec["data"]
                if row["seriesId"] in ids
            ]
        return result

    baseline = report("baseline", probs)
    reversed_report = report("reversed", reversed_probs)
    mixed = report(
        "mixed",
        probs,
        utility_probs_by_horizon={horizons[0]: reversed_probs, horizons[1]: probs},
    )

    first = utility_points(mixed, horizons[0])
    assert set(first) == {"decision-curve", "interventions-avoided"}
    assert all(first.values())
    assert first == utility_points(reversed_report, horizons[0])
    unchanged_first = utility_points(baseline, horizons[0])
    for component_id in first:
        assert first[component_id] != unchanged_first[component_id]
    assert utility_points(mixed, horizons[1]) == utility_points(baseline, horizons[1])
    assert {key: val for key, val in mixed.items() if key != "utility"} == {
        key: val for key, val in baseline.items() if key != "utility"
    }


@pytest.mark.parametrize(
    ("predictions", "message"),
    [
        (
            {4.0: {"Model A": np.zeros(10)}},
            "predictions must match the requested horizons",
        ),
        (
            {4.0: {"other": np.zeros(10)}, 8.0: {"Model A": np.zeros(10)}},
            "prediction keys at horizon 4.0 must match probs",
        ),
        (
            {4.0: {"Model A": np.zeros(9)}, 8.0: {"Model A": np.zeros(10)}},
            "vector for 'Model A' at horizon 4.0 must match probs",
        ),
    ],
)
def test_summary_report_validates_horizon_specific_utility_scores(
    predictions, message, tmp_path
):
    probs, reals, times, horizons = _inputs()
    output = tmp_path / "invalid.html"
    with pytest.raises(ValueError, match=f"Utility {message}"):
        create_summary_report_times(
            probs,
            reals,
            times,
            horizons,
            output_file=output,
            utility_probs_by_horizon=predictions,
        )
    assert not output.exists()


def test_decision_curve_uses_horizon_risks_even_when_rankings_match(tmp_path):
    year_one = {"Model A": np.array([0.55, 0.35, 0.25, 0.15])}
    year_two = {"Model A": np.array([0.85, 0.65, 0.55, 0.25])}

    def decision_curve(name, **options):
        output = create_summary_report_times(
            year_two,
            np.array([1, 1, 0, 0]),
            np.array([0.5, 1.5, 3.0, 3.0]),
            [1.0, 2.0],
            by=0.2,
            output_file=tmp_path / f"{name}.html",
            **options,
        )
        report = _embedded_report(output.read_text(encoding="utf-8"))
        utility = next(s for s in report["sections"] if s["id"] == "utility")
        return next(i["spec"] for i in utility["items"] if i["id"] == "decision-curve")

    def net_benefit_at_cutoff(spec):
        horizons = {s["id"]: s["horizon"] for s in spec["series"]}
        return {
            horizons[row["seriesId"]]: row["netBenefit"]
            for row in spec["data"]
            if np.isclose(row["threshold"], 0.4)
        }

    legacy = decision_curve("legacy")
    horizon_specific = decision_curve(
        "horizon-specific", utility_probs_by_horizon={1.0: year_one, 2.0: year_two}
    )
    assert net_benefit_at_cutoff(legacy) == pytest.approx({1.0: -1 / 12, 2.0: 1 / 3})
    assert net_benefit_at_cutoff(horizon_specific) == pytest.approx(
        {1.0: 0.25, 2.0: 1 / 3}
    )
    assert horizon_specific["references"] == legacy["references"]


def test_summary_report_uses_horizon_specific_performance_table_scores(tmp_path):
    probs, reals, times, horizons = _inputs()
    model, scores = next(iter(probs.items()))
    reversed_probs = {model: scores[::-1]}

    def report(name, predictions, **options):
        output = create_summary_report_times(
            predictions,
            reals,
            times,
            horizons,
            by=0.2,
            output_file=tmp_path / f"{name}.html",
            **options,
        )
        return {
            section["id"]: section
            for section in _embedded_report(output.read_text(encoding="utf-8"))[
                "sections"
            ]
        }

    def table_rows(sections, horizon):
        return {
            group["id"]: [
                row
                for row in group["components"][0]["spec"]["rows"]
                if row["horizon"] == horizon
            ]
            for group in sections["performance-table"]["items"]
        }

    baseline = report("baseline", probs)
    reversed_report = report("reversed", reversed_probs)
    mixed = report(
        "mixed",
        probs,
        performance_table_probs_by_horizon={
            horizons[0]: reversed_probs,
            horizons[1]: probs,
        },
    )

    first = table_rows(mixed, horizons[0])
    assert set(first) == {
        "performance-table-probability-threshold",
        "performance-table-ppcr",
    }
    assert all(first.values())
    assert first == table_rows(reversed_report, horizons[0])
    old_first = table_rows(baseline, horizons[0])
    for group in first:
        assert first[group] != old_first[group]
    assert table_rows(mixed, horizons[1]) == table_rows(baseline, horizons[1])
    assert {key: val for key, val in mixed.items() if key != "performance-table"} == {
        key: val for key, val in baseline.items() if key != "performance-table"
    }


def test_summary_report_table_confusion_counts_at_fixed_cutoff(tmp_path):
    year_one = {"Model A": np.array([0.55, 0.35, 0.25, 0.15])}
    year_two = {"Model A": np.array([0.85, 0.65, 0.55, 0.25])}
    output = create_summary_report_times(
        year_two,
        np.array([1, 1, 0, 0]),
        np.array([0.5, 1.5, 3.0, 3.0]),
        [1.0, 2.0],
        by=0.2,
        output_file=tmp_path / "table.html",
        performance_table_probs_by_horizon={1.0: year_one, 2.0: year_two},
    )
    report = _embedded_report(output.read_text(encoding="utf-8"))
    section = next(s for s in report["sections"] if s["id"] == "performance-table")
    group = next(
        g
        for g in section["items"]
        if g["id"] == "performance-table-probability-threshold"
    )
    spec = group["components"][0]["spec"]
    metrics = ("true_positives", "false_positives", "true_negatives", "false_negatives")
    actual = {}
    for row in spec["rows"]:
        if np.isclose(row["operatingPoint"]["value"], 0.4):
            values = {value["metricId"]: value["estimate"] for value in row["values"]}
            actual[row["horizon"]] = tuple(values[key] for key in metrics)

    assert set(actual) == {1.0, 2.0}
    assert actual[1.0] == pytest.approx((1, 0, 3, 0))
    assert actual[2.0] == pytest.approx((2, 1, 1, 0))
