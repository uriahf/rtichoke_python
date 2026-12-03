"""Public summary-report entry points."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, Literal, Union, cast

import numpy as np
import polars as pl

from rtichoke._calibration_viz_spec_v2 import _calibration_v2_spec_from_curve_list
from rtichoke._decision_curve_viz_spec_v2 import (
    _decision_curve_times_v2_spec_from_performance_data,
    _decision_curve_v2_spec_from_performance_data,
)
from rtichoke._interventions_avoided_viz_spec_v2 import (
    _interventions_avoided_times_v2_spec_from_performance_data,
    _interventions_avoided_v2_spec_from_performance_data,
)
from rtichoke._performance_table_spec import (
    _performance_table_spec_from_performance_data,
    _performance_table_times_spec_from_performance_data,
)
from rtichoke._report_browser import RtichokeBrowserReport
from rtichoke._report_spec import _build_report_spec_v11
from rtichoke._summary_metrics_spec import (
    _auroc_summary_metrics_spec,
    _event_risk_summary_metrics_spec,
    _prevalence_summary_metrics_spec,
)
from rtichoke._terminal_outcome_distribution import (
    _prepare_terminal_outcome_distributions,
    _terminal_outcome_distribution_v2_spec,
)
from rtichoke._viz_spec_v2 import (
    _gains_times_v2_spec_from_performance_data,
    _gains_v2_spec_from_performance_data,
    _lift_times_v2_spec_from_performance_data,
    _lift_v2_spec_from_performance_data,
    _precision_recall_times_v2_spec_from_performance_data,
    _precision_recall_v2_spec_from_performance_data,
    _prediction_distribution_v2_spec,
    _roc_times_v2_spec_from_performance_data,
    _roc_v2_spec_from_performance_data,
)
from rtichoke.calibration.calibration import (
    _create_calibration_curve_list,
    _create_calibration_curve_list_times,
)
from rtichoke.performance_data.performance_data import prepare_performance_data
from rtichoke.performance_data.performance_data_times import (
    prepare_performance_data_times,
)
from rtichoke.performance_data.probs_distribution import (
    _prepare_probs_distribution_data,
)
from rtichoke.processing.evaluation_semantics import _build_evaluation_metadata
from rtichoke.processing.send_post_request_to_r_rtichoke import (
    send_requests_to_rtichoke_r,
)
from rtichoke.processing.transforms import _create_list_data_to_adjust
from rtichoke.reals_distribution import (
    _outcome_distribution_v2_spec,
    _validate_outcome_event_times,
)

SummaryReportRenderer = Literal["r", "browser"]
RealsSummaryReportRenderer = Literal["browser", "rtichoke_viz"]

_DEFAULT_TIME_HEURISTICS = [
    {
        "censoring_heuristic": "adjusted",
        "competing_heuristic": "adjusted_as_negative",
    }
]


def create_summary_report_times(
    probs: Dict[str, np.ndarray],
    reals: Union[np.ndarray, Dict[str, np.ndarray]],
    times: Union[np.ndarray, Dict[str, np.ndarray]],
    fixed_time_horizons: list[float],
    heuristics_sets: list[dict] | None = None,
    by: float = 0.01,
    *,
    output_file: str | Path = "summary_report_times.html",
    n_bins: int = 10,
    binning: str = "rank",
    calibration_probs_by_horizon: dict[float, dict[str, np.ndarray]] | None = None,
    discrimination_probs_by_horizon: dict[float, dict[str, np.ndarray]] | None = None,
    utility_probs_by_horizon: dict[float, dict[str, np.ndarray]] | None = None,
    performance_table_probs_by_horizon: dict[float, dict[str, np.ndarray]]
    | None = None,
) -> Path:
    """Create a canonical browser time-dependent model-performance summary report.

    The generated time-dependent browser report contains five top-level sections:

    1. Event Probability
    2. Calibration
    3. Discrimination
    4. Utility
    5. Performance Table

    Compared with the static browser Summary Report, it intentionally omits:

    * Prevalence section (replaced by Event Probability over time);
    * Prediction Distribution section;
    * AUROC summary metric.

    Parameters
    ----------
    probs : Dict[str, np.ndarray]
        A dictionary mapping model or population names to predicted probabilities.
    reals : Union[np.ndarray, Dict[str, np.ndarray]]
        The true outcome labels (0, 1, 2).
    times : Union[np.ndarray, Dict[str, np.ndarray]]
        Follow-up times.
    fixed_time_horizons : list[float]
        Fixed time horizons for evaluation.
    heuristics_sets : list[dict], optional
        List of heuristic configurations for censoring and competing events.
        Defaults to ``[{"censoring_heuristic": "adjusted", "competing_heuristic": "adjusted_as_negative"}]``.
    by : float, optional
        Step size for probability thresholds / Predicted Positives Condition Rate (PPCR).
        Defaults to 0.01.
    output_file : str or pathlib.Path, optional
        HTML destination file path. Defaults to ``"summary_report_times.html"``.

    n_bins : int, optional
        Number of groups for discrete calibration. Defaults to 10.
    binning : {"rank", "type7"}, optional
        Grouping for discrete calibration. Type-7 requires adjusted censoring.
        Use five groups for the grouping rule in the R time report.

    calibration_probs_by_horizon : dict, optional
        Calibration predictions keyed by horizon, then by the model or
        population names in ``probs``. Include every requested horizon.
        Vectors follow the same subject order as ``probs``.
    discrimination_probs_by_horizon : dict, optional
        Predictions for ROC, precision-recall, gains, and lift, keyed by horizon
        and then by the names in ``probs``. Include every requested horizon and
        preserve subject order. Defaults to using ``probs`` at every horizon.
    utility_probs_by_horizon : dict, optional
        Predictions for Decision Curve and Interventions Avoided, keyed by
        horizon and then by the names in ``probs``. Include every requested
        horizon and preserve subject order. Defaults to using ``probs`` at every
        horizon. Does not change the Performance Table or other sections.
    performance_table_probs_by_horizon : dict, optional
        Predictions for both Performance Table operating-point views, keyed by
        horizon and then by the names in ``probs``. Include every requested
        horizon and preserve subject order. Defaults to using ``probs`` at every
        horizon. Does not change other sections.

    Returns
    -------
    pathlib.Path
        The generated HTML file path.
    """
    if heuristics_sets is None:
        heuristics_sets = [dict(_DEFAULT_TIME_HEURISTICS[0])]

    for section, predictions_by_horizon in (
        ("Calibration", calibration_probs_by_horizon),
        ("Discrimination", discrimination_probs_by_horizon),
        ("Utility", utility_probs_by_horizon),
        ("Performance Table", performance_table_probs_by_horizon),
    ):
        if predictions_by_horizon is None:
            continue
        if set(predictions_by_horizon) != set(fixed_time_horizons):
            raise ValueError(
                f"{section} predictions must match the requested horizons."
            )
        for horizon, predictions in predictions_by_horizon.items():
            if predictions.keys() != probs.keys():
                raise ValueError(
                    f"{section} prediction keys at horizon {horizon} must match probs."
                )
            for name, values in predictions.items():
                if values.ndim != 1 or values.shape != probs[name].shape:
                    raise ValueError(
                        f"{section} vector for {name!r} at horizon {horizon} must match probs."
                    )

    metadata = _build_evaluation_metadata(probs, reals, times)

    perf_data_thresh = prepare_performance_data_times(
        probs,
        reals,
        times,
        fixed_time_horizons=fixed_time_horizons,
        heuristics_sets=heuristics_sets,
        stratified_by=("probability_threshold",),
        by=by,
    )
    perf_data_ppcr = prepare_performance_data_times(
        probs,
        reals,
        times,
        fixed_time_horizons=fixed_time_horizons,
        heuristics_sets=heuristics_sets,
        stratified_by=("ppcr",),
        by=by,
    )

    report_heuristics = heuristics_sets

    def calibration_spec(method: str) -> dict[str, Any]:
        options: dict[str, Any] = (
            {"n_bins": n_bins, "binning": binning} if method == "discrete" else {}
        )
        if calibration_probs_by_horizon is None:
            curves = _create_calibration_curve_list_times(
                probs,
                reals,
                times,
                fixed_time_horizons=fixed_time_horizons,
                heuristics_sets=report_heuristics,
                calibration_type=method,
                **options,
            )
        else:
            by_horizon = [
                _create_calibration_curve_list_times(
                    calibration_probs_by_horizon[horizon],
                    reals,
                    times,
                    fixed_time_horizons=[horizon],
                    heuristics_sets=report_heuristics,
                    calibration_type=method,
                    **options,
                )
                for horizon in fixed_time_horizons
            ]
            point_key = "calibration_bins_dat" if method == "discrete" else "smooth_dat"
            curves = {
                key: pl.concat([curve[key] for curve in by_horizon])
                for key in (point_key, "histogram_for_calibration")
            }
        return _calibration_v2_spec_from_curve_list(
            curves, metadata, calibration_type=method
        )

    calib_smooth_spec = calibration_spec("smooth")
    calib_discrete_spec = calibration_spec("discrete")

    def performance_by_horizon(
        predictions_by_horizon: dict[float, dict[str, np.ndarray]] | None,
        default: pl.DataFrame,
        dimension: Literal["probability_threshold", "ppcr"],
    ) -> pl.DataFrame:
        if predictions_by_horizon is None:
            return default
        return pl.concat(
            [
                prepare_performance_data_times(
                    predictions_by_horizon[horizon],
                    reals,
                    times,
                    fixed_time_horizons=[horizon],
                    heuristics_sets=report_heuristics,
                    stratified_by=(dimension,),
                    by=by,
                )
                for horizon in dict.fromkeys(fixed_time_horizons)
            ]
        )

    discrimination_thresh = performance_by_horizon(
        discrimination_probs_by_horizon, perf_data_thresh, "probability_threshold"
    )
    discrimination_ppcr = performance_by_horizon(
        discrimination_probs_by_horizon, perf_data_ppcr, "ppcr"
    )

    roc_thresh_spec = _roc_times_v2_spec_from_performance_data(
        discrimination_thresh,
        metadata,
        operating_point_dimension="probability_threshold",
    )
    pr_thresh_spec = _precision_recall_times_v2_spec_from_performance_data(
        discrimination_thresh,
        metadata,
        operating_point_dimension="probability_threshold",
    )
    gains_thresh_spec = _gains_times_v2_spec_from_performance_data(
        discrimination_thresh,
        metadata,
        operating_point_dimension="probability_threshold",
    )
    lift_thresh_spec = _lift_times_v2_spec_from_performance_data(
        discrimination_thresh,
        metadata,
        operating_point_dimension="probability_threshold",
    )

    roc_ppcr_spec = _roc_times_v2_spec_from_performance_data(
        discrimination_ppcr, metadata, operating_point_dimension="ppcr"
    )
    pr_ppcr_spec = _precision_recall_times_v2_spec_from_performance_data(
        discrimination_ppcr, metadata, operating_point_dimension="ppcr"
    )
    gains_ppcr_spec = _gains_times_v2_spec_from_performance_data(
        discrimination_ppcr, metadata, operating_point_dimension="ppcr"
    )
    lift_ppcr_spec = _lift_times_v2_spec_from_performance_data(
        discrimination_ppcr, metadata, operating_point_dimension="ppcr"
    )

    utility_thresh = performance_by_horizon(
        utility_probs_by_horizon, perf_data_thresh, "probability_threshold"
    )
    decision_curve_spec = _decision_curve_times_v2_spec_from_performance_data(
        utility_thresh, metadata, operating_point_dimension="probability_threshold"
    )
    interventions_avoided_spec = (
        _interventions_avoided_times_v2_spec_from_performance_data(
            utility_thresh,
            metadata,
            operating_point_dimension="probability_threshold",
        )
    )

    table_thresh_spec = _performance_table_times_spec_from_performance_data(
        performance_by_horizon(
            performance_table_probs_by_horizon,
            perf_data_thresh,
            "probability_threshold",
        ),
        metadata,
    )
    table_ppcr_spec = _performance_table_times_spec_from_performance_data(
        performance_by_horizon(
            performance_table_probs_by_horizon, perf_data_ppcr, "ppcr"
        ),
        metadata,
    )

    event_risk_spec = _event_risk_summary_metrics_spec(
        perf_data_thresh, metadata, fixed_time_horizons
    )

    sections = [
        {
            "id": "event-risk",
            "title": "Event Probability",
            "components": [
                {
                    "id": "event-risk",
                    "title": "Event Probability",
                    "spec": event_risk_spec,
                }
            ],
        },
        {
            "id": "calibration",
            "title": "Calibration",
            "components": [
                {
                    "id": "calibration-smooth",
                    "title": "Smooth",
                    "spec": calib_smooth_spec,
                },
                {
                    "id": "calibration",
                    "title": "Discrete",
                    "spec": calib_discrete_spec,
                },
            ],
        },
        {
            "id": "discrimination",
            "title": "Discrimination",
            "groups": [
                {
                    "id": "discrimination-probability-threshold",
                    "title": "By Probability Threshold",
                    "components": [
                        {"id": "roc", "title": "ROC", "spec": roc_thresh_spec},
                        {"id": "lift", "title": "Lift", "spec": lift_thresh_spec},
                        {
                            "id": "precision-recall",
                            "title": "Precision-Recall",
                            "spec": pr_thresh_spec,
                        },
                        {
                            "id": "gains",
                            "title": "Gains",
                            "spec": gains_thresh_spec,
                        },
                    ],
                },
                {
                    "id": "discrimination-ppcr",
                    "title": "By Predicted Positives Condition Rate (PPCR)",
                    "components": [
                        {"id": "roc-2", "title": "ROC", "spec": roc_ppcr_spec},
                        {"id": "lift-2", "title": "Lift", "spec": lift_ppcr_spec},
                        {
                            "id": "precision-recall-2",
                            "title": "Precision-Recall",
                            "spec": pr_ppcr_spec,
                        },
                        {
                            "id": "gains-2",
                            "title": "Gains",
                            "spec": gains_ppcr_spec,
                        },
                    ],
                },
            ],
        },
        {
            "id": "utility",
            "title": "Utility",
            "components": [
                {
                    "id": "decision-curve",
                    "title": "Decision Curve",
                    "spec": decision_curve_spec,
                },
                {
                    "id": "interventions-avoided",
                    "title": "Interventions Avoided",
                    "spec": interventions_avoided_spec,
                },
            ],
        },
        {
            "id": "performance-table",
            "title": "Performance Table",
            "groups": [
                {
                    "id": "performance-table-probability-threshold",
                    "title": "By Probability Threshold",
                    "components": [
                        {
                            "id": "performance-table",
                            "title": "Performance Table",
                            "spec": table_thresh_spec,
                        }
                    ],
                },
                {
                    "id": "performance-table-ppcr",
                    "title": "By Predicted Positives Condition Rate (PPCR)",
                    "components": [
                        {
                            "id": "performance-table-2",
                            "title": "Performance Table",
                            "spec": table_ppcr_spec,
                        }
                    ],
                },
            ],
        },
    ]

    report = _build_report_spec_v11(sections, title="Summary Report")
    return RtichokeBrowserReport(cast(dict[str, Any], report)).write_html(output_file)


def create_reals_summary_report_times(
    reals: Union[np.ndarray, list[int], Dict[str, Any]],
    times: Union[np.ndarray, list[float], Dict[str, Any]],
    fixed_time_horizons: list[float],
    *,
    renderer: RealsSummaryReportRenderer = "browser",
    output_file: str | Path = "summary_report_times.html",
    heuristics: bool = False,
) -> Path:
    """Create a minimal time-dependent outcome distribution browser summary report.

    The report contains only Outcome Distribution, without predictions or
    model-performance metrics. By default it displays raw observed statuses.
    Enable ``heuristics`` for eight interactive censoring/competing-event
    combinations using the existing Kaplan-Meier/Aalen-Johansen preparation.

    Parameters
    ----------
    reals : Union[np.ndarray, list[int], Dict[str, Any]]
        Outcome labels: 0 = censored, 1 = primary event, 2 = competing event.
        Dictionary keys name distinct populations and must match ``times``
        in both keys and order. Each population must be nonempty.
    times : Union[np.ndarray, list[float], Dict[str, Any]]
        Follow-up times. Target and competing events require positive times.
        Censoring may occur at time zero.
    fixed_time_horizons : list[float]
        Nonempty finite nonnegative horizons; sorted, deduplicated, with zero
        included. Events at the horizon are included; censoring at the horizon
        remains event-free when censoring is excluded.
    renderer : {"browser", "rtichoke_viz"}, optional
        Renderer backend. Defaults to ``"browser"``.
    output_file : str or pathlib.Path, optional
        HTML destination file path. Defaults to ``"summary_report_times.html"``.
    heuristics : bool, optional
        Enable censoring and competing-event controls. Defaults to ``False``.
        The initial selection adjusts censoring and treats competing events as
        negative. Exclusions define a retained population at each horizon;
        exclusion percentages use original population size. Empty retained
        populations have unavailable estimates. Beyond follow-up support,
        displayed estimates retain the estimator's last plateau. Adjusted
        estimates require the relevant independent-censoring assumptions.

    Returns
    -------
    pathlib.Path
        The generated HTML file path.

    Examples
    --------
    >>> create_reals_summary_report_times(
    ...     reals=[1, 0, 2], times=[2, 5, 4], fixed_time_horizons=[3, 5],
    ...     output_file="outcomes.html", heuristics=True,
    ... )  # doctest: +SKIP
    """
    if renderer not in ("browser", "rtichoke_viz"):
        raise ValueError(
            f"Unsupported renderer {renderer!r}. 'create_reals_summary_report_times' supports 'browser' and 'rtichoke_viz'."
        )
    if not isinstance(heuristics, bool):
        raise ValueError("heuristics must be a bool.")
    populations, horizons = _reals_report_inputs(reals, times, fixed_time_horizons)
    if heuristics:
        outcome_spec = _terminal_outcome_distribution_v2_spec(
            _prepare_terminal_outcome_distributions(populations, horizons)
        )
    else:
        outcome_spec = _outcome_distribution_v2_spec(
            reals=reals,
            times=times,
            fixed_time_horizons=horizons,
            title="Outcome Distribution",
        )
    sections = [
        {
            "id": "outcome-distribution",
            "title": "Outcome Distribution",
            "components": [
                {
                    "id": "outcome-distribution",
                    "title": "Outcome Distribution",
                    "spec": outcome_spec,
                }
            ],
        }
    ]
    report = _build_report_spec_v11(sections, title="Time-Dependent Summary Report")
    if heuristics:
        report["heuristics"] = {
            "active": "adjusted:adjusted_as_negative",
            "available": list(outcome_spec["variants"]),
        }
    return RtichokeBrowserReport(
        cast(dict[str, Any], report),
        header_annotation_html=_reals_report_note_html(heuristics),
    ).write_html(output_file)


def _reals_report_inputs(
    reals: Union[np.ndarray, list[int], Dict[str, Any]],
    times: Union[np.ndarray, list[float], Dict[str, Any]],
    fixed_time_horizons: list[float],
) -> tuple[dict[str, pl.DataFrame], list[float]]:
    """Validate public outcome-only report inputs without coercing outcome labels."""
    horizons = np.asarray(fixed_time_horizons)
    if (
        horizons.ndim != 1
        or not horizons.size
        or not np.issubdtype(horizons.dtype, np.number)
        or np.iscomplexobj(horizons)
        or not np.all(np.isfinite(horizons))
        or np.any(horizons < 0)
    ):
        raise ValueError("fixed_time_horizons must be finite nonnegative numbers.")
    if isinstance(reals, dict) or isinstance(times, dict):
        if not isinstance(reals, dict) or not isinstance(times, dict):
            raise ValueError(
                "reals and times must both be dictionaries with matching keys."
            )
        if not reals or list(reals) != list(times):
            raise ValueError(
                "reals and times must have matching nonempty keys and key order."
            )
        pairs = [(name, reals[name], times[name]) for name in reals]
    else:
        pairs = [("__shared_population__", reals, times)]
    populations = {}
    for name, outcomes, followup in pairs:
        if not isinstance(name, str) or not name:
            raise ValueError("Population keys must be nonempty strings.")
        r, t = np.asarray(outcomes), np.asarray(followup)
        if r.ndim != 1 or t.ndim != 1 or not r.size or len(r) != len(t):
            raise ValueError(
                "reals and times must be nonempty 1D arrays of equal length."
            )
        if not np.issubdtype(r.dtype, np.number) or not np.all(np.isin(r, [0, 1, 2])):
            raise ValueError("reals must contain numeric outcome labels 0, 1, or 2.")
        if (
            not np.issubdtype(t.dtype, np.number)
            or np.iscomplexobj(t)
            or not np.all(np.isfinite(t))
            or np.any(t < 0)
        ):
            raise ValueError("times must contain finite nonnegative numbers.")
        if np.iscomplexobj(r):
            raise ValueError("reals must contain numeric outcome labels 0, 1, or 2.")
        _validate_outcome_event_times(r, t)
        populations[name] = pl.DataFrame(
            {"id": np.arange(1, len(r) + 1), "reals": r, "times": t}
        )
    return populations, sorted({0.0, *horizons.astype(float).tolist()})


def _reals_report_note_html(heuristics: bool) -> str:
    if heuristics:
        text = (
            "Outcome estimates reflect the selected treatment of censoring and competing events. "
            "Exclusions define a retained population separately at each horizon; exclusion "
            "percentages use the original population size. When exclusions are selected, "
            "estimates describe that retained population. Empty retained populations have "
            "unavailable estimates, not zero probabilities. Beyond observed follow-up support, "
            "displayed values retain the estimator's last plateau and do not establish "
            "subsequent outcomes. Censoring-adjusted estimates rely on the relevant "
            "independent-censoring assumptions."
        )
    else:
        text = (
            "Outcome Distribution shows raw observed outcome status over time. Censored "
            "observations are displayed as their own observed status; no Aalen-Johansen, "
            "IPCW, or other censoring adjustment is applied."
        )
    return (
        '<details class="rtichoke-cheat-sheet"><summary>Outcome Distribution Note</summary>'
        f'<div class="rtichoke-cheat-sheet__content"><p>{text}</p></div></details>'
    )


# Retain the previous internal import path for existing consumers and tests.
_create_reals_summary_report_times = create_reals_summary_report_times


def create_summary_report(
    probs: Dict[str, np.ndarray],
    reals: Union[np.ndarray, Dict[str, np.ndarray]],
    url_api: str = "http://localhost:4242/",
    *,
    renderer: SummaryReportRenderer = "r",
    output_file: str | Path = "summary_report.html",
) -> Path | None:
    """Create an rtichoke model-performance summary report.

    The default ``renderer="r"`` preserves the historical public behavior and
    delegates to the R rtichoke backend at ``url_api``. ``renderer="browser"``
    is an explicit opt-in path that uses Python's existing production
    calculations, canonical standalone component builders, canonical ReportSpec
    assembly, and the vendored ``rtichoke_viz`` ``renderReport()`` composer.
    For ``renderer="browser"``, the static browser Summary Report contains six
    top-level sections: Prevalence, Prediction Distribution, Calibration,
    Discrimination, Utility, and Performance Table.

    Parameters
    ----------
    probs : Dict[str, np.ndarray]
        A dictionary mapping model or population names to predicted probabilities.
    reals : Union[np.ndarray, Dict[str, np.ndarray]]
        The true binary outcome labels.
    url_api : str, optional
        The API endpoint URL of the historical R rtichoke backend. Used only by
        ``renderer="r"``. Defaults to ``"http://localhost:4242/"``.
    renderer : {"r", "browser"}, optional
        Summary-report backend. Defaults to ``"r"`` for backward compatibility.
    output_file : str or pathlib.Path, optional
        HTML destination for ``renderer="browser"``. Defaults to
        ``"summary_report.html"``.

    Returns
    -------
    pathlib.Path or None
        The generated HTML path for ``renderer="browser"``; ``None`` for the
        historical R backend.
    """
    if renderer == "browser":
        return _create_browser_summary_report(probs, reals, output_file=output_file)
    if renderer != "r":
        raise ValueError("renderer must be either 'r' or 'browser'")

    rtichoke_response = send_requests_to_rtichoke_r(
        dictionary_to_send={"probs": probs, "reals": reals},
        url_api=url_api,
        endpoint="create_summary_report",
    )
    print(rtichoke_response.json()[0].keys())
    return None


def _create_browser_summary_report(
    probs: Dict[str, np.ndarray],
    reals: Union[np.ndarray, Dict[str, np.ndarray]],
    *,
    output_file: str | Path,
) -> Path:
    """Build the canonical static ReportSpec v1.1 browser summary report."""
    by = 0.01
    metadata = _build_evaluation_metadata(probs, reals, np.array([]))

    # Stratified by probability threshold
    perf_data_thresh = prepare_performance_data(
        probs, reals, stratified_by=("probability_threshold",), by=by
    )
    # Stratified by PPCR
    perf_data_ppcr = prepare_performance_data(
        probs, reals, stratified_by=("ppcr",), by=by
    )

    threshold_distribution_data = _prepare_probs_distribution_data(
        probs=probs,
        reals=reals,
        by=by,
        stratified_by=("probability_threshold",),
    )
    ppcr_distribution_data = _prepare_probs_distribution_data(
        probs=probs,
        reals=reals,
        by=by,
        stratified_by=("ppcr",),
    )

    threshold_prediction_distribution = _prediction_distribution_v2_spec(
        distribution_data=threshold_distribution_data,
        performance_data=perf_data_thresh,
        evaluation_metadata=metadata,
        stratified_by=("probability_threshold",),
    )
    ppcr_prediction_distribution = _prediction_distribution_v2_spec(
        distribution_data=ppcr_distribution_data,
        performance_data=perf_data_ppcr,
        evaluation_metadata=metadata,
        stratified_by=("ppcr",),
    )

    calibration_curve_list = _create_calibration_curve_list(probs, reals)

    # Specs
    prev_spec = _prevalence_summary_metrics_spec(perf_data_thresh, metadata)
    auroc_spec = _auroc_summary_metrics_spec(probs, reals, metadata)

    calib_smooth_spec = _calibration_v2_spec_from_curve_list(
        calibration_curve_list, metadata, calibration_type="smooth"
    )
    calib_discrete_spec = _calibration_v2_spec_from_curve_list(
        calibration_curve_list, metadata, calibration_type="discrete"
    )

    roc_thresh_spec = _roc_v2_spec_from_performance_data(
        perf_data_thresh, metadata, operating_point_dimension="probability_threshold"
    )
    pr_thresh_spec = _precision_recall_v2_spec_from_performance_data(
        perf_data_thresh, metadata, operating_point_dimension="probability_threshold"
    )
    gains_thresh_spec = _gains_v2_spec_from_performance_data(
        perf_data_thresh, metadata, operating_point_dimension="probability_threshold"
    )
    lift_thresh_spec = _lift_v2_spec_from_performance_data(
        perf_data_thresh, metadata, operating_point_dimension="probability_threshold"
    )

    roc_ppcr_spec = _roc_v2_spec_from_performance_data(
        perf_data_ppcr, metadata, operating_point_dimension="ppcr"
    )
    pr_ppcr_spec = _precision_recall_v2_spec_from_performance_data(
        perf_data_ppcr, metadata, operating_point_dimension="ppcr"
    )
    gains_ppcr_spec = _gains_v2_spec_from_performance_data(
        perf_data_ppcr, metadata, operating_point_dimension="ppcr"
    )
    lift_ppcr_spec = _lift_v2_spec_from_performance_data(
        perf_data_ppcr, metadata, operating_point_dimension="ppcr"
    )

    decision_curve_spec = _decision_curve_v2_spec_from_performance_data(
        perf_data_thresh, metadata, operating_point_dimension="probability_threshold"
    )
    interventions_avoided_spec = _interventions_avoided_v2_spec_from_performance_data(
        perf_data_thresh, metadata, operating_point_dimension="probability_threshold"
    )

    table_thresh_spec = _performance_table_spec_from_performance_data(
        perf_data_thresh, metadata
    )
    table_ppcr_spec = _performance_table_spec_from_performance_data(
        perf_data_ppcr, metadata
    )

    sections = [
        {
            "id": "prevalence",
            "title": "Prevalence",
            "components": [
                {
                    "id": "prevalence-summary",
                    "title": "Prevalence summary",
                    "spec": prev_spec,
                }
            ],
        },
        {
            "id": "prediction-distribution",
            "title": "Prediction Distribution",
            "groups": [
                {
                    "id": "prediction-distribution-probability-threshold",
                    "title": "By Probability Threshold",
                    "components": [
                        {
                            "id": "prediction-distribution",
                            "title": "Prediction Distribution",
                            "spec": threshold_prediction_distribution,
                        }
                    ],
                },
                {
                    "id": "prediction-distribution-ppcr",
                    "title": "By Predicted Positives Condition Rate (PPCR)",
                    "components": [
                        {
                            "id": "prediction-distribution-2",
                            "title": "Prediction Distribution",
                            "spec": ppcr_prediction_distribution,
                        }
                    ],
                },
            ],
        },
        {
            "id": "calibration",
            "title": "Calibration",
            "components": [
                {
                    "id": "calibration-smooth",
                    "title": "Smooth",
                    "spec": calib_smooth_spec,
                },
                {
                    "id": "calibration",
                    "title": "Discrete",
                    "spec": calib_discrete_spec,
                },
            ],
        },
        {
            "id": "discrimination",
            "title": "Discrimination",
            "components": [
                {
                    "id": "auroc",
                    "title": "AUROC",
                    "spec": auroc_spec,
                }
            ],
            "groups": [
                {
                    "id": "discrimination-probability-threshold",
                    "title": "By Probability Threshold",
                    "components": [
                        {"id": "roc", "title": "ROC", "spec": roc_thresh_spec},
                        {"id": "lift", "title": "Lift", "spec": lift_thresh_spec},
                        {
                            "id": "precision-recall",
                            "title": "Precision-Recall",
                            "spec": pr_thresh_spec,
                        },
                        {
                            "id": "gains",
                            "title": "Gains",
                            "spec": gains_thresh_spec,
                        },
                    ],
                },
                {
                    "id": "discrimination-ppcr",
                    "title": "By Predicted Positives Condition Rate (PPCR)",
                    "components": [
                        {"id": "roc-2", "title": "ROC", "spec": roc_ppcr_spec},
                        {"id": "lift-2", "title": "Lift", "spec": lift_ppcr_spec},
                        {
                            "id": "precision-recall-2",
                            "title": "Precision-Recall",
                            "spec": pr_ppcr_spec,
                        },
                        {
                            "id": "gains-2",
                            "title": "Gains",
                            "spec": gains_ppcr_spec,
                        },
                    ],
                },
            ],
        },
        {
            "id": "utility",
            "title": "Utility",
            "components": [
                {
                    "id": "decision-curve",
                    "title": "Decision Curve",
                    "spec": decision_curve_spec,
                },
                {
                    "id": "interventions-avoided",
                    "title": "Interventions Avoided",
                    "spec": interventions_avoided_spec,
                },
            ],
        },
        {
            "id": "performance-table",
            "title": "Performance Table",
            "groups": [
                {
                    "id": "performance-table-probability-threshold",
                    "title": "By Probability Threshold",
                    "components": [
                        {
                            "id": "performance-table",
                            "title": "Performance Table",
                            "spec": table_thresh_spec,
                        }
                    ],
                },
                {
                    "id": "performance-table-ppcr",
                    "title": "By Predicted Positives Condition Rate (PPCR)",
                    "components": [
                        {
                            "id": "performance-table-2",
                            "title": "Performance Table",
                            "spec": table_ppcr_spec,
                        }
                    ],
                },
            ],
        },
    ]

    report = _build_report_spec_v11(sections, title="Summary Report")
    return RtichokeBrowserReport(
        cast(dict[str, Any], report), include_cheat_sheet=True
    ).write_html(output_file)


def render_summary_report():
    """Render the historical rtichoke Summary Report using Quarto.

    This function is unchanged by the canonical browser-report opt-in path. It
    renders ``aj_estimate_summary_report.qmd`` to ``summary_report.html`` using
    the local Quarto executable.
    """
    template_path = "aj_estimate_summary_report.qmd"
    output_path = "summary_report.html"

    command = [
        "quarto",
        "render",
        template_path,
        "--to",
        "html",
        "--output",
        output_path,
    ]
    subprocess.run(command, check=True)


def create_data_for_summary_report(probs, reals, times, fixed_time_horizons):
    stratified_by = ["probability_threshold", "ppcr"]
    by = 0.1

    list_data_to_adjust_polars = _create_list_data_to_adjust(
        probs, reals, times, stratified_by=stratified_by, by=by, times_dict={}
    )

    return list_data_to_adjust_polars
