"""Internal builders for canonical ``rtichoke_viz`` v2 specifications.

These helpers are deliberately not wired into production rendering yet. They
translate already-computed performance data plus semantic evaluation metadata
into the canonical visualization contract.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import polars as pl

from rtichoke.performance_data.performance_data import prepare_performance_data
from rtichoke.performance_data.probs_distribution import (
    _prepare_probs_distribution_data,
)
from rtichoke.processing.evaluation_semantics import (
    _EvaluationMetadata,
    _build_evaluation_metadata,
)

_REQUIRED_ROC_COLUMNS = {
    "reference_group",
    "chosen_cutoff",
    "sensitivity",
    "specificity",
}
_REQUIRED_ROC_TIMES_COLUMNS = {
    "reference_group",
    "chosen_cutoff",
    "sensitivity",
    "specificity",
    "false_positive_rate",
}
_REQUIRED_PRECISION_RECALL_COLUMNS = {
    "reference_group",
    "chosen_cutoff",
    "sensitivity",
    "ppv",
    "real_positives",
    "n",
}
_REQUIRED_GAINS_COLUMNS = {
    "reference_group",
    "chosen_cutoff",
    "sensitivity",
    "ppcr",
    "real_positives",
    "n",
}
_REQUIRED_LIFT_COLUMNS = {
    "reference_group",
    "chosen_cutoff",
    "lift",
    "ppcr",
    "real_positives",
    "n",
}


def _to_json_number(value: Any) -> float | None:
    """Convert numpy/python scalars to float or None for invalid/non-finite numbers."""
    if value is None:
        return None
    try:
        val = float(value)
    except (ValueError, TypeError):
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return val


def _to_json_int(value: Any) -> int | None:
    """Convert numpy/python scalars to int or None for invalid/non-finite numbers."""
    if value is None:
        return None
    try:
        val = float(value)
    except (ValueError, TypeError):
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return int(val)


def _validate_stratified_by(stratified_by: Any) -> tuple[str, ...]:
    if isinstance(stratified_by, str):
        raise ValueError(
            f"`stratified_by` must be a sequence of strings (e.g. ({stratified_by!r},)), got plain string {stratified_by!r}."
        )

    if not isinstance(stratified_by, (list, tuple)):
        try:
            strat_tuple = tuple(stratified_by)
        except TypeError as err:
            raise ValueError("`stratified_by` must be a sequence of strings.") from err
    else:
        strat_tuple = tuple(stratified_by)

    if len(strat_tuple) != 1:
        raise ValueError(
            f"`stratified_by` must contain exactly one element, got {len(strat_tuple)} elements: {strat_tuple!r}."
        )

    dimension = strat_tuple[0]
    if dimension not in ("probability_threshold", "ppcr"):
        raise ValueError(
            f"Unsupported stratification key {dimension!r}. Must be 'probability_threshold' or 'ppcr'."
        )

    return strat_tuple


def _prediction_distribution_v2_spec(
    distribution_data: Any,
    performance_data: pl.DataFrame,
    evaluation_metadata: Mapping[str, _EvaluationMetadata],
    stratified_by: tuple[str, ...] = ("probability_threshold",),
) -> dict[str, object]:
    """Map pre-computed distribution and performance data to canonical PredictionDistributionSpec."""
    strat_tuple = _validate_stratified_by(stratified_by)
    evaluation_keys = list(evaluation_metadata.keys())
    evaluation_ids = {
        group: f"evaluation-{index}"
        for index, group in enumerate(evaluation_keys, start=1)
    }

    evaluations: list[dict[str, object]] = []
    for group in evaluation_keys:
        metadata = evaluation_metadata[group]
        evaluation: dict[str, object] = {
            "id": evaluation_ids[group],
            "population": metadata.population,
        }
        if metadata.model is not None:
            evaluation["model"] = metadata.model
        evaluations.append(evaluation)

    # Convert Bins
    bins_data: list[dict[str, object]] = []
    for row in distribution_data["bins"].iter_rows(named=True):
        group = str(row["evaluation"])
        if group not in evaluation_ids:
            raise ValueError(f"Unknown reference group in bins: {group!r}")
        bins_data.append(
            {
                "evaluationId": evaluation_ids[group],
                "lower": float(row["lower"]),
                "upper": float(row["upper"]),
                "includeLower": bool(row["include_lower"]),
                "includeUpper": bool(row["include_upper"]),
                "nPositive": int(row["n_positive"]),
                "nNegative": int(row["n_negative"]),
            }
        )

    # Convert Rank Bins
    rank_bins_data: list[dict[str, object]] = []
    for row in distribution_data["rank_bins"].iter_rows(named=True):
        group = str(row["evaluation"])
        if group not in evaluation_ids:
            raise ValueError(f"Unknown reference group in rank bins: {group!r}")
        rank_bins_data.append(
            {
                "evaluationId": evaluation_ids[group],
                "rankLower": float(row["rank_lower"]),
                "rankUpper": float(row["rank_upper"]),
                "positiveMass": int(row["n_positive"]),
                "negativeMass": int(row["n_negative"]),
            }
        )

    # Convert Operating Points and Join Performance Metrics
    operating_points_data: list[dict[str, object]] = []
    dimension = strat_tuple[0]

    for row in distribution_data["operating_points"].iter_rows(named=True):
        group = str(row["evaluation"])
        if group not in evaluation_ids:
            raise ValueError(f"Unknown reference group in operating points: {group!r}")

        req_val = float(row["value"])
        if not math.isfinite(req_val):
            raise ValueError(f"Non-finite operating point value: {req_val}")

        # Exact join to performance row
        if dimension == "probability_threshold":
            matches = performance_data.filter(
                (pl.col("reference_group") == group)
                & (pl.col("stratified_by") == "probability_threshold")
                & (pl.col("chosen_cutoff") == req_val)
            )
        elif dimension == "ppcr":
            matches = performance_data.filter(
                (pl.col("reference_group") == group)
                & (pl.col("stratified_by") == "ppcr")
                & (pl.col("ppcr") == req_val)
            )
        else:
            raise ValueError(f"Unexpected dimension: {dimension!r}")

        if len(matches) == 0:
            raise ValueError(
                f"Missing performance row for evaluation {group!r}, dimension {dimension!r}, value {req_val}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"Duplicate performance match for evaluation {group!r}, dimension {dimension!r}, value {req_val}"
            )

        perf_row = matches.to_dicts()[0]

        canonical_metrics = [
            {
                "metricId": "true_positives",
                "estimate": _to_json_int(perf_row.get("true_positives")),
            },
            {
                "metricId": "true_negatives",
                "estimate": _to_json_int(perf_row.get("true_negatives")),
            },
            {
                "metricId": "false_positives",
                "estimate": _to_json_int(perf_row.get("false_positives")),
            },
            {
                "metricId": "false_negatives",
                "estimate": _to_json_int(perf_row.get("false_negatives")),
            },
            {
                "metricId": "sensitivity",
                "estimate": _to_json_number(perf_row.get("sensitivity")),
            },
            {
                "metricId": "specificity",
                "estimate": _to_json_number(perf_row.get("specificity")),
            },
            {"metricId": "ppv", "estimate": _to_json_number(perf_row.get("ppv"))},
            {"metricId": "npv", "estimate": _to_json_number(perf_row.get("npv"))},
            {"metricId": "lift", "estimate": _to_json_number(perf_row.get("lift"))},
        ]

        operating_points_data.append(
            {
                "evaluationId": evaluation_ids[group],
                "type": dimension,
                "value": req_val,
                "cutoff": float(row["cutoff"]),
                "realizedPpcr": float(row["realized_ppcr"]),
                "performance": canonical_metrics,
            }
        )

    # Validate evaluation coverage
    covered_op_evals = {op["evaluationId"] for op in operating_points_data}
    all_eval_ids = set(evaluation_ids.values())
    if covered_op_evals != all_eval_ids:
        raise ValueError("Incomplete evaluation coverage in operating points.")

    return {
        "schemaVersion": "2.0",
        "type": "prediction_distribution",
        "evaluations": evaluations,
        "operatingPoint": {"dimension": dimension},
        "bins": bins_data,
        "rankBins": rank_bins_data,
        "operatingPoints": operating_points_data,
    }


def _prediction_distribution_v2_spec_from_performance_data(
    probs: dict[str, Any],
    reals: Any,
    by: float = 0.01,
    stratified_by: tuple[str, ...] = ("probability_threshold",),
) -> dict[str, object]:
    """Build exact PredictionDistributionSpec from raw inputs."""
    strat_tuple = _validate_stratified_by(stratified_by)
    dummy_times = pl.Series(dtype=pl.Float64).to_numpy()
    evaluation_metadata = _build_evaluation_metadata(probs, reals, dummy_times)

    distribution_data = _prepare_probs_distribution_data(
        probs=probs,
        reals=reals,
        stratified_by=strat_tuple,
        by=by,
    )

    performance_data = prepare_performance_data(
        probs=probs,
        reals=reals,
        stratified_by=strat_tuple,
        by=by,
    )

    return _prediction_distribution_v2_spec(
        distribution_data=distribution_data,
        performance_data=performance_data,
        evaluation_metadata=evaluation_metadata,
        stratified_by=strat_tuple,
    )


def _add_operating_point_to_spec(
    spec: dict[str, object], operating_point_dimension: str | None
) -> None:
    if operating_point_dimension is not None:
        if operating_point_dimension not in {"probability_threshold", "ppcr"}:
            raise ValueError(
                f"Invalid operating_point_dimension: {operating_point_dimension!r}. "
                "Must be 'probability_threshold' or 'ppcr'."
            )
        spec["operatingPoint"] = {"dimension": operating_point_dimension}


def _roc_v2_spec_from_performance_data(
    performance_data: pl.DataFrame,
    evaluation_metadata: Mapping[str, _EvaluationMetadata],
    *,
    operating_point_dimension: str | None = "probability_threshold",
) -> dict[str, object]:
    """Build a canonical ROC-v2 spec without recalculating statistics."""
    return _curve_v2_spec_from_performance_data(
        performance_data,
        evaluation_metadata,
        chart_type="roc",
        operating_point_dimension=operating_point_dimension,
    )


def _roc_times_v2_spec_from_performance_data(
    performance_data: pl.DataFrame,
    evaluation_metadata: Mapping[str, _EvaluationMetadata],
    *,
    operating_point_dimension: str | None = "probability_threshold",
) -> dict[str, object]:
    """Build canonical time-dependent ROC from calculated production data."""
    required = _REQUIRED_ROC_TIMES_COLUMNS | {
        "fixed_time_horizon",
        "censoring_heuristic",
        "competing_heuristic",
    }
    missing = required.difference(performance_data.columns)
    if missing:
        raise ValueError(
            "Time-dependent ROC performance data is missing columns: "
            + ", ".join(sorted(missing))
        )

    finite_rows = performance_data.filter(
        pl.col("chosen_cutoff").is_finite()
        & pl.col("sensitivity").is_finite()
        & pl.col("specificity").is_finite()
        & pl.col("false_positive_rate").is_finite()
    )

    selected_cols = [
        "reference_group",
        "fixed_time_horizon",
        "censoring_heuristic",
        "competing_heuristic",
        "chosen_cutoff",
        "sensitivity",
        "specificity",
        "false_positive_rate",
    ]
    if "ppcr" in finite_rows.columns:
        selected_cols.append("ppcr")

    rows = finite_rows.select(*selected_cols).to_dicts()
    row_groups = {str(row["reference_group"]) for row in rows}
    missing_metadata = row_groups.difference(evaluation_metadata)
    if missing_metadata:
        raise ValueError(
            "Time-dependent ROC rows are missing evaluation metadata: "
            + ", ".join(sorted(missing_metadata))
        )

    ordered_groups = [group for group in evaluation_metadata if group in row_groups]
    evaluation_ids = {
        group: f"evaluation-{index}"
        for index, group in enumerate(ordered_groups, start=1)
    }
    evaluations = []
    for group in ordered_groups:
        metadata = evaluation_metadata[group]
        evaluation: dict[str, object] = {
            "id": evaluation_ids[group],
            "population": metadata.population,
        }
        if metadata.model is not None:
            evaluation["model"] = metadata.model
        evaluations.append(evaluation)

    series_keys = list(
        dict.fromkeys(
            (
                str(row["reference_group"]),
                float(row["fixed_time_horizon"]),
                str(row["censoring_heuristic"]),
                str(row["competing_heuristic"]),
            )
            for row in rows
        )
    )
    series_ids = {
        key: f"series-{index}" for index, key in enumerate(series_keys, start=1)
    }
    series = []
    for key in series_keys:
        group, horizon, _, _ = key
        metadata = evaluation_metadata[group]
        display_value = metadata.model or metadata.population
        series.append(
            {
                "id": series_ids[key],
                "evaluationId": evaluation_ids[group],
                "horizon": horizon,
                "display": {
                    "label": display_value,
                    "group": display_value,
                    "role": "model" if metadata.model is not None else "population",
                },
            }
        )

    data = []
    for row in rows:
        key = (
            str(row["reference_group"]),
            float(row["fixed_time_horizon"]),
            str(row["censoring_heuristic"]),
            str(row["competing_heuristic"]),
        )
        datum = {
            "seriesId": series_ids[key],
            "cutoff": row["chosen_cutoff"],
            "sensitivity": row["sensitivity"],
            "specificity": row["specificity"],
            "false_positive_rate": row["false_positive_rate"],
        }
        if "ppcr" in row:
            datum["ppcr"] = row["ppcr"]
        data.append(datum)

    spec = {
        "schemaVersion": "2.0",
        "type": "roc",
        "evaluations": evaluations,
        "series": series,
        "data": data,
        "x": "false_positive_rate",
        "y": "sensitivity",
        "xAxis": {"label": "False Positive Rate", "domain": [0, 1]},
        "yAxis": {"label": "Sensitivity", "domain": [0, 1]},
        "references": [{"type": "identity", "scope": "global"}],
    }
    _add_operating_point_to_spec(spec, operating_point_dimension)
    return spec


def _precision_recall_v2_spec_from_performance_data(
    performance_data: pl.DataFrame,
    evaluation_metadata: Mapping[str, _EvaluationMetadata],
    *,
    operating_point_dimension: str | None = "probability_threshold",
) -> dict[str, object]:
    """Build canonical static Precision-Recall from production quantities."""
    finite_rows = performance_data.filter(
        pl.col("chosen_cutoff").is_finite()
        & pl.col("sensitivity").is_finite()
        & pl.col("ppv").is_finite()
    )
    spec = _curve_v2_spec_from_performance_data(
        finite_rows,
        evaluation_metadata,
        chart_type="precision_recall",
        operating_point_dimension=operating_point_dimension,
    )
    prevalence = _gains_population_prevalence(performance_data, evaluation_metadata)
    populations = list(
        dict.fromkeys(metadata.population for metadata in evaluation_metadata.values())
    )
    spec["references"] = [
        {
            "type": "horizontal",
            "scope": "population",
            "population": population,
            "value": prevalence[population],
            "label": "Prevalence",
        }
        for population in populations
    ]
    return spec


def _precision_recall_times_v2_spec_from_performance_data(
    performance_data: pl.DataFrame,
    evaluation_metadata: Mapping[str, _EvaluationMetadata],
    *,
    operating_point_dimension: str | None = "probability_threshold",
) -> dict[str, object]:
    """Build canonical time-dependent precision-recall from calculated production data."""
    required = _REQUIRED_PRECISION_RECALL_COLUMNS | {
        "fixed_time_horizon",
        "censoring_heuristic",
        "competing_heuristic",
    }
    missing = required.difference(performance_data.columns)
    if missing:
        raise ValueError(
            "Time-dependent precision-recall performance data is missing columns: "
            + ", ".join(sorted(missing))
        )

    finite_rows = performance_data.filter(
        pl.col("chosen_cutoff").is_finite()
        & pl.col("sensitivity").is_finite()
        & pl.col("ppv").is_finite()
    )

    selected_cols = [
        "reference_group",
        "fixed_time_horizon",
        "censoring_heuristic",
        "competing_heuristic",
        "chosen_cutoff",
        "sensitivity",
        "ppv",
    ]
    if "ppcr" in finite_rows.columns:
        selected_cols.append("ppcr")

    rows = finite_rows.select(*selected_cols).to_dicts()
    row_groups = {str(row["reference_group"]) for row in rows}
    missing_metadata = row_groups.difference(evaluation_metadata)
    if missing_metadata:
        raise ValueError(
            "Time-dependent precision-recall rows are missing evaluation metadata: "
            + ", ".join(sorted(missing_metadata))
        )

    ordered_groups = [group for group in evaluation_metadata if group in row_groups]
    evaluation_ids = {
        group: f"evaluation-{index}"
        for index, group in enumerate(ordered_groups, start=1)
    }
    evaluations = []
    for group in ordered_groups:
        metadata = evaluation_metadata[group]
        evaluation: dict[str, object] = {
            "id": evaluation_ids[group],
            "population": metadata.population,
        }
        if metadata.model is not None:
            evaluation["model"] = metadata.model
        evaluations.append(evaluation)

    series_keys = list(
        dict.fromkeys(
            (
                str(row["reference_group"]),
                float(row["fixed_time_horizon"]),
                str(row["censoring_heuristic"]),
                str(row["competing_heuristic"]),
            )
            for row in rows
        )
    )
    series_ids = {
        key: f"series-{index}" for index, key in enumerate(series_keys, start=1)
    }
    series = []
    for key in series_keys:
        group, horizon, _, _ = key
        metadata = evaluation_metadata[group]
        display_value = metadata.model or metadata.population
        series.append(
            {
                "id": series_ids[key],
                "evaluationId": evaluation_ids[group],
                "horizon": horizon,
                "display": {
                    "label": display_value,
                    "group": display_value,
                    "role": "model" if metadata.model is not None else "population",
                },
            }
        )

    data = []
    for row in rows:
        key = (
            str(row["reference_group"]),
            float(row["fixed_time_horizon"]),
            str(row["censoring_heuristic"]),
            str(row["competing_heuristic"]),
        )
        ppv = row["ppv"]
        # AJ-based counts can place mathematically perfect precision a few ULPs
        # above 1, which the browser spec rejects. Leave other values untouched.
        if 1.0 < ppv <= 1.0 + 8 * math.ulp(1.0):
            ppv = 1.0
        datum = {
            "seriesId": series_ids[key],
            "cutoff": row["chosen_cutoff"],
            "sensitivity": row["sensitivity"],
            "ppv": ppv,
        }
        if "ppcr" in row:
            datum["ppcr"] = row["ppcr"]
        data.append(datum)

    risks = _gains_population_horizon_risk(performance_data, evaluation_metadata)
    references = []
    for (population, horizon), risk in risks.items():
        references.append(
            {
                "type": "horizontal",
                "scope": "population_horizon",
                "population": population,
                "horizon": horizon,
                "value": risk,
                "label": "Prevalence",
            }
        )

    spec = {
        "schemaVersion": "2.0",
        "type": "precision_recall",
        "evaluations": evaluations,
        "series": series,
        "data": data,
        "x": "sensitivity",
        "y": "ppv",
        "xAxis": {"label": "Sensitivity", "domain": [0, 1]},
        "yAxis": {"label": "Positive Predictive Value", "domain": [0, 1]},
        "references": references,
    }
    _add_operating_point_to_spec(spec, operating_point_dimension)
    return spec


def _gains_v2_spec_from_performance_data(
    performance_data: pl.DataFrame,
    evaluation_metadata: Mapping[str, _EvaluationMetadata],
    *,
    operating_point_dimension: str | None = "probability_threshold",
) -> dict[str, object]:
    """Build a canonical gains-v2 spec from production performance quantities."""
    spec = _curve_v2_spec_from_performance_data(
        performance_data,
        evaluation_metadata,
        chart_type="gains",
        operating_point_dimension=operating_point_dimension,
    )
    prevalence = _gains_population_prevalence(performance_data, evaluation_metadata)

    populations = list(
        dict.fromkeys(metadata.population for metadata in evaluation_metadata.values())
    )
    spec["references"] = [
        {"type": "identity", "scope": "global", "label": "Random"},
        *[
            {
                "type": "path",
                "scope": "population",
                "population": population,
                "label": "Perfect Model",
                "points": [
                    {"x": 0, "y": 0},
                    {"x": prevalence[population], "y": 1},
                    {"x": 1, "y": 1},
                ],
            }
            for population in populations
        ],
    ]
    return spec


def _lift_v2_spec_from_performance_data(
    performance_data: pl.DataFrame,
    evaluation_metadata: Mapping[str, _EvaluationMetadata],
    *,
    operating_point_dimension: str | None = "probability_threshold",
) -> dict[str, object]:
    """Build a canonical lift-v2 spec from production performance quantities."""
    finite_rows = performance_data.filter(
        pl.col("chosen_cutoff").is_finite()
        & pl.col("ppcr").is_finite()
        & pl.col("lift").is_finite()
    )
    spec = _curve_v2_spec_from_performance_data(
        finite_rows,
        evaluation_metadata,
        chart_type="lift",
        operating_point_dimension=operating_point_dimension,
    )
    prevalence = _gains_population_prevalence(performance_data, evaluation_metadata)

    populations = list(
        dict.fromkeys(metadata.population for metadata in evaluation_metadata.values())
    )
    references: list[dict[str, object]] = [
        {"type": "horizontal", "value": 1.0, "scope": "global", "label": "Random"}
    ]
    perfect_heights: list[float] = []
    for population in populations:
        p = prevalence[population]
        if p > 0:
            perfect_height = 1.0 / p
            perfect_heights.append(perfect_height)
            references.append(
                {
                    "type": "path",
                    "scope": "population",
                    "population": population,
                    "label": "Perfect Model",
                    "points": [
                        {"x": 0.0, "y": perfect_height},
                        {"x": p, "y": perfect_height},
                        {"x": 1.0, "y": 1.0},
                    ],
                }
            )
    spec["yAxis"] = {
        "label": "Lift",
        "domain": [0, _lift_y_axis_upper_bound(performance_data, perfect_heights)],
    }
    spec["references"] = references
    return spec


def _gains_times_v2_spec_from_performance_data(
    performance_data: pl.DataFrame,
    evaluation_metadata: Mapping[str, _EvaluationMetadata],
    *,
    operating_point_dimension: str | None = "probability_threshold",
) -> dict[str, object]:
    """Build canonical time-dependent gains from calculated production data."""
    required = _REQUIRED_GAINS_COLUMNS | {
        "fixed_time_horizon",
        "censoring_heuristic",
        "competing_heuristic",
    }
    missing = required.difference(performance_data.columns)
    if missing:
        raise ValueError(
            "Time-dependent gains performance data is missing columns: "
            + ", ".join(sorted(missing))
        )

    finite_performance_data = performance_data.filter(
        pl.col("chosen_cutoff").is_finite()
        & pl.col("ppcr").is_finite()
        & pl.col("lift").is_finite()
    )
    rows = finite_performance_data.select(
        "reference_group",
        "fixed_time_horizon",
        "censoring_heuristic",
        "competing_heuristic",
        "chosen_cutoff",
        "sensitivity",
        "ppcr",
    ).to_dicts()
    row_groups = {str(row["reference_group"]) for row in rows}
    missing_metadata = row_groups.difference(evaluation_metadata)
    if missing_metadata:
        raise ValueError(
            "Time-dependent gains rows are missing evaluation metadata: "
            + ", ".join(sorted(missing_metadata))
        )

    ordered_groups = [group for group in evaluation_metadata if group in row_groups]
    evaluation_ids = {
        group: f"evaluation-{index}"
        for index, group in enumerate(ordered_groups, start=1)
    }
    evaluations = []
    for group in ordered_groups:
        metadata = evaluation_metadata[group]
        evaluation: dict[str, object] = {
            "id": evaluation_ids[group],
            "population": metadata.population,
        }
        if metadata.model is not None:
            evaluation["model"] = metadata.model
        evaluations.append(evaluation)

    series_keys = list(
        dict.fromkeys(
            (
                str(row["reference_group"]),
                float(row["fixed_time_horizon"]),
                str(row["censoring_heuristic"]),
                str(row["competing_heuristic"]),
            )
            for row in rows
        )
    )
    series_ids = {
        key: f"series-{index}" for index, key in enumerate(series_keys, start=1)
    }
    series = []
    for key in series_keys:
        group, horizon, _, _ = key
        metadata = evaluation_metadata[group]
        display_value = metadata.model or metadata.population
        series.append(
            {
                "id": series_ids[key],
                "evaluationId": evaluation_ids[group],
                "horizon": horizon,
                "display": {
                    "label": display_value,
                    "group": display_value,
                    "role": "model" if metadata.model is not None else "population",
                },
            }
        )

    data = []
    for row in rows:
        key = (
            str(row["reference_group"]),
            float(row["fixed_time_horizon"]),
            str(row["censoring_heuristic"]),
            str(row["competing_heuristic"]),
        )
        data.append(
            {
                "seriesId": series_ids[key],
                "cutoff": row["chosen_cutoff"],
                "ppcr": row["ppcr"],
                "sensitivity": row["sensitivity"],
            }
        )

    risks = _gains_population_horizon_risk(performance_data, evaluation_metadata)
    references = [{"type": "identity", "scope": "global", "label": "Random"}]
    for (population, horizon), risk in risks.items():
        references.append(
            {
                "type": "path",
                "scope": "population_horizon",
                "population": population,
                "horizon": horizon,
                "label": "Perfect Model",
                "points": [
                    {"x": 0, "y": 0},
                    {"x": risk, "y": 1},
                    {"x": 1, "y": 1},
                ],
            }
        )

    spec = {
        "schemaVersion": "2.0",
        "type": "gains",
        "evaluations": evaluations,
        "series": series,
        "data": data,
        "x": "ppcr",
        "y": "sensitivity",
        "xAxis": {"label": "Predicted Positives (Rate)", "domain": [0, 1]},
        "yAxis": {"label": "Sensitivity", "domain": [0, 1]},
        "references": references,
    }
    _add_operating_point_to_spec(spec, operating_point_dimension)
    return spec


def _lift_times_v2_spec_from_performance_data(
    performance_data: pl.DataFrame,
    evaluation_metadata: Mapping[str, _EvaluationMetadata],
    *,
    operating_point_dimension: str | None = "probability_threshold",
) -> dict[str, object]:
    """Build canonical time-dependent lift from calculated production data."""
    required = _REQUIRED_LIFT_COLUMNS | {
        "fixed_time_horizon",
        "censoring_heuristic",
        "competing_heuristic",
    }
    missing = required.difference(performance_data.columns)
    if missing:
        raise ValueError(
            "Time-dependent lift performance data is missing columns: "
            + ", ".join(sorted(missing))
        )

    finite_performance_data = performance_data.filter(
        pl.col("chosen_cutoff").is_finite()
        & pl.col("ppcr").is_finite()
        & pl.col("lift").is_finite()
    )
    rows = finite_performance_data.select(
        "reference_group",
        "fixed_time_horizon",
        "censoring_heuristic",
        "competing_heuristic",
        "chosen_cutoff",
        "lift",
        "ppcr",
    ).to_dicts()
    row_groups = {str(row["reference_group"]) for row in rows}
    missing_metadata = row_groups.difference(evaluation_metadata)
    if missing_metadata:
        raise ValueError(
            "Time-dependent lift rows are missing evaluation metadata: "
            + ", ".join(sorted(missing_metadata))
        )

    ordered_groups = [group for group in evaluation_metadata if group in row_groups]
    evaluation_ids = {
        group: f"evaluation-{index}"
        for index, group in enumerate(ordered_groups, start=1)
    }
    evaluations = []
    for group in ordered_groups:
        metadata = evaluation_metadata[group]
        evaluation: dict[str, object] = {
            "id": evaluation_ids[group],
            "population": metadata.population,
        }
        if metadata.model is not None:
            evaluation["model"] = metadata.model
        evaluations.append(evaluation)

    series_keys = list(
        dict.fromkeys(
            (
                str(row["reference_group"]),
                float(row["fixed_time_horizon"]),
                str(row["censoring_heuristic"]),
                str(row["competing_heuristic"]),
            )
            for row in rows
        )
    )
    series_ids = {
        key: f"series-{index}" for index, key in enumerate(series_keys, start=1)
    }
    series = []
    for key in series_keys:
        group, horizon, _, _ = key
        metadata = evaluation_metadata[group]
        display_value = metadata.model or metadata.population
        series.append(
            {
                "id": series_ids[key],
                "evaluationId": evaluation_ids[group],
                "horizon": horizon,
                "display": {
                    "label": display_value,
                    "group": display_value,
                    "role": "model" if metadata.model is not None else "population",
                },
            }
        )

    data = []
    for row in rows:
        key = (
            str(row["reference_group"]),
            float(row["fixed_time_horizon"]),
            str(row["censoring_heuristic"]),
            str(row["competing_heuristic"]),
        )
        data.append(
            {
                "seriesId": series_ids[key],
                "cutoff": row["chosen_cutoff"],
                "ppcr": row["ppcr"],
                "lift": row["lift"],
            }
        )

    risks = _gains_population_horizon_risk(performance_data, evaluation_metadata)
    references: list[dict[str, object]] = [
        {"type": "horizontal", "value": 1.0, "scope": "global", "label": "Random"}
    ]
    perfect_heights: list[float] = []
    for (population, horizon), risk in risks.items():
        if risk > 0:
            perfect_height = 1.0 / risk
            perfect_heights.append(perfect_height)
            references.append(
                {
                    "type": "path",
                    "scope": "population_horizon",
                    "population": population,
                    "horizon": horizon,
                    "label": "Perfect Model",
                    "points": [
                        {"x": 0.0, "y": perfect_height},
                        {"x": risk, "y": perfect_height},
                        {"x": 1.0, "y": 1.0},
                    ],
                }
            )

    spec = {
        "schemaVersion": "2.0",
        "type": "lift",
        "evaluations": evaluations,
        "series": series,
        "data": data,
        "x": "ppcr",
        "y": "lift",
        "xAxis": {"label": "Predicted Positives (Rate)", "domain": [0, 1]},
        "yAxis": {
            "label": "Lift",
            "domain": [0, _lift_y_axis_upper_bound(performance_data, perfect_heights)],
        },
        "references": references,
    }
    _add_operating_point_to_spec(spec, operating_point_dimension)
    return spec


def _gains_population_horizon_risk(
    performance_data: pl.DataFrame,
    evaluation_metadata: Mapping[str, _EvaluationMetadata],
) -> dict[tuple[str, float], float]:
    """Map calculated cutoff-0 AJ event risk to semantic population/horizon."""
    group_risks = (
        performance_data.filter(pl.col("chosen_cutoff") == 0)
        .select(
            "reference_group",
            "fixed_time_horizon",
            (pl.col("real_positives") / pl.col("n")).alias("event_risk"),
        )
        .unique()
        .to_dicts()
    )
    values: dict[tuple[str, float], set[float]] = {}
    for row in group_risks:
        group = str(row["reference_group"])
        metadata = evaluation_metadata.get(group)
        if metadata is None:
            continue
        key = (metadata.population, float(row["fixed_time_horizon"]))
        values.setdefault(key, set()).add(float(row["event_risk"]))

    populations = list(
        dict.fromkeys(metadata.population for metadata in evaluation_metadata.values())
    )
    horizons = sorted(
        float(value)
        for value in performance_data["fixed_time_horizon"].unique().to_list()
    )
    risks: dict[tuple[str, float], float] = {}
    for key in (
        (population, horizon)
        for horizon in horizons
        for population in populations
        if (population, horizon) in values
    ):
        candidates = values[key]
        if not math.isclose(min(candidates), max(candidates), rel_tol=0, abs_tol=1e-12):
            raise ValueError(
                "Time-dependent gains must have one calculated event risk per "
                f"population and horizon: {key[0]} at {key[1]}"
            )
        risks[key] = min(candidates)
    return risks


def _gains_population_prevalence(
    performance_data: pl.DataFrame,
    evaluation_metadata: Mapping[str, _EvaluationMetadata],
) -> dict[str, float]:
    """Map production event prevalence from compatibility groups to populations."""
    group_prevalence = {
        str(row["reference_group"]): float(row["prevalence"])
        for row in (
            performance_data.select(
                "reference_group",
                (pl.col("real_positives") / pl.col("n")).alias("prevalence"),
            )
            .unique()
            .to_dicts()
        )
    }
    population_values: dict[str, set[float]] = {}
    for group, metadata in evaluation_metadata.items():
        if group not in group_prevalence:
            continue
        population_values.setdefault(metadata.population, set()).add(
            group_prevalence[group]
        )

    prevalence: dict[str, float] = {}
    for population in dict.fromkeys(
        metadata.population for metadata in evaluation_metadata.values()
    ):
        values = population_values.get(population, set())
        if len(values) != 1:
            raise ValueError(
                "Gains performance data must have one prevalence per population: "
                f"{population}"
            )
        prevalence[population] = next(iter(values))
    return prevalence


def _lift_y_axis_upper_bound(
    performance_data: pl.DataFrame,
    perfect_heights: list[float],
) -> float:
    """Return the finite numeric Lift bound implied by existing plot quantities."""
    finite_lifts = performance_data["lift"].filter(performance_data["lift"].is_finite())
    observed_lift = finite_lifts.max() if len(finite_lifts) > 0 else 1.0
    if isinstance(observed_lift, (int, float)):
        observed_lift_val = float(observed_lift)
    else:
        observed_lift_val = 1.0
    return max(1.0, observed_lift_val, *perfect_heights)


def _curve_v2_spec_from_performance_data(
    performance_data: pl.DataFrame,
    evaluation_metadata: Mapping[str, _EvaluationMetadata],
    *,
    chart_type: str,
    operating_point_dimension: str | None = "probability_threshold",
) -> dict[str, object]:
    """Build common canonical curve semantics without recalculating statistics.

    ``reference_group`` is used only to join existing performance rows to the
    semantic metadata established by the high-level production inputs. Stable
    evaluation/series IDs are ordinal over that semantic metadata, so they do
    not encode compatibility grouping names or presentation values.
    """
    if chart_type == "roc":
        required = _REQUIRED_ROC_COLUMNS
        selected = ["reference_group", "chosen_cutoff", "sensitivity", "specificity"]
    elif chart_type == "precision_recall":
        required = _REQUIRED_PRECISION_RECALL_COLUMNS
        selected = ["reference_group", "chosen_cutoff", "sensitivity", "ppv"]
    elif chart_type == "gains":
        required = _REQUIRED_GAINS_COLUMNS
        selected = ["reference_group", "chosen_cutoff", "sensitivity", "ppcr"]
    elif chart_type == "lift":
        required = _REQUIRED_LIFT_COLUMNS
        selected = ["reference_group", "chosen_cutoff", "lift", "ppcr"]
    else:
        raise ValueError(f"Unsupported v2 curve type: {chart_type}")

    missing = required.difference(performance_data.columns)
    if missing:
        missing_columns = ", ".join(sorted(missing))
        raise ValueError(
            f"{chart_type.upper()} performance data is missing columns: {missing_columns}"
        )

    if "ppcr" in performance_data.columns and "ppcr" not in selected:
        selected.append("ppcr")

    rows = performance_data.select(*selected).to_dicts()
    row_groups = {str(row["reference_group"]) for row in rows}
    metadata_groups = set(evaluation_metadata)
    missing_metadata = row_groups.difference(metadata_groups)
    if missing_metadata:
        groups = ", ".join(sorted(missing_metadata))
        raise ValueError(
            f"{chart_type.upper()} performance rows are missing evaluation metadata: "
            f"{groups}"
        )

    ordered_groups = [group for group in evaluation_metadata if group in row_groups]
    evaluation_ids = {
        group: f"evaluation-{index}"
        for index, group in enumerate(ordered_groups, start=1)
    }
    series_ids = {
        group: f"series-{index}" for index, group in enumerate(ordered_groups, start=1)
    }

    evaluations: list[dict[str, object]] = []
    series: list[dict[str, object]] = []
    for group in ordered_groups:
        metadata = evaluation_metadata[group]
        evaluation: dict[str, object] = {
            "id": evaluation_ids[group],
            "population": metadata.population,
        }
        if metadata.model is not None:
            evaluation["model"] = metadata.model
        evaluations.append(evaluation)

        if metadata.model is not None:
            display_value = metadata.model
            display_role = "model"
        else:
            display_value = metadata.population
            display_role = "population"
        series.append(
            {
                "id": series_ids[group],
                "evaluationId": evaluation_ids[group],
                "display": {
                    "label": display_value,
                    "group": display_value,
                    "role": display_role,
                },
            }
        )

    data = []
    for row in rows:
        datum = {
            "seriesId": series_ids[str(row["reference_group"])],
            "cutoff": row["chosen_cutoff"],
        }
        if "ppcr" in row:
            datum["ppcr"] = row["ppcr"]
        if chart_type == "roc":
            datum["sensitivity"] = row["sensitivity"]
            datum["specificity"] = row["specificity"]
        elif chart_type == "precision_recall":
            datum["sensitivity"] = row["sensitivity"]
            datum["ppv"] = row["ppv"]
        elif chart_type == "gains":
            datum["sensitivity"] = row["sensitivity"]
        elif chart_type == "lift":
            datum["lift"] = row["lift"]
        data.append(datum)

    if chart_type == "roc":
        spec = {
            "schemaVersion": "2.0",
            "type": "roc",
            "evaluations": evaluations,
            "series": series,
            "data": data,
            "x": "false_positive_rate",
            "y": "sensitivity",
            "xAxis": {"label": "1 - Specificity", "domain": [0, 1]},
            "yAxis": {"label": "Sensitivity", "domain": [0, 1]},
            "references": [{"type": "identity", "scope": "global"}],
        }
    elif chart_type == "precision_recall":
        spec = {
            "schemaVersion": "2.0",
            "type": "precision_recall",
            "evaluations": evaluations,
            "series": series,
            "data": data,
            "x": "sensitivity",
            "y": "ppv",
            "xAxis": {"label": "Sensitivity", "domain": [0, 1]},
            "yAxis": {"label": "Positive Predictive Value", "domain": [0, 1]},
            "references": [],
        }
    elif chart_type == "gains":
        spec = {
            "schemaVersion": "2.0",
            "type": "gains",
            "evaluations": evaluations,
            "series": series,
            "data": data,
            "x": "ppcr",
            "y": "sensitivity",
            "xAxis": {"label": "Predicted Positives (Rate)", "domain": [0, 1]},
            "yAxis": {"label": "Sensitivity", "domain": [0, 1]},
            "references": [],
        }
    else:
        spec = {
            "schemaVersion": "2.0",
            "type": "lift",
            "evaluations": evaluations,
            "series": series,
            "data": data,
            "x": "ppcr",
            "y": "lift",
            "xAxis": {"label": "Predicted Positives (Rate)", "domain": [0, 1]},
            "yAxis": {
                "label": "Lift",
                "domain": [0, _lift_y_axis_upper_bound(performance_data, [])],
            },
            "references": [],
        }

    _add_operating_point_to_spec(spec, operating_point_dimension)
    return spec
