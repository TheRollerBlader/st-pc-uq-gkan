"""Core parity verification, baseline skill evaluation, and conformal calibration
computations built on top of `stpcuq_gkan.export_benchmark_schema`.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from stpcuq_gkan.export_benchmark_schema import (
    BaselineComparisonEntry,
    BenchmarkLeaderboardSnapshot,
    ExportVerificationReport,
    ModelExportConfig,
    ModelFamily,
)
from stpcuq_gkan.metrics import (
    interval_coverage,
    mae,
    mean_interval_width,
    nash_sutcliffe_efficiency,
    rmse,
)


def verify_numerical_parity(
    config: ModelExportConfig,
    reference_outputs: np.ndarray,
    exported_outputs: np.ndarray,
    *,
    artifact_path: str,
    artifact_size_bytes: int,
    latencies_ms: Sequence[float],
) -> ExportVerificationReport:
    """Checks elementwise numerical parity (atol + rtol * |ref|) and computes p95 latency."""
    ref = np.asarray(reference_outputs, dtype=np.float64)
    exp = np.asarray(exported_outputs, dtype=np.float64)
    if ref.shape != exp.shape:
        raise ValueError(f"Output shape mismatch: reference {ref.shape} vs exported {exp.shape}")
    if ref.size == 0:
        raise ValueError("Output arrays must be non-empty")
    if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(exp)):
        raise ValueError("reference_outputs and exported_outputs must contain finite values")
    if not latencies_ms:
        raise ValueError("latencies_ms must contain at least one measurement")

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    if not np.all(np.isfinite(lat_arr)) or np.any(lat_arr <= 0.0):
        raise ValueError("latencies_ms must contain positive finite measurements")

    abs_diff = np.abs(ref - exp)
    max_abs_diff = float(np.max(abs_diff))
    passed_parity = bool(
        np.all(abs_diff <= (config.parity_atol + config.parity_rtol * np.abs(ref)))
    )
    p95_latency = float(np.percentile(lat_arr, 95))

    return ExportVerificationReport(
        config=config,
        artifact_path=artifact_path,
        artifact_size_bytes=artifact_size_bytes,
        max_abs_diff=max_abs_diff,
        measured_p95_latency_ms=p95_latency,
        passed_parity=passed_parity,
    )


def evaluate_baseline_entry(
    model_name: str,
    family: ModelFamily,
    horizon_minutes: int,
    prediction: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    target: np.ndarray,
) -> BaselineComparisonEntry:
    """Computes point and conformal interval metrics into a BaselineComparisonEntry."""
    return BaselineComparisonEntry(
        model_name=model_name,
        family=family,
        horizon_minutes=horizon_minutes,
        rmse_nt_min=rmse(prediction, target),
        mae_nt_min=mae(prediction, target),
        nse_skill=nash_sutcliffe_efficiency(prediction, target),
        empirical_coverage=interval_coverage(lower, upper, target),
        mean_interval_width_nt_min=mean_interval_width(lower, upper),
    )


def compute_rmse_skill_gains(
    snapshot: BenchmarkLeaderboardSnapshot,
    reference_family: ModelFamily = "persistence",
) -> dict[str, float]:
    """Computes fractional RMSE skill gain (1 - model_rmse / ref_rmse) vs reference family."""
    refs = [e for e in snapshot.entries if e.family == reference_family]
    if not refs:
        raise ValueError(f"No reference baseline found for family {reference_family!r}")
    ref_rmse = min(e.rmse_nt_min for e in refs)
    if ref_rmse <= 1e-12:
        return {e.model_name: 0.0 for e in snapshot.entries}
    return {
        e.model_name: float(1.0 - (e.rmse_nt_min / ref_rmse))
        for e in snapshot.entries
    }


def compute_conformal_calibration_curve(
    lower_by_level: Mapping[float, np.ndarray],
    upper_by_level: Mapping[float, np.ndarray],
    target: np.ndarray,
) -> tuple[tuple[float, float, float], ...]:
    """Computes (nominal_coverage, empirical_coverage, signed_calibration_error) tuples."""
    if not lower_by_level:
        raise ValueError("lower_by_level must be non-empty")

    obs = np.asarray(target, dtype=np.float64)
    curve: list[tuple[float, float, float]] = []
    for level in sorted(lower_by_level.keys()):
        if not (0.0 < level < 1.0):
            raise ValueError(f"Nominal coverage level must lie in (0, 1), got {level}")
        if level not in upper_by_level:
            raise ValueError(f"Missing upper bound array for coverage level {level}")
        emp = interval_coverage(lower_by_level[level], upper_by_level[level], obs)
        curve.append((float(level), emp, emp - float(level)))
    return tuple(curve)
