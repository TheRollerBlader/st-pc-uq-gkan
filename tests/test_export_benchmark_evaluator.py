"""Unit tests for ONNX/TorchScript parity evaluation and benchmark skill scoring."""

from __future__ import annotations

import numpy as np
import pytest

from stpcuq_gkan.export_benchmark_evaluator import (
    compute_conformal_calibration_curve,
    compute_rmse_skill_gains,
    evaluate_baseline_entry,
    verify_numerical_parity,
)
from stpcuq_gkan.export_benchmark_schema import (
    BenchmarkLeaderboardSnapshot,
    ModelExportConfig,
)


def test_verify_numerical_parity_passes_within_tolerance_and_rejects_drift() -> None:
    cfg = ModelExportConfig(
        model_version="v0.4.0",
        export_format="onnx",
        parity_atol=1e-4,
        parity_rtol=1e-3,
        target_p95_latency_ms=20.0,
    )
    ref = np.array([[1.0, -2.5], [0.5, 4.0]], dtype=np.float64)
    near = ref + np.array([[5e-5, -5e-5], [1e-5, 2e-5]])

    report = verify_numerical_parity(
        cfg,
        ref,
        near,
        artifact_path="artifacts/stpcuq.onnx",
        artifact_size_bytes=512_000,
        latencies_ms=[8.0, 9.5, 11.0, 14.0, 18.0],
    )
    assert report.passed_parity is True
    assert report.meets_latency_budget is True
    assert report.release_ready is True
    assert report.max_abs_diff == pytest.approx(5e-5)

    drifted = ref + 0.05
    bad_report = verify_numerical_parity(
        cfg,
        ref,
        drifted,
        artifact_path="artifacts/stpcuq.onnx",
        artifact_size_bytes=512_000,
        latencies_ms=[10.0, 12.0],
    )
    assert bad_report.passed_parity is False
    assert bad_report.release_ready is False


def test_evaluate_baseline_entry_and_rmse_skill_gains() -> None:
    target = np.array([10.0, 20.0, 30.0, 40.0])
    persistence_pred = np.array([15.0, 15.0, 25.0, 35.0])
    gkan_pred = np.array([10.5, 19.5, 30.5, 39.5])

    pers = evaluate_baseline_entry(
        "Persistence-30m",
        "persistence",
        30,
        persistence_pred,
        persistence_pred - 8.0,
        persistence_pred + 8.0,
        target,
    )
    gkan = evaluate_baseline_entry(
        "ST-PC-UQ-GKAN-30m",
        "st_pc_uq_gkan",
        30,
        gkan_pred,
        gkan_pred - 2.0,
        gkan_pred + 2.0,
        target,
    )

    snapshot = BenchmarkLeaderboardSnapshot(
        benchmark_id="bench_2026_12",
        target_coverage=0.90,
        entries=(pers, gkan),
    )
    gains = compute_rmse_skill_gains(snapshot)
    assert gains["Persistence-30m"] == pytest.approx(0.0)
    assert gains["ST-PC-UQ-GKAN-30m"] > 0.85


def test_compute_conformal_calibration_curve_orders_levels() -> None:
    target = np.array([0.0, 1.0, 2.0, 3.0])
    curve = compute_conformal_calibration_curve(
        lower_by_level={0.5: target - 0.1, 0.9: target - 1.0},
        upper_by_level={0.5: np.array([0.5, 1.5, 1.5, 2.5]), 0.9: target + 1.0},
        target=target,
    )
    assert len(curve) == 2
    assert curve[0][0] == 0.5
    assert curve[0][1] == pytest.approx(0.5)
    assert curve[0][2] == pytest.approx(0.0)
    assert curve[1] == (0.9, pytest.approx(1.0), pytest.approx(0.1))
