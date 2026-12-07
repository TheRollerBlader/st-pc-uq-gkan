"""Unit tests for ONNX/TorchScript export parity and benchmark leaderboard contracts."""

from __future__ import annotations

import pytest

from stpcuq_gkan.export_benchmark_schema import (
    BaselineComparisonEntry,
    BenchmarkLeaderboardSnapshot,
    ExportVerificationReport,
    ModelExportConfig,
)


def test_model_export_config_and_verification_report() -> None:
    cfg = ModelExportConfig(
        model_version="v0.2.0",
        export_format="onnx_fp32",
        precision="fp32",
        onnx_opset=17,
        target_p95_latency_ms=20.0,
    )
    report = ExportVerificationReport(
        config=cfg,
        artifact_path="artifacts/stpcuq_gkan_v0.2.0.onnx",
        artifact_size_bytes=4_200_000,
        max_abs_diff=2.5e-5,
        measured_p95_latency_ms=14.2,
        passed_parity=True,
    )
    assert report.meets_latency_budget is True
    assert report.release_ready is True

    slow_report = ExportVerificationReport(
        config=cfg,
        artifact_path="artifacts/stpcuq_gkan_v0.2.0.onnx",
        artifact_size_bytes=4_200_000,
        max_abs_diff=2.5e-5,
        measured_p95_latency_ms=32.0,
        passed_parity=True,
    )
    assert slow_report.meets_latency_budget is False
    assert slow_report.release_ready is False


def test_model_export_config_rejects_invalid_bounds() -> None:
    with pytest.raises(ValueError, match="onnx_opset"):
        ModelExportConfig(model_version="v1", export_format="onnx_int8", onnx_opset=10)

    with pytest.raises(ValueError, match="parity tolerances"):
        ModelExportConfig(model_version="v1", export_format="torchscript", parity_atol=0.0)


def test_benchmark_leaderboard_ranking_and_calibration() -> None:
    gkan = BaselineComparisonEntry(
        model_name="ST-PC-UQ-GKAN",
        family="st_pc_uq_gkan",
        horizon_minutes=30,
        rmse_nt_min=18.4,
        mae_nt_min=11.2,
        nse_skill=0.81,
        empirical_coverage=0.91,
        mean_interval_width_nt_min=42.5,
    )
    lstm = BaselineComparisonEntry(
        model_name="BiLSTM-Baseline",
        family="lstm",
        horizon_minutes=30,
        rmse_nt_min=24.1,
        mae_nt_min=15.6,
        nse_skill=0.67,
        empirical_coverage=0.84,
        mean_interval_width_nt_min=48.0,
    )
    gcn = BaselineComparisonEntry(
        model_name="Static-GCN",
        family="gcn",
        horizon_minutes=30,
        rmse_nt_min=21.9,
        mae_nt_min=13.9,
        nse_skill=0.73,
        empirical_coverage=0.89,
        mean_interval_width_nt_min=45.1,
    )

    board = BenchmarkLeaderboardSnapshot(
        benchmark_id="halloween-2003-gic",
        target_coverage=0.90,
        entries=(lstm, gcn, gkan),
    )

    ranked = board.ranked_by_nse()
    assert [e.model_name for e in ranked] == ["ST-PC-UQ-GKAN", "Static-GCN", "BiLSTM-Baseline"]

    calibrated = board.well_calibrated_entries(tolerance=0.02)
    assert [e.model_name for e in calibrated] == ["ST-PC-UQ-GKAN", "Static-GCN"]
