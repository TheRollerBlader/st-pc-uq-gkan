"""Unit tests for the benchmark & conformal calibration SVG visualizer."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from stpcuq_gkan.export_benchmark_evaluator import (
    compute_conformal_calibration_curve,
    evaluate_baseline_entry,
    verify_numerical_parity,
)
from stpcuq_gkan.export_benchmark_schema import (
    BenchmarkLeaderboardSnapshot,
    ModelExportConfig,
)
from stpcuq_gkan.viz_benchmark_calibration import render_benchmark_calibration_svg


def _sample_snapshot() -> BenchmarkLeaderboardSnapshot:
    target = np.linspace(10.0, 50.0, 20)
    gkan = evaluate_baseline_entry(
        "ST-PC-UQ-GKAN",
        "st_pc_uq_gkan",
        60,
        target + 0.5,
        target - 3.0,
        target + 4.0,
        target,
    )
    lstm = evaluate_baseline_entry(
        "LSTM-Baseline",
        "lstm",
        60,
        target + 2.5,
        target - 2.0,
        target + 2.0,
        target,
    )
    pers = evaluate_baseline_entry(
        "Persistence",
        "persistence",
        60,
        target + 6.0,
        target - 5.0,
        target + 5.0,
        target,
    )
    return BenchmarkLeaderboardSnapshot(
        benchmark_id="swpc-2026-h60",
        target_coverage=0.9,
        entries=(gkan, lstm, pers),
    )


def test_render_benchmark_calibration_svg_with_export_report():
    snapshot = _sample_snapshot()
    target = np.linspace(0.0, 20.0, 25)
    lower = {0.5: target - 1.0, 0.9: target - 3.0}
    upper = {0.5: target + 1.0, 0.9: target + 3.0}
    curve = compute_conformal_calibration_curve(lower, upper, target)

    cfg = ModelExportConfig(model_version="v1.2.0", export_format="onnx", precision="fp32")
    ref = np.array([[1.0, 2.0], [3.0, 4.0]])
    exp = np.array([[1.00001, 1.99999], [3.0, 4.00001]])
    report = verify_numerical_parity(
        cfg,
        ref,
        exp,
        artifact_path="artifacts/stpcuq.onnx",
        artifact_size_bytes=4096,
        latencies_ms=[8.2, 11.5, 14.0],
    )

    svg = render_benchmark_calibration_svg(snapshot, curve, export_report=report)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "EXPORT READY" in svg
    assert "ST-PC-UQ-GKAN" in svg
    assert "LSTM-Baseline" in svg
    assert "Conformal Calibration Reliability" in svg


def test_render_benchmark_calibration_svg_requires_non_empty_curve():
    snapshot = _sample_snapshot()
    with pytest.raises(ValueError, match="calibration_curve"):
        render_benchmark_calibration_svg(snapshot, ())
