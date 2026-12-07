"""Typed contracts for ONNX/TorchScript model export parity and baseline benchmarks.

Zero external dependencies beyond the Python standard library so core CI, ruff,
and mypy verification stay fast and deterministic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Literal

from stpcuq_gkan.dashboard_schema import ExportFormat

PrecisionMode = Literal["fp32", "fp16", "int8"]
ModelFamily = Literal["st_pc_uq_gkan", "lstm", "gcn", "transformer", "persistence"]


def _require_finite(value: float, field_name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}")


@dataclass(frozen=True, slots=True)
class ModelExportConfig:
    """Configuration contract for TorchScript / ONNX compilation and parity checks."""

    model_version: str
    export_format: ExportFormat
    precision: PrecisionMode = "fp32"
    onnx_opset: int = 17
    dynamic_batch: bool = True
    parity_atol: float = 1e-4
    parity_rtol: float = 1e-3
    target_p95_latency_ms: float = 25.0

    def __post_init__(self) -> None:
        if not self.model_version.strip():
            raise ValueError("model_version must be non-empty")
        if not (13 <= self.onnx_opset <= 22):
            raise ValueError(f"onnx_opset must be in [13, 22], got {self.onnx_opset}")
        _require_finite(self.parity_atol, "parity_atol")
        _require_finite(self.parity_rtol, "parity_rtol")
        _require_finite(self.target_p95_latency_ms, "target_p95_latency_ms")
        if self.parity_atol <= 0.0 or self.parity_rtol <= 0.0:
            raise ValueError("parity tolerances must be positive")
        if self.target_p95_latency_ms <= 0.0:
            raise ValueError("target_p95_latency_ms must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ExportVerificationReport:
    """Numerical parity and latency verification summary for an exported artifact."""

    config: ModelExportConfig
    artifact_path: str
    artifact_size_bytes: int
    max_abs_diff: float
    measured_p95_latency_ms: float
    passed_parity: bool

    def __post_init__(self) -> None:
        if not self.artifact_path.strip():
            raise ValueError("artifact_path must be non-empty")
        if self.artifact_size_bytes <= 0:
            raise ValueError("artifact_size_bytes must be positive")
        _require_finite(self.max_abs_diff, "max_abs_diff")
        _require_finite(self.measured_p95_latency_ms, "measured_p95_latency_ms")
        if self.max_abs_diff < 0.0:
            raise ValueError("max_abs_diff must be non-negative")
        if self.measured_p95_latency_ms <= 0.0:
            raise ValueError("measured_p95_latency_ms must be positive")

    @property
    def meets_latency_budget(self) -> bool:
        return self.measured_p95_latency_ms <= self.config.target_p95_latency_ms

    @property
    def release_ready(self) -> bool:
        return self.passed_parity and self.meets_latency_budget

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BaselineComparisonEntry:
    """Standardized evaluation row comparing ST-PC-UQ-GKAN against baseline models."""

    model_name: str
    family: ModelFamily
    horizon_minutes: int
    rmse_nt_min: float
    mae_nt_min: float
    nse_skill: float
    empirical_coverage: float
    mean_interval_width_nt_min: float

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name must be non-empty")
        if self.horizon_minutes <= 0:
            raise ValueError("horizon_minutes must be positive")
        for fname, fval in (
            ("rmse_nt_min", self.rmse_nt_min),
            ("mae_nt_min", self.mae_nt_min),
            ("nse_skill", self.nse_skill),
            ("empirical_coverage", self.empirical_coverage),
            ("mean_interval_width_nt_min", self.mean_interval_width_nt_min),
        ):
            _require_finite(fval, fname)
        if self.rmse_nt_min < 0.0 or self.mae_nt_min < 0.0:
            raise ValueError("rmse_nt_min and mae_nt_min must be non-negative")
        if not (0.0 <= self.empirical_coverage <= 1.0):
            raise ValueError("empirical_coverage must lie in [0, 1]")
        if self.mean_interval_width_nt_min < 0.0:
            raise ValueError("mean_interval_width_nt_min must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BenchmarkLeaderboardSnapshot:
    """Immutable benchmark suite comparing models at a target conformal coverage level."""

    benchmark_id: str
    target_coverage: float
    entries: tuple[BaselineComparisonEntry, ...]

    def __post_init__(self) -> None:
        if not self.benchmark_id.strip():
            raise ValueError("benchmark_id must be non-empty")
        _require_finite(self.target_coverage, "target_coverage")
        if not (0.0 < self.target_coverage < 1.0):
            raise ValueError("target_coverage must lie in (0, 1)")
        if not self.entries:
            raise ValueError("entries must contain at least one benchmark row")

    def ranked_by_nse(self) -> tuple[BaselineComparisonEntry, ...]:
        """Returns entries sorted from highest Nash-Sutcliffe Efficiency to lowest."""
        return tuple(sorted(self.entries, key=lambda e: (-e.nse_skill, e.rmse_nt_min)))

    def well_calibrated_entries(self, tolerance: float = 0.03) -> tuple[BaselineComparisonEntry, ...]:
        """Filters entries whose empirical coverage meets or exceeds target_coverage - tolerance."""
        threshold = self.target_coverage - tolerance
        return tuple(e for e in self.ranked_by_nse() if e.empirical_coverage >= threshold)

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "target_coverage": self.target_coverage,
            "entries": [entry.to_dict() for entry in self.entries],
        }
