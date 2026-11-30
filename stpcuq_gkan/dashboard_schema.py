"""Typed data contracts for geomagnetic hazard heatmap grids, L1 solar wind windows,
and exported ONNX/TorchScript inference manifests.

Zero external dependencies beyond the Python standard library so core CI runs cleanly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Literal

HazardTier = Literal["nominal", "elevated", "severe", "extreme"]
ExportFormat = Literal["torchscript", "onnx_fp32", "onnx_int8"]


def _require_finite(value: float, field_name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}")


@dataclass(frozen=True, slots=True)
class SolarWindWindowInput:
    """Validated L1 Lagrange-point solar wind plasma and IMF input summary."""

    epoch_utc: str
    speed_km_s: float
    density_cm3: float
    bz_gsm_nt: float
    bt_gsm_nt: float

    def __post_init__(self) -> None:
        if not self.epoch_utc.strip():
            raise ValueError("epoch_utc must be non-empty")
        _require_finite(self.speed_km_s, "speed_km_s")
        _require_finite(self.density_cm3, "density_cm3")
        _require_finite(self.bz_gsm_nt, "bz_gsm_nt")
        _require_finite(self.bt_gsm_nt, "bt_gsm_nt")
        if self.speed_km_s <= 0.0:
            raise ValueError("speed_km_s must be positive")
        if self.density_cm3 < 0.0:
            raise ValueError("density_cm3 must be non-negative")
        if self.bt_gsm_nt < 0.0:
            raise ValueError("bt_gsm_nt magnitude must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StationHazardForecastCell:
    """Conformal uncertainty-quantified dB/dt & GIC risk prediction for one magnetometer station."""

    station_code: str
    latitude_deg: float
    longitude_deg: float
    horizon_minutes: int
    dbdt_median_nt_min: float
    dbdt_lower_nt_min: float
    dbdt_upper_nt_min: float
    hazard_tier: HazardTier

    def __post_init__(self) -> None:
        if not self.station_code.strip():
            raise ValueError("station_code must be non-empty")
        _require_finite(self.latitude_deg, "latitude_deg")
        _require_finite(self.longitude_deg, "longitude_deg")
        if not (-90.0 <= self.latitude_deg <= 90.0):
            raise ValueError(f"latitude_deg out of [-90, 90]: {self.latitude_deg}")
        if not (-180.0 <= self.longitude_deg <= 180.0):
            raise ValueError(f"longitude_deg out of [-180, 180]: {self.longitude_deg}")
        if self.horizon_minutes <= 0:
            raise ValueError("horizon_minutes must be positive")

        _require_finite(self.dbdt_lower_nt_min, "dbdt_lower_nt_min")
        _require_finite(self.dbdt_median_nt_min, "dbdt_median_nt_min")
        _require_finite(self.dbdt_upper_nt_min, "dbdt_upper_nt_min")
        if not (self.dbdt_lower_nt_min <= self.dbdt_median_nt_min <= self.dbdt_upper_nt_min):
            raise ValueError(
                "Conformal bounds must satisfy lower <= median <= upper; "
                f"got ({self.dbdt_lower_nt_min}, {self.dbdt_median_nt_min}, {self.dbdt_upper_nt_min})"
            )

    @property
    def interval_width(self) -> float:
        return self.dbdt_upper_nt_min - self.dbdt_lower_nt_min

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GeomagneticHeatmapGrid:
    """Dashboard payload bundling L1 solar wind driver state and station hazard cells."""

    generated_at_utc: str
    conformal_alpha: float
    solar_wind: SolarWindWindowInput
    stations: tuple[StationHazardForecastCell, ...]

    def __post_init__(self) -> None:
        if not self.generated_at_utc.strip():
            raise ValueError("generated_at_utc must be non-empty")
        _require_finite(self.conformal_alpha, "conformal_alpha")
        if not (0.0 < self.conformal_alpha < 1.0):
            raise ValueError(f"conformal_alpha must lie in (0, 1), got {self.conformal_alpha}")
        if not self.stations:
            raise ValueError("stations must contain at least one forecast cell")

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at_utc": self.generated_at_utc,
            "conformal_alpha": self.conformal_alpha,
            "solar_wind": self.solar_wind.to_dict(),
            "stations": [cell.to_dict() for cell in self.stations],
        }


@dataclass(frozen=True, slots=True)
class ModelExportManifest:
    """Metadata contract for exported TorchScript and ONNX ST-PC-UQ-GKAN artifacts."""

    model_version: str
    export_format: ExportFormat
    artifact_path: str
    input_node_count: int
    window_steps: int
    sha256_digest: str

    def __post_init__(self) -> None:
        if not self.model_version.strip():
            raise ValueError("model_version must be non-empty")
        if not self.artifact_path.strip():
            raise ValueError("artifact_path must be non-empty")
        if self.input_node_count <= 0 or self.window_steps <= 0:
            raise ValueError("input_node_count and window_steps must be positive")
        if len(self.sha256_digest.strip()) != 64:
            raise ValueError("sha256_digest must be a 64-character hex string")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
