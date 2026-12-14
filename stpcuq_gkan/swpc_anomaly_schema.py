"""Typed data contracts and anomaly detection thresholds for NOAA SWPC L1 solar wind streams.

Provides zero-dependency dataclasses for DSCOVR/ACE solar wind anomaly triggers
(strong southward IMF Bz, high-speed stream, dynamic pressure shock) and FastAPI
forecast response envelopes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Literal

from stpcuq_gkan.dashboard_schema import SolarWindWindowInput, StationHazardForecastCell

GeomagneticActivityLevel = Literal["G0_quiet", "G1_minor", "G2_moderate", "G3_strong", "G4_severe", "G5_extreme"]
SolarWindAnomalyKind = Literal[
    "southward_bz_reconnection",
    "high_speed_stream",
    "dynamic_pressure_shock",
    "extreme_imf_magnitude",
]


def _require_finite(value: float, field_name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}")


@dataclass(frozen=True, slots=True)
class SwpcAnomalyThresholds:
    """Configurable physical thresholds for L1 solar wind anomaly detection."""

    southward_bz_nt: float = -10.0
    high_speed_km_s: float = 600.0
    dynamic_pressure_npa: float = 8.0
    imf_bt_nt: float = 20.0

    def __post_init__(self) -> None:
        _require_finite(self.southward_bz_nt, "southward_bz_nt")
        _require_finite(self.high_speed_km_s, "high_speed_km_s")
        _require_finite(self.dynamic_pressure_npa, "dynamic_pressure_npa")
        _require_finite(self.imf_bt_nt, "imf_bt_nt")
        if self.southward_bz_nt >= 0.0:
            raise ValueError("southward_bz_nt trigger must be negative")
        if self.high_speed_km_s <= 0.0:
            raise ValueError("high_speed_km_s must be positive")
        if self.dynamic_pressure_npa <= 0.0:
            raise ValueError("dynamic_pressure_npa must be positive")
        if self.imf_bt_nt <= 0.0:
            raise ValueError("imf_bt_nt must be positive")


@dataclass(frozen=True, slots=True)
class SolarWindAnomalyEvent:
    """Structured anomaly alert emitted from L1 DSCOVR/ACE ingestion."""

    epoch_utc: str
    kind: SolarWindAnomalyKind
    observed_value: float
    threshold_value: float
    severity_score: float

    def __post_init__(self) -> None:
        if not self.epoch_utc.strip():
            raise ValueError("epoch_utc must be non-empty")
        _require_finite(self.observed_value, "observed_value")
        _require_finite(self.threshold_value, "threshold_value")
        _require_finite(self.severity_score, "severity_score")
        if self.severity_score < 0.0:
            raise ValueError("severity_score must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FastApiForecastResponseEnvelope:
    """Typed REST/dashboard forecast payload combining L1 input, anomalies, and station cells."""

    generated_at_utc: str
    kp_index: float
    activity_level: GeomagneticActivityLevel
    solar_wind: SolarWindWindowInput
    anomalies: tuple[SolarWindAnomalyEvent, ...] = field(default_factory=tuple)
    station_forecasts: tuple[StationHazardForecastCell, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.generated_at_utc.strip():
            raise ValueError("generated_at_utc must be non-empty")
        _require_finite(self.kp_index, "kp_index")
        if not (0.0 <= self.kp_index <= 9.0):
            raise ValueError(f"kp_index must lie in [0, 9], got {self.kp_index}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at_utc": self.generated_at_utc,
            "kp_index": self.kp_index,
            "activity_level": self.activity_level,
            "solar_wind": self.solar_wind.to_dict(),
            "anomalies": [a.to_dict() for a in self.anomalies],
            "station_forecasts": [c.to_dict() for c in self.station_forecasts],
        }


def classify_geomagnetic_kp(kp_index: float) -> GeomagneticActivityLevel:
    """Maps planetary Kp index [0, 9] to NOAA G-scale geomagnetic storm tier."""
    _require_finite(kp_index, "kp_index")
    if not (0.0 <= kp_index <= 9.0):
        raise ValueError(f"kp_index must lie in [0, 9], got {kp_index}")
    if kp_index >= 9.0:
        return "G5_extreme"
    if kp_index >= 8.0:
        return "G4_severe"
    if kp_index >= 7.0:
        return "G3_strong"
    if kp_index >= 6.0:
        return "G2_moderate"
    if kp_index >= 5.0:
        return "G1_minor"
    return "G0_quiet"


def compute_solar_wind_dynamic_pressure_npa(density_cm3: float, speed_km_s: float) -> float:
    """Computes proton solar wind ram pressure P_dyn = 1.6726e-6 * n_p * V^2 (nPa)."""
    _require_finite(density_cm3, "density_cm3")
    _require_finite(speed_km_s, "speed_km_s")
    if density_cm3 < 0.0 or speed_km_s < 0.0:
        raise ValueError("density_cm3 and speed_km_s must be non-negative")
    return 1.6726e-6 * density_cm3 * (speed_km_s**2)


def detect_solar_wind_anomalies(
    window: SolarWindWindowInput,
    thresholds: SwpcAnomalyThresholds | None = None,
) -> tuple[SolarWindAnomalyEvent, ...]:
    """Evaluates a validated L1 solar wind window against physical storm trigger thresholds."""
    cfg = thresholds or SwpcAnomalyThresholds()
    events: list[SolarWindAnomalyEvent] = []

    if window.bz_gsm_nt <= cfg.southward_bz_nt:
        severity = abs(window.bz_gsm_nt) / abs(cfg.southward_bz_nt)
        events.append(
            SolarWindAnomalyEvent(
                epoch_utc=window.epoch_utc,
                kind="southward_bz_reconnection",
                observed_value=window.bz_gsm_nt,
                threshold_value=cfg.southward_bz_nt,
                severity_score=round(severity, 3),
            )
        )

    if window.speed_km_s >= cfg.high_speed_km_s:
        severity = window.speed_km_s / cfg.high_speed_km_s
        events.append(
            SolarWindAnomalyEvent(
                epoch_utc=window.epoch_utc,
                kind="high_speed_stream",
                observed_value=window.speed_km_s,
                threshold_value=cfg.high_speed_km_s,
                severity_score=round(severity, 3),
            )
        )

    p_dyn = compute_solar_wind_dynamic_pressure_npa(window.density_cm3, window.speed_km_s)
    if p_dyn >= cfg.dynamic_pressure_npa:
        severity = p_dyn / cfg.dynamic_pressure_npa
        events.append(
            SolarWindAnomalyEvent(
                epoch_utc=window.epoch_utc,
                kind="dynamic_pressure_shock",
                observed_value=round(p_dyn, 3),
                threshold_value=cfg.dynamic_pressure_npa,
                severity_score=round(severity, 3),
            )
        )

    if window.bt_gsm_nt >= cfg.imf_bt_nt:
        severity = window.bt_gsm_nt / cfg.imf_bt_nt
        events.append(
            SolarWindAnomalyEvent(
                epoch_utc=window.epoch_utc,
                kind="extreme_imf_magnitude",
                observed_value=window.bt_gsm_nt,
                threshold_value=cfg.imf_bt_nt,
                severity_score=round(severity, 3),
            )
        )

    return tuple(events)
