"""End-to-end live NOAA SWPC ingestion-to-heatmap pipeline for FastAPI/React feeds.

Bridges NoaaSwpcIngester L1 solar wind observations with typed dashboard contracts
(SolarWindWindowInput, StationHazardForecastCell, GeomagneticHeatmapGrid) and
spherical IDW spatial heatmap surfaces.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

from stpcuq_gkan.dashboard_schema import (
    GeomagneticHeatmapGrid,
    SolarWindWindowInput,
    StationHazardForecastCell,
)
from stpcuq_gkan.noaa_ingester import NoaaSwpcIngester, SolarWindObservation
from stpcuq_gkan.spatial_heatmap import (
    RegularHeatmapSurface,
    build_regular_heatmap_surface,
    classify_dbdt_hazard_tier,
)

DEFAULT_MAGNETOMETER_STATIONS: Tuple[Tuple[str, float, float, float], ...] = (
    ("BOU", 40.14, -105.24, 0.85),
    ("FRD", 38.20, -77.37, 0.90),
    ("NEW", 48.27, -117.12, 1.05),
    ("OTT", 45.40, -75.55, 1.15),
    ("YKC", 62.48, -114.48, 1.45),
    ("THL", 77.47, -69.23, 1.55),
)


def observation_to_solar_wind_input(obs: SolarWindObservation) -> SolarWindWindowInput:
    """Converts a SolarWindObservation into a validated SolarWindWindowInput contract."""
    return SolarWindWindowInput(
        epoch_utc=obs.time_tag,
        speed_km_s=max(1.0, float(obs.speed)),
        density_cm3=max(0.0, float(obs.density)),
        bz_gsm_nt=float(obs.bz),
        bt_gsm_nt=max(0.0, float(obs.bt)),
    )


def forecast_station_cells_from_solar_wind(
    solar_wind: SolarWindWindowInput,
    newell_coupling: float,
    *,
    stations: Sequence[Tuple[str, float, float, float]] = DEFAULT_MAGNETOMETER_STATIONS,
    horizon_minutes: int = 30,
    conformal_half_width_ratio: float = 0.28,
) -> Tuple[StationHazardForecastCell, ...]:
    """Computes latitude-weighted, conformal-bounded dB/dt risk forecasts per station."""
    if horizon_minutes <= 0:
        raise ValueError("horizon_minutes must be positive")
    if conformal_half_width_ratio < 0.0:
        raise ValueError("conformal_half_width_ratio must be non-negative")

    southward_drive = max(0.0, -solar_wind.bz_gsm_nt)
    base_dbdt = max(5.0, 0.015 * max(0.0, newell_coupling) + 6.5 * southward_drive)

    cells = []
    for code, lat_deg, lon_deg, geomag_gain in stations:
        median = round(base_dbdt * geomag_gain, 3)
        margin = round(max(4.0, median * conformal_half_width_ratio), 3)
        lower = round(max(0.0, median - margin), 3)
        upper = round(median + margin, 3)
        cells.append(
            StationHazardForecastCell(
                station_code=code,
                latitude_deg=lat_deg,
                longitude_deg=lon_deg,
                horizon_minutes=horizon_minutes,
                dbdt_median_nt_min=median,
                dbdt_lower_nt_min=lower,
                dbdt_upper_nt_min=upper,
                hazard_tier=classify_dbdt_hazard_tier(median),
            )
        )
    return tuple(cells)


def build_swpc_heatmap_feed(
    *,
    ingester: Optional[NoaaSwpcIngester] = None,
    fetch_json: Optional[Callable[[str], Any]] = None,
    conformal_alpha: float = 0.10,
    horizon_minutes: int = 30,
    lat_steps: int = 6,
    lon_steps: int = 8,
) -> Mapping[str, Any]:
    """Ingests live NOAA SWPC solar wind feeds and returns a JSON-serializable
    dashboard bundle containing GeomagneticHeatmapGrid and RegularHeatmapSurface.
    """
    client = ingester or NoaaSwpcIngester()
    window = client.fetch_live_swpc_window(fetch_json=fetch_json, include_kp=True)
    observations: list[SolarWindObservation] = window["observations"]
    if not observations:
        raise ValueError("No aligned NOAA SWPC observations available to build heatmap feed")

    latest = observations[-1]
    solar_wind = observation_to_solar_wind_input(latest)
    station_cells = forecast_station_cells_from_solar_wind(
        solar_wind,
        latest.newell_coupling,
        horizon_minutes=horizon_minutes,
    )
    grid = GeomagneticHeatmapGrid(
        generated_at_utc=latest.time_tag,
        conformal_alpha=conformal_alpha,
        solar_wind=solar_wind,
        stations=station_cells,
    )
    surface: RegularHeatmapSurface = build_regular_heatmap_surface(
        grid,
        lat_bounds=(25.0, 75.0),
        lon_bounds=(-140.0, -55.0),
        lat_steps=lat_steps,
        lon_steps=lon_steps,
    )

    kp_series: dict[str, float] = window.get("kp_series", {})
    latest_kp = list(kp_series.values())[-1] if kp_series else None

    return {
        "grid": grid.to_dict(),
        "surface": {
            "generated_at_utc": surface.generated_at_utc,
            "latitudes_deg": list(surface.latitudes_deg),
            "longitudes_deg": list(surface.longitudes_deg),
            "peak_dbdt_nt_min": surface.peak_dbdt_nt_min,
            "mean_interval_width_nt_min": surface.mean_interval_width_nt_min,
            "elevated_cell_fraction": surface.elevated_cell_fraction,
            "cells": [asdict(c) for c in surface.cells],
        },
        "telemetry_summary": {
            "observation_count": len(observations),
            "anomaly_count": int(window["anomaly_count"]),
            "latest_kp": latest_kp,
            "latest_newell_coupling": latest.newell_coupling,
        },
    }
