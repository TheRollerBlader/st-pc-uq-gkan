"""Spherical inverse-distance spatial interpolation and uncertainty propagation
for GeomagneticHeatmapGrid dashboard surfaces.

Zero external dependencies beyond the Python standard library.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from stpcuq_gkan.dashboard_schema import (
    GeomagneticHeatmapGrid,
    HazardTier,
    StationHazardForecastCell,
)

EARTH_RADIUS_KM = 6371.0


def great_circle_km(
    lat1_deg: float,
    lon1_deg: float,
    lat2_deg: float,
    lon2_deg: float,
) -> float:
    """Computes spherical Haversine distance in kilometers between two coordinates."""
    lat1 = math.radians(lat1_deg)
    lon1 = math.radians(lon1_deg)
    lat2 = math.radians(lat2_deg)
    lon2 = math.radians(lon2_deg)

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    h = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(max(0.0, h))))


def classify_dbdt_hazard_tier(dbdt_nt_min: float) -> HazardTier:
    """Maps predicted dB/dt magnitude (nT/min) to discrete dashboard HazardTier."""
    val = abs(dbdt_nt_min)
    if val >= 600.0:
        return "extreme"
    if val >= 300.0:
        return "severe"
    if val >= 100.0:
        return "elevated"
    return "nominal"


@dataclass(frozen=True, slots=True)
class InterpolatedGridCell:
    """Spatially interpolated geomagnetic forecast cell with propagated bounds."""

    latitude_deg: float
    longitude_deg: float
    nearest_station_code: str
    nearest_distance_km: float
    dbdt_lower_nt_min: float
    dbdt_median_nt_min: float
    dbdt_upper_nt_min: float
    hazard_tier: HazardTier


@dataclass(frozen=True, slots=True)
class RegularHeatmapSurface:
    """2D gridded geomagnetic hazard surface derived from station forecasts."""

    generated_at_utc: str
    latitudes_deg: tuple[float, ...]
    longitudes_deg: tuple[float, ...]
    cells: tuple[InterpolatedGridCell, ...]
    peak_dbdt_nt_min: float
    mean_interval_width_nt_min: float
    elevated_cell_fraction: float


def interpolate_station_point(
    latitude_deg: float,
    longitude_deg: float,
    stations: Sequence[StationHazardForecastCell],
    *,
    power: float = 2.0,
    length_scale_km: float = 800.0,
) -> InterpolatedGridCell:
    """Interpolates dB/dt median and conformal bounds to an arbitrary (lat, lon)
    using Gaussian-tapered inverse-distance weighting on the sphere.
    """
    if not stations:
        raise ValueError("stations must be non-empty")
    if not (-90.0 <= latitude_deg <= 90.0):
        raise ValueError(f"latitude_deg out of [-90, 90]: {latitude_deg}")
    if not (-180.0 <= longitude_deg <= 180.0):
        raise ValueError(f"longitude_deg out of [-180, 180]: {longitude_deg}")
    if length_scale_km <= 0.0:
        raise ValueError("length_scale_km must be positive")

    distances: list[float] = []
    nearest_idx = 0
    nearest_dist = float("inf")

    for idx, st in enumerate(stations):
        d = great_circle_km(latitude_deg, longitude_deg, st.latitude_deg, st.longitude_deg)
        distances.append(d)
        if d < nearest_dist:
            nearest_dist = d
            nearest_idx = idx

    nearest_station = stations[nearest_idx]
    if nearest_dist < 1e-6:
        return InterpolatedGridCell(
            latitude_deg=latitude_deg,
            longitude_deg=longitude_deg,
            nearest_station_code=nearest_station.station_code,
            nearest_distance_km=0.0,
            dbdt_lower_nt_min=nearest_station.dbdt_lower_nt_min,
            dbdt_median_nt_min=nearest_station.dbdt_median_nt_min,
            dbdt_upper_nt_min=nearest_station.dbdt_upper_nt_min,
            hazard_tier=nearest_station.hazard_tier,
        )

    weights: list[float] = []
    for d in distances:
        taper = math.exp(-((d / length_scale_km) ** 2))
        w = taper / ((d**power) + 1e-6)
        weights.append(w)

    weight_sum = sum(weights)
    if weight_sum <= 0.0:
        # Far outside length_scale_km for all stations: fall back to nearest station
        med = nearest_station.dbdt_median_nt_min
        half_low = med - nearest_station.dbdt_lower_nt_min
        half_high = nearest_station.dbdt_upper_nt_min - med
    else:
        norm_weights = [w / weight_sum for w in weights]
        med = sum(w * st.dbdt_median_nt_min for w, st in zip(norm_weights, stations))
        low_interp = sum(w * st.dbdt_lower_nt_min for w, st in zip(norm_weights, stations))
        high_interp = sum(w * st.dbdt_upper_nt_min for w, st in zip(norm_weights, stations))
        half_low = max(0.0, med - low_interp)
        half_high = max(0.0, high_interp - med)

    # Distance-aware epistemic widening up to +50% as nearest station exceeds length_scale_km
    inflation = 1.0 + 0.5 * (1.0 - math.exp(-nearest_dist / length_scale_km))
    lower = med - half_low * inflation
    upper = med + half_high * inflation

    return InterpolatedGridCell(
        latitude_deg=round(latitude_deg, 4),
        longitude_deg=round(longitude_deg, 4),
        nearest_station_code=nearest_station.station_code,
        nearest_distance_km=round(nearest_dist, 3),
        dbdt_lower_nt_min=round(lower, 4),
        dbdt_median_nt_min=round(med, 4),
        dbdt_upper_nt_min=round(upper, 4),
        hazard_tier=classify_dbdt_hazard_tier(med),
    )


def _linspace(start: float, stop: float, steps: int) -> tuple[float, ...]:
    if steps < 2:
        raise ValueError("steps must be >= 2")
    delta = (stop - start) / (steps - 1)
    return tuple(round(start + i * delta, 4) for i in range(steps))


def build_regular_heatmap_surface(
    grid: GeomagneticHeatmapGrid,
    *,
    lat_bounds: tuple[float, float] = (30.0, 70.0),
    lon_bounds: tuple[float, float] = (-130.0, -60.0),
    lat_steps: int = 5,
    lon_steps: int = 5,
    length_scale_km: float = 800.0,
) -> RegularHeatmapSurface:
    """Projects station-level conformal forecasts onto a regular lat/lon heatmap grid."""
    lats = _linspace(lat_bounds[0], lat_bounds[1], lat_steps)
    lons = _linspace(lon_bounds[0], lon_bounds[1], lon_steps)

    cells: list[InterpolatedGridCell] = []
    for lat in lats:
        for lon in lons:
            cells.append(
                interpolate_station_point(
                    lat,
                    lon,
                    grid.stations,
                    length_scale_km=length_scale_km,
                )
            )

    peak_dbdt = max(abs(c.dbdt_median_nt_min) for c in cells)
    mean_width = sum(c.dbdt_upper_nt_min - c.dbdt_lower_nt_min for c in cells) / len(cells)
    elevated_count = sum(1 for c in cells if c.hazard_tier != "nominal")

    return RegularHeatmapSurface(
        generated_at_utc=grid.generated_at_utc,
        latitudes_deg=lats,
        longitudes_deg=lons,
        cells=tuple(cells),
        peak_dbdt_nt_min=round(peak_dbdt, 4),
        mean_interval_width_nt_min=round(mean_width, 4),
        elevated_cell_fraction=round(elevated_count / len(cells), 4),
    )
