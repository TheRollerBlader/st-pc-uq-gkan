"""Unit tests for spatial geomagnetic heatmap interpolation & uncertainty propagation."""

import pytest

from stpcuq_gkan.dashboard_schema import (
    GeomagneticHeatmapGrid,
    SolarWindWindowInput,
    StationHazardForecastCell,
)
from stpcuq_gkan.spatial_heatmap import (
    build_regular_heatmap_surface,
    classify_dbdt_hazard_tier,
    great_circle_km,
    interpolate_station_point,
)


def _sample_stations() -> tuple[StationHazardForecastCell, ...]:
    return (
        StationHazardForecastCell(
            station_code="YKC",
            latitude_deg=62.48,
            longitude_deg=-114.48,
            horizon_minutes=30,
            dbdt_lower_nt_min=280.0,
            dbdt_median_nt_min=360.0,
            dbdt_upper_nt_min=450.0,
            hazard_tier="severe",
        ),
        StationHazardForecastCell(
            station_code="BOU",
            latitude_deg=40.14,
            longitude_deg=-105.24,
            horizon_minutes=30,
            dbdt_lower_nt_min=20.0,
            dbdt_median_nt_min=45.0,
            dbdt_upper_nt_min=75.0,
            hazard_tier="nominal",
        ),
    )


def test_exact_station_hit_preserves_bounds_and_distant_point_widens_interval() -> None:
    stations = _sample_stations()

    exact = interpolate_station_point(62.48, -114.48, stations)
    assert exact.nearest_station_code == "YKC"
    assert exact.nearest_distance_km == 0.0
    assert exact.dbdt_median_nt_min == 360.0
    assert exact.hazard_tier == "severe"

    midpoint = interpolate_station_point(51.3, -109.8, stations)
    assert midpoint.dbdt_lower_nt_min <= midpoint.dbdt_median_nt_min <= midpoint.dbdt_upper_nt_min
    assert 45.0 < midpoint.dbdt_median_nt_min < 360.0
    assert midpoint.nearest_distance_km > 500.0

    # Far away point gets epistemic interval inflation relative to station width
    far = interpolate_station_point(10.0, -40.0, stations, length_scale_km=500.0)
    assert far.dbdt_lower_nt_min <= far.dbdt_median_nt_min <= far.dbdt_upper_nt_min
    assert (far.dbdt_upper_nt_min - far.dbdt_lower_nt_min) > (
        stations[1].dbdt_upper_nt_min - stations[1].dbdt_lower_nt_min
    )


def test_build_regular_heatmap_surface_and_helpers() -> None:
    assert great_circle_km(40.0, -100.0, 40.0, -100.0) == pytest.approx(0.0, abs=1e-6)
    assert classify_dbdt_hazard_tier(620.0) == "extreme"
    assert classify_dbdt_hazard_tier(50.0) == "nominal"

    grid = GeomagneticHeatmapGrid(
        generated_at_utc="2026-12-01T15:00:00Z",
        conformal_alpha=0.1,
        solar_wind=SolarWindWindowInput(
            epoch_utc="2026-12-01T14:55:00Z",
            speed_km_s=610.0,
            density_cm3=8.2,
            bz_gsm_nt=-11.5,
            bt_gsm_nt=13.0,
        ),
        stations=_sample_stations(),
    )

    surface = build_regular_heatmap_surface(grid, lat_steps=4, lon_steps=4)
    assert len(surface.cells) == 16
    assert surface.peak_dbdt_nt_min > 100.0
    assert surface.mean_interval_width_nt_min > 0.0
    assert 0.0 < surface.elevated_cell_fraction <= 1.0
