"""Unit tests for the 2D geomagnetic hazard spatial heatmap SVG renderer."""

import pytest

from stpcuq_gkan.dashboard_schema import (
    GeomagneticHeatmapGrid,
    SolarWindWindowInput,
    StationHazardForecastCell,
)
from stpcuq_gkan.spatial_heatmap import RegularHeatmapSurface, build_regular_heatmap_surface
from stpcuq_gkan.viz_heatmap import render_spatial_heatmap_svg


def _sample_grid() -> GeomagneticHeatmapGrid:
    stations = (
        StationHazardForecastCell(
            station_code="YKC",
            latitude_deg=62.48,
            longitude_deg=-114.48,
            horizon_minutes=30,
            dbdt_lower_nt_min=290.0,
            dbdt_median_nt_min=360.0,
            dbdt_upper_nt_min=440.0,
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
    return GeomagneticHeatmapGrid(
        generated_at_utc="2026-12-02T15:00:00Z",
        conformal_alpha=0.1,
        solar_wind=SolarWindWindowInput(
            epoch_utc="2026-12-02T14:55:00Z",
            speed_km_s=620.0,
            density_cm3=8.5,
            bz_gsm_nt=-12.0,
            bt_gsm_nt=13.5,
        ),
        stations=stations,
    )


def test_render_spatial_heatmap_svg_outputs_cells_stations_and_legend() -> None:
    grid = _sample_grid()
    surface = build_regular_heatmap_surface(grid, lat_steps=4, lon_steps=4)

    svg = render_spatial_heatmap_svg(surface, stations=grid.stations, title="North America GIC Map")

    assert svg.startswith("<svg ")
    assert svg.endswith("</svg>")
    assert "North America GIC Map" in svg
    assert 'data-station="YKC"' in svg
    assert 'data-station="BOU"' in svg
    assert 'data-tier="severe"' in svg or 'data-tier="elevated"' in svg
    assert "nominal" in svg and "extreme" in svg


def test_render_spatial_heatmap_svg_rejects_empty_surface() -> None:
    empty = RegularHeatmapSurface(
        generated_at_utc="2026-12-02T15:00:00Z",
        latitudes_deg=(),
        longitudes_deg=(),
        cells=(),
        peak_dbdt_nt_min=0.0,
        mean_interval_width_nt_min=0.0,
        elevated_cell_fraction=0.0,
    )

    with pytest.raises(ValueError, match="non-empty"):
        render_spatial_heatmap_svg(empty)
