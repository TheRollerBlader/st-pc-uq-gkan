"""Unit tests for stpcuq_gkan dashboard and model export data contracts."""

from __future__ import annotations

import math
import pytest

from stpcuq_gkan.dashboard_schema import (
    GeomagneticHeatmapGrid,
    ModelExportManifest,
    SolarWindWindowInput,
    StationHazardForecastCell,
)


def _sample_solar_wind() -> SolarWindWindowInput:
    return SolarWindWindowInput(
        epoch_utc="2026-11-30T14:00:00Z",
        speed_km_s=620.0,
        density_cm3=14.2,
        bz_gsm_nt=-11.5,
        bt_gsm_nt=15.0,
    )


def test_heatmap_grid_serialization_roundtrip() -> None:
    cell = StationHazardForecastCell(
        station_code="BOU",
        latitude_deg=40.137,
        longitude_deg=-105.237,
        horizon_minutes=30,
        dbdt_median_nt_min=118.4,
        dbdt_lower_nt_min=86.0,
        dbdt_upper_nt_min=164.2,
        hazard_tier="severe",
    )
    assert cell.interval_width == pytest.approx(78.2)

    grid = GeomagneticHeatmapGrid(
        generated_at_utc="2026-11-30T14:05:00Z",
        conformal_alpha=0.1,
        solar_wind=_sample_solar_wind(),
        stations=(cell,),
    )
    payload = grid.to_dict()
    assert payload["conformal_alpha"] == 0.1
    assert payload["stations"][0]["station_code"] == "BOU"
    assert payload["solar_wind"]["bz_gsm_nt"] == -11.5


def test_rejects_inverted_conformal_bounds_and_bad_coords() -> None:
    with pytest.raises(ValueError, match="lower <= median <= upper"):
        StationHazardForecastCell(
            station_code="FRD",
            latitude_deg=38.2,
            longitude_deg=-77.37,
            horizon_minutes=30,
            dbdt_median_nt_min=50.0,
            dbdt_lower_nt_min=65.0,
            dbdt_upper_nt_min=90.0,
            hazard_tier="elevated",
        )

    with pytest.raises(ValueError, match="latitude_deg out of"):
        StationHazardForecastCell(
            station_code="BAD",
            latitude_deg=95.0,
            longitude_deg=0.0,
            horizon_minutes=15,
            dbdt_median_nt_min=10.0,
            dbdt_lower_nt_min=5.0,
            dbdt_upper_nt_min=15.0,
            hazard_tier="nominal",
        )


def test_rejects_non_finite_solar_wind_and_invalid_export_digest() -> None:
    with pytest.raises(ValueError, match="must be finite"):
        SolarWindWindowInput(
            epoch_utc="2026-11-30T14:00:00Z",
            speed_km_s=math.nan,
            density_cm3=5.0,
            bz_gsm_nt=-2.0,
            bt_gsm_nt=5.0,
        )

    manifest = ModelExportManifest(
        model_version="0.1.0",
        export_format="onnx_int8",
        artifact_path="exports/stpcuq_gkan_int8.onnx",
        input_node_count=12,
        window_steps=24,
        sha256_digest="a" * 64,
    )
    assert manifest.to_dict()["export_format"] == "onnx_int8"

    with pytest.raises(ValueError, match="64-character hex string"):
        ModelExportManifest(
            model_version="0.1.0",
            export_format="torchscript",
            artifact_path="exports/model.pt",
            input_node_count=12,
            window_steps=24,
            sha256_digest="short",
        )
