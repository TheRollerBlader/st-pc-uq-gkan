"""Unit tests for NOAA SWPC solar wind anomaly contracts and FastAPI forecast envelopes."""

import pytest

from stpcuq_gkan.dashboard_schema import SolarWindWindowInput, StationHazardForecastCell
from stpcuq_gkan.swpc_anomaly_schema import (
    FastApiForecastResponseEnvelope,
    SwpcAnomalyThresholds,
    classify_geomagnetic_kp,
    compute_solar_wind_dynamic_pressure_npa,
    detect_solar_wind_anomalies,
)


def test_kp_classification_and_threshold_validation() -> None:
    assert classify_geomagnetic_kp(2.3) == "G0_quiet"
    assert classify_geomagnetic_kp(5.0) == "G1_minor"
    assert classify_geomagnetic_kp(7.4) == "G3_strong"
    assert classify_geomagnetic_kp(9.0) == "G5_extreme"

    with pytest.raises(ValueError):
        classify_geomagnetic_kp(9.5)

    with pytest.raises(ValueError):
        SwpcAnomalyThresholds(southward_bz_nt=2.0)


def test_detect_solar_wind_anomalies_and_forecast_envelope() -> None:
    storm_window = SolarWindWindowInput(
        epoch_utc="2026-12-14T14:00:00Z",
        speed_km_s=740.0,
        density_cm3=14.0,
        bz_gsm_nt=-18.5,
        bt_gsm_nt=24.0,
    )
    p_dyn = compute_solar_wind_dynamic_pressure_npa(storm_window.density_cm3, storm_window.speed_km_s)
    assert p_dyn > 12.0

    anomalies = detect_solar_wind_anomalies(storm_window)
    kinds = {a.kind for a in anomalies}
    assert kinds == {
        "southward_bz_reconnection",
        "high_speed_stream",
        "dynamic_pressure_shock",
        "extreme_imf_magnitude",
    }

    cell = StationHazardForecastCell(
        station_code="BOU",
        latitude_deg=40.137,
        longitude_deg=-105.237,
        horizon_minutes=30,
        dbdt_median_nt_min=112.0,
        dbdt_lower_nt_min=86.0,
        dbdt_upper_nt_min=145.0,
        hazard_tier="severe",
    )
    envelope = FastApiForecastResponseEnvelope(
        generated_at_utc="2026-12-14T14:01:00Z",
        kp_index=7.3,
        activity_level=classify_geomagnetic_kp(7.3),
        solar_wind=storm_window,
        anomalies=anomalies,
        station_forecasts=(cell,),
    )
    payload = envelope.to_dict()
    assert payload["activity_level"] == "G3_strong"
    assert len(payload["anomalies"]) == 4
    assert payload["station_forecasts"][0]["station_code"] == "BOU"
