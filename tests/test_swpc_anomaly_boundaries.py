"""Boundary condition and physical invariant tests for SWPC solar wind anomaly tracking."""

import math
import pytest

from stpcuq_gkan.dashboard_schema import SolarWindWindowInput
from stpcuq_gkan.swpc_anomaly_schema import (
    SwpcAnomalyThresholds,
    classify_geomagnetic_kp,
    detect_solar_wind_anomalies,
)
from stpcuq_gkan.swpc_anomaly_tracker import (
    compute_dst_burton_step,
    compute_newell_coupling_dfdt,
    evaluate_solar_wind_stream,
)


def test_kp_classification_boundaries_and_invalid_values() -> None:
    assert classify_geomagnetic_kp(0.0) == "G0_quiet"
    assert classify_geomagnetic_kp(4.99) == "G0_quiet"
    assert classify_geomagnetic_kp(5.0) == "G1_minor"
    assert classify_geomagnetic_kp(6.0) == "G2_moderate"
    assert classify_geomagnetic_kp(7.0) == "G3_strong"
    assert classify_geomagnetic_kp(8.0) == "G4_severe"
    assert classify_geomagnetic_kp(9.0) == "G5_extreme"

    for bad in (-0.1, 9.1, math.nan, math.inf):
        with pytest.raises(ValueError, match="kp_index"):
            classify_geomagnetic_kp(bad)


def test_newell_coupling_and_dst_burton_recovery_boundaries() -> None:
    assert compute_newell_coupling_dfdt(speed_km_s=400.0, bt_nt=0.0, bz_nt=0.0) == 0.0
    northward = compute_newell_coupling_dfdt(speed_km_s=500.0, bt_nt=8.0, bz_nt=8.0, by_nt=0.0)
    southward = compute_newell_coupling_dfdt(speed_km_s=500.0, bt_nt=8.0, bz_nt=-8.0, by_nt=0.0)
    assert southward > northward >= 0.0

    # Northward IMF causes pure exponential ring-current recovery toward 0 nT
    recovered_dst = compute_dst_burton_step(
        dst_prev_nt=-100.0,
        speed_km_s=420.0,
        density_cm3=4.0,
        bz_gsm_nt=5.0,
        dt_hours=2.0,
    )
    assert -100.0 < recovered_dst < 0.0

    with pytest.raises(ValueError, match="speed_km_s"):
        compute_newell_coupling_dfdt(speed_km_s=0.0, bt_nt=5.0, bz_nt=-2.0)

    with pytest.raises(ValueError, match="dt_hours"):
        compute_dst_burton_step(
            dst_prev_nt=-10.0,
            speed_km_s=400.0,
            density_cm3=5.0,
            bz_gsm_nt=-5.0,
            dt_hours=0.0,
        )


def test_anomaly_threshold_triggers_and_stream_empty_guard() -> None:
    thresholds = SwpcAnomalyThresholds(
        southward_bz_nt=-10.0,
        high_speed_km_s=600.0,
        dynamic_pressure_npa=8.0,
        imf_bt_nt=20.0,
    )
    cme_shock = SolarWindWindowInput(
        epoch_utc="2026-12-18T14:00:00Z",
        speed_km_s=750.0,
        density_cm3=18.0,
        bz_gsm_nt=-18.0,
        bt_gsm_nt=24.0,
    )
    events = detect_solar_wind_anomalies(cme_shock, thresholds)
    kinds = [ev.kind for ev in events]
    assert kinds == [
        "southward_bz_reconnection",
        "high_speed_stream",
        "dynamic_pressure_shock",
        "extreme_imf_magnitude",
    ]

    summary = evaluate_solar_wind_stream([cme_shock], thresholds=thresholds, initial_dst_nt=-20.0, dt_hours=1.0)
    assert summary.window_count == 1
    assert summary.projected_min_dst_nt < -20.0
    assert all(summary.anomaly_counts_by_kind[k] == 1 for k in kinds)

    with pytest.raises(ValueError, match="must not be empty"):
        evaluate_solar_wind_stream([])
