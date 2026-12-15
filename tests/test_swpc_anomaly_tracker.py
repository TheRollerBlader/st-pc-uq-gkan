"""Unit tests for Newell solar wind coupling, Burton Dst ODE, and L1 anomaly stream tracking."""

import pytest

from stpcuq_gkan.dashboard_schema import SolarWindWindowInput
from stpcuq_gkan.swpc_anomaly_tracker import (
    compute_dst_burton_step,
    compute_newell_coupling_dfdt,
    evaluate_solar_wind_stream,
)


def test_newell_coupling_increases_with_southward_bz_and_speed() -> None:
    northward = compute_newell_coupling_dfdt(speed_km_s=450.0, bt_nt=10.0, bz_nt=8.0)
    southward = compute_newell_coupling_dfdt(speed_km_s=450.0, bt_nt=10.0, bz_nt=-8.0)
    fast_southward = compute_newell_coupling_dfdt(speed_km_s=750.0, bt_nt=10.0, bz_nt=-8.0)

    assert northward < southward < fast_southward
    assert compute_newell_coupling_dfdt(speed_km_s=400.0, bt_nt=0.0, bz_nt=0.0) == 0.0


def test_burton_dst_injection_and_recovery_dynamics() -> None:
    storm_dst = compute_dst_burton_step(
        dst_prev_nt=-15.0,
        speed_km_s=720.0,
        density_cm3=12.0,
        bz_gsm_nt=-16.0,
        dt_hours=1.0,
    )
    assert storm_dst < -30.0

    recovered_dst = compute_dst_burton_step(
        dst_prev_nt=storm_dst,
        speed_km_s=400.0,
        density_cm3=4.0,
        bz_gsm_nt=3.0,
        dt_hours=2.0,
    )
    assert recovered_dst > storm_dst


def test_evaluate_solar_wind_stream_aggregates_storm_episode() -> None:
    windows = [
        SolarWindWindowInput("2026-12-15T12:00:00Z", 420.0, 5.0, 2.0, 6.0),
        SolarWindWindowInput("2026-12-15T12:15:00Z", 680.0, 15.0, -14.0, 21.0),
        SolarWindWindowInput("2026-12-15T12:30:00Z", 760.0, 16.0, -19.0, 25.0),
    ]
    summary = evaluate_solar_wind_stream(windows, initial_dst_nt=-10.0, dt_hours=0.25)

    assert summary.window_count == 3
    assert summary.peak_dynamic_pressure_npa > 15.0
    assert summary.peak_newell_coupling > 10_000.0
    assert summary.projected_min_dst_nt < -20.0
    assert summary.anomaly_counts_by_kind["southward_bz_reconnection"] == 2
    assert summary.anomaly_counts_by_kind["high_speed_stream"] == 2
    assert len(summary.events) == 8

    with pytest.raises(ValueError):
        evaluate_solar_wind_stream([])
