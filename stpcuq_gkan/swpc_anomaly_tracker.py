"""Solar wind magnetospheric coupling, Dst ring-current ODE, and anomaly episode tracker.

Advances `swpc_anomaly_schema.py` with physical space-weather coupling computations
(Newell et al. 2007 dPhi_MP/dt, Burton-McPherron-Russell Dst dynamics) and rolling
SWPC L1 anomaly episode aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from stpcuq_gkan.dashboard_schema import SolarWindWindowInput
from stpcuq_gkan.swpc_anomaly_schema import (
    SolarWindAnomalyEvent,
    SolarWindAnomalyKind,
    SwpcAnomalyThresholds,
    compute_solar_wind_dynamic_pressure_npa,
    detect_solar_wind_anomalies,
)


def compute_newell_coupling_dfdt(
    speed_km_s: float,
    bt_nt: float,
    bz_nt: float,
    by_nt: float | None = None,
) -> float:
    """Computes Newell et al. (2007) magnetopause reconnection coupling rate dPhi_MP/dt.

    Uses transverse IMF magnitude B_T = sqrt(By^2 + Bz^2) and clock angle theta_c = atan2(|By|, Bz).
    When `by_nt` is omitted, derives |By| = sqrt(max(0, bt_nt^2 - bz_nt^2)).
    """
    if speed_km_s <= 0.0 or not math.isfinite(speed_km_s):
        raise ValueError("speed_km_s must be positive and finite")
    if bt_nt < 0.0 or not math.isfinite(bt_nt):
        raise ValueError("bt_nt must be non-negative and finite")
    if not math.isfinite(bz_nt):
        raise ValueError("bz_nt must be finite")

    if by_nt is None:
        resolved_by = math.sqrt(max(0.0, bt_nt * bt_nt - bz_nt * bz_nt))
    else:
        if not math.isfinite(by_nt):
            raise ValueError("by_nt must be finite")
        resolved_by = by_nt

    b_transverse = math.hypot(resolved_by, bz_nt)
    if b_transverse == 0.0:
        return 0.0

    clock_angle = math.atan2(abs(resolved_by), bz_nt)
    sin_half = math.sin(clock_angle / 2.0)
    coupling = (speed_km_s ** (4.0 / 3.0)) * (b_transverse ** (2.0 / 3.0)) * (sin_half ** (8.0 / 3.0))
    return round(coupling, 4)


def compute_dst_burton_step(
    dst_prev_nt: float,
    speed_km_s: float,
    density_cm3: float,
    bz_gsm_nt: float,
    dt_hours: float = 1.0,
    tau_decay_hours: float = 7.7,
) -> float:
    """Integrates one step of the Burton-McPherron-Russell (1975) Dst ring-current ODE.

    Applies electric field injection Q(Ey) for southward IMF (Bz < 0) and exponential
    ring-current recovery with characteristic decay timescale `tau_decay_hours`.
    """
    for name, val in (
        ("dst_prev_nt", dst_prev_nt),
        ("speed_km_s", speed_km_s),
        ("density_cm3", density_cm3),
        ("bz_gsm_nt", bz_gsm_nt),
        ("dt_hours", dt_hours),
        ("tau_decay_hours", tau_decay_hours),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite")
    if dt_hours <= 0.0 or tau_decay_hours <= 0.0:
        raise ValueError("dt_hours and tau_decay_hours must be positive")
    if speed_km_s <= 0.0 or density_cm3 < 0.0:
        raise ValueError("speed_km_s must be positive and density_cm3 non-negative")

    # Dawn-to-dusk solar wind electric field Ey = -V * Bz (mV/m; 1e-3 * km/s * nT = mV/m)
    ey_mv_m = max(0.0, -speed_km_s * bz_gsm_nt * 1e-3)
    # Burton injection coefficient (~ -5.4 nT / (hr * mV/m)) above 0.5 mV/m threshold
    injection_rate_nt_hr = -5.4 * max(0.0, ey_mv_m - 0.5)

    decay_factor = math.exp(-dt_hours / tau_decay_hours)
    dst_next = dst_prev_nt * decay_factor + injection_rate_nt_hr * tau_decay_hours * (1.0 - decay_factor)
    return round(dst_next, 3)


@dataclass(frozen=True, slots=True)
class SolarWindEpisodeSummary:
    """Aggregated physical diagnostics over an ordered sequence of L1 solar wind windows."""

    window_count: int
    peak_dynamic_pressure_npa: float
    peak_newell_coupling: float
    projected_min_dst_nt: float
    anomaly_counts_by_kind: dict[SolarWindAnomalyKind, int]
    events: tuple[SolarWindAnomalyEvent, ...]


def evaluate_solar_wind_stream(
    windows: Sequence[SolarWindWindowInput],
    thresholds: SwpcAnomalyThresholds | None = None,
    initial_dst_nt: float = -10.0,
    dt_hours: float = 0.25,
) -> SolarWindEpisodeSummary:
    """Evaluates L1 solar wind windows for anomalies, peak coupling, and Burton Dst trajectory."""
    if not windows:
        raise ValueError("windows sequence must not be empty")

    cfg = thresholds or SwpcAnomalyThresholds()
    dst_nt = initial_dst_nt
    min_dst = initial_dst_nt
    peak_pdyn = 0.0
    peak_coupling = 0.0
    all_events: list[SolarWindAnomalyEvent] = []
    counts: dict[SolarWindAnomalyKind, int] = {
        "southward_bz_reconnection": 0,
        "high_speed_stream": 0,
        "dynamic_pressure_shock": 0,
        "extreme_imf_magnitude": 0,
    }

    for win in windows:
        p_dyn = compute_solar_wind_dynamic_pressure_npa(win.density_cm3, win.speed_km_s)
        coupling = compute_newell_coupling_dfdt(win.speed_km_s, win.bt_gsm_nt, win.bz_gsm_nt)
        dst_nt = compute_dst_burton_step(
            dst_prev_nt=dst_nt,
            speed_km_s=win.speed_km_s,
            density_cm3=win.density_cm3,
            bz_gsm_nt=win.bz_gsm_nt,
            dt_hours=dt_hours,
        )
        peak_pdyn = max(peak_pdyn, p_dyn)
        peak_coupling = max(peak_coupling, coupling)
        min_dst = min(min_dst, dst_nt)

        detected = detect_solar_wind_anomalies(win, cfg)
        for ev in detected:
            counts[ev.kind] += 1
            all_events.append(ev)

    return SolarWindEpisodeSummary(
        window_count=len(windows),
        peak_dynamic_pressure_npa=round(peak_pdyn, 3),
        peak_newell_coupling=round(peak_coupling, 4),
        projected_min_dst_nt=round(min_dst, 3),
        anomaly_counts_by_kind=counts,
        events=tuple(all_events),
    )
