import pytest

from stpcuq_gkan.noaa_ingester import NoaaSwpcIngester, SolarWindObservation
from stpcuq_gkan.swpc_heatmap_pipeline import (
    build_swpc_heatmap_feed,
    forecast_station_cells_from_solar_wind,
    observation_to_solar_wind_input,
)


def _mock_swpc_fetcher(url: str):
    if url == NoaaSwpcIngester.MAG_5M_URL:
        return [
            ["time_tag", "bx_gsm", "by_gsm", "bz_gsm", "lon_gsm", "lat_gsm", "bt"],
            ["2026-12-03 14:55:00.000", "2.1", "-6.4", "-14.2", "180.0", "-45.0", "15.7"],
            ["2026-12-03 15:00:00.000", "1.8", "-8.0", "-18.5", "185.0", "-52.0", "20.2"],
        ]
    if url == NoaaSwpcIngester.PLASMA_5M_URL:
        return [
            ["time_tag", "density", "speed", "temperature"],
            ["2026-12-03 14:55:00.000", "11.5", "620.0", "185000"],
            ["2026-12-03 15:00:00.000", "14.2", "680.0", "210000"],
        ]
    if url == NoaaSwpcIngester.KP_1M_URL:
        return [
            ["time_tag", "kp"],
            ["2026-12-03 15:00:00.000", "6.33"],
        ]
    raise AssertionError(f"Unexpected URL: {url}")


def test_build_swpc_heatmap_feed_end_to_end():
    feed = build_swpc_heatmap_feed(
        fetch_json=_mock_swpc_fetcher,
        lat_steps=4,
        lon_steps=5,
    )

    assert feed["grid"]["generated_at_utc"] == "2026-12-03 15:00:00.000"
    assert len(feed["grid"]["stations"]) == 6
    assert feed["telemetry_summary"]["observation_count"] == 2
    assert feed["telemetry_summary"]["anomaly_count"] == 2
    assert feed["telemetry_summary"]["latest_kp"] == pytest.approx(6.33)

    surface = feed["surface"]
    assert len(surface["cells"]) == 20
    assert surface["peak_dbdt_nt_min"] > 100.0
    assert surface["elevated_cell_fraction"] > 0.0
    for cell in surface["cells"]:
        assert cell["dbdt_lower_nt_min"] <= cell["dbdt_median_nt_min"] <= cell["dbdt_upper_nt_min"]


def test_build_swpc_heatmap_feed_raises_on_empty_swpc_window():
    def empty_fetcher(_url: str):
        return [["time_tag"]]

    with pytest.raises(ValueError, match="No aligned NOAA SWPC observations"):
        build_swpc_heatmap_feed(fetch_json=empty_fetcher)


def test_observation_clamping_and_forecast_validation_boundaries():
    obs = SolarWindObservation(
        time_tag="2026-12-04 15:00:00.000",
        timestamp_epoch=1796396400.0,
        bx=0.5,
        by=-1.0,
        bz=4.5,
        bt=-2.0,
        speed=0.0,
        density=-3.5,
        temperature=50000.0,
        newell_coupling=0.0,
        is_anomaly=False,
    )
    sw_input = observation_to_solar_wind_input(obs)
    assert sw_input.speed_km_s == pytest.approx(1.0)
    assert sw_input.density_cm3 == pytest.approx(0.0)
    assert sw_input.bt_gsm_nt == pytest.approx(0.0)

    # Northward IMF + zero coupling hits baseline 5.0 * gain and >= 4.0 margin floor
    cells = forecast_station_cells_from_solar_wind(
        sw_input,
        newell_coupling=0.0,
        stations=(("BOU", 40.14, -105.24, 1.0),),
        conformal_half_width_ratio=0.1,
    )
    assert len(cells) == 1
    assert cells[0].dbdt_median_nt_min == pytest.approx(5.0)
    assert cells[0].dbdt_lower_nt_min == pytest.approx(1.0)
    assert cells[0].dbdt_upper_nt_min == pytest.approx(9.0)

    with pytest.raises(ValueError, match="horizon_minutes"):
        forecast_station_cells_from_solar_wind(sw_input, 0.0, horizon_minutes=0)
    with pytest.raises(ValueError, match="conformal_half_width_ratio"):
        forecast_station_cells_from_solar_wind(sw_input, 0.0, conformal_half_width_ratio=-0.05)


def test_build_swpc_heatmap_feed_handles_missing_kp_series():
    def no_kp_fetcher(url: str):
        if url == NoaaSwpcIngester.KP_1M_URL:
            return [["time_tag", "kp"]]
        return _mock_swpc_fetcher(url)

    feed = build_swpc_heatmap_feed(fetch_json=no_kp_fetcher, lat_steps=3, lon_steps=4)
    assert feed["telemetry_summary"]["latest_kp"] is None
    assert len(feed["surface"]["cells"]) == 12
