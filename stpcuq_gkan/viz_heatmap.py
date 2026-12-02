"""2D SVG spatial geomagnetic hazard heatmap and station overlay renderer.

Zero external dependencies beyond the Python standard library.
"""

from __future__ import annotations

from html import escape
from typing import Dict, Sequence

from stpcuq_gkan.dashboard_schema import HazardTier, StationHazardForecastCell
from stpcuq_gkan.spatial_heatmap import RegularHeatmapSurface

_TIER_COLORS: Dict[HazardTier, str] = {
    "nominal": "#0ea5e9",
    "elevated": "#f59e0b",
    "severe": "#f97316",
    "extreme": "#ef4444",
}

_TIER_ORDER: tuple[HazardTier, ...] = ("nominal", "elevated", "severe", "extreme")


def _project_lon_lat(
    lon_deg: float,
    lat_deg: float,
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    *,
    pad_left: int,
    pad_top: int,
    inner_w: int,
    inner_h: int,
) -> tuple[float, float]:
    lon_span = max(1e-6, lon_max - lon_min)
    lat_span = max(1e-6, lat_max - lat_min)
    px = pad_left + ((lon_deg - lon_min) / lon_span) * inner_w
    py = pad_top + (1.0 - (lat_deg - lat_min) / lat_span) * inner_h
    return round(px, 2), round(py, 2)


def render_spatial_heatmap_svg(
    surface: RegularHeatmapSurface,
    stations: Sequence[StationHazardForecastCell] = (),
    *,
    width: int = 800,
    height: int = 420,
    title: str = "Geomagnetic Hazard Spatial Heatmap",
) -> str:
    """Renders a standalone SVG heatmap of interpolated dB/dt tiers and stations."""
    if not surface.latitudes_deg or not surface.longitudes_deg or not surface.cells:
        raise ValueError("surface must contain non-empty latitudes, longitudes, and cells")

    pad_left, pad_right, pad_top, pad_bottom = 58, 28, 52, 54
    inner_w = max(1, width - pad_left - pad_right)
    inner_h = max(1, height - pad_top - pad_bottom)

    lat_min, lat_max = min(surface.latitudes_deg), max(surface.latitudes_deg)
    lon_min, lon_max = min(surface.longitudes_deg), max(surface.longitudes_deg)
    n_lats = len(surface.latitudes_deg)
    n_lons = len(surface.longitudes_deg)

    cell_w = inner_w / max(1, n_lons)
    cell_h = inner_h / max(1, n_lats)

    lat_to_row = {lat: idx for idx, lat in enumerate(sorted(surface.latitudes_deg, reverse=True))}
    lon_to_col = {lon: idx for idx, lon in enumerate(sorted(surface.longitudes_deg))}

    summary_line = (
        f"Peak {surface.peak_dbdt_nt_min:.1f} nT/min · "
        f"Mean CI width {surface.mean_interval_width_nt_min:.1f} nT/min · "
        f"Elevated {surface.elevated_cell_fraction * 100:.1f}%"
    )

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{escape(title)}">',
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#0f172a" />',
        f'  <text x="24" y="26" fill="#f8fafc" font-family="monospace" font-size="13" '
        f'font-weight="bold">{escape(title)}</text>',
        f'  <text x="24" y="42" fill="#94a3b8" font-family="monospace" font-size="10">'
        f"{escape(summary_line)}</text>",
        f'  <rect x="{pad_left}" y="{pad_top}" width="{inner_w}" height="{inner_h}" '
        f'fill="#1e293b" stroke="#334155" stroke-width="1" />',
    ]

    max_width = max(1.0, max(c.dbdt_upper_nt_min - c.dbdt_lower_nt_min for c in surface.cells))
    for cell in surface.cells:
        row = lat_to_row.get(cell.latitude_deg, 0)
        col = lon_to_col.get(cell.longitude_deg, 0)
        x = pad_left + col * cell_w
        y = pad_top + row * cell_h
        fill = _TIER_COLORS.get(cell.hazard_tier, "#0ea5e9")
        ci_width = max(0.0, cell.dbdt_upper_nt_min - cell.dbdt_lower_nt_min)
        # Higher certainty (narrower conformal interval) -> higher opacity
        opacity = max(0.35, min(0.90, 0.90 - 0.45 * (ci_width / max_width)))
        lines.append(
            f'  <rect data-tier="{cell.hazard_tier}" x="{x:.2f}" y="{y:.2f}" '
            f'width="{cell_w + 0.5:.2f}" height="{cell_h + 0.5:.2f}" '
            f'fill="{fill}" fill-opacity="{opacity:.2f}" />'
        )

    for st in stations:
        sx, sy = _project_lon_lat(
            st.longitude_deg,
            st.latitude_deg,
            lon_min,
            lon_max,
            lat_min,
            lat_max,
            pad_left=pad_left,
            pad_top=pad_top,
            inner_w=inner_w,
            inner_h=inner_h,
        )
        lines.append(
            f'  <g data-station="{escape(st.station_code)}">'
            f'<circle cx="{sx}" cy="{sy}" r="5" fill="#f8fafc" stroke="#0f172a" stroke-width="2" />'
            f'<text x="{sx + 7:.1f}" y="{sy + 3:.1f}" fill="#f8fafc" font-family="monospace" '
            f'font-size="10">{escape(st.station_code)} ({st.dbdt_median_nt_min:.0f})</text>'
            f"</g>"
        )

    legend_y = height - 22
    legend_x = pad_left
    for tier in _TIER_ORDER:
        color = _TIER_COLORS[tier]
        lines.append(
            f'  <rect x="{legend_x}" y="{legend_y - 9}" width="10" height="10" rx="2" fill="{color}" />'
        )
        lines.append(
            f'  <text x="{legend_x + 14}" y="{legend_y}" fill="#cbd5e1" '
            f'font-family="monospace" font-size="10">{tier}</text>'
        )
        legend_x += 92

    lines.append(
        f'  <text x="{width - pad_right}" y="{legend_y}" text-anchor="end" fill="#64748b" '
        f'font-family="monospace" font-size="10">'
        f"Lat [{lat_min:.1f}, {lat_max:.1f}] · Lon [{lon_min:.1f}, {lon_max:.1f}]</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines)
