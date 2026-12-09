"""2D SVG benchmark leaderboard, ONNX export parity, and conformal calibration visualizer.

Zero external dependencies beyond the Python standard library.
"""

from __future__ import annotations

from html import escape
from typing import Dict, Optional, Sequence

from stpcuq_gkan.export_benchmark_schema import (
    BenchmarkLeaderboardSnapshot,
    ExportVerificationReport,
    ModelFamily,
)

_FAMILY_COLORS: Dict[ModelFamily, str] = {
    "st_pc_uq_gkan": "#22d3ee",
    "transformer": "#38bdf8",
    "gcn": "#818cf8",
    "lstm": "#f59e0b",
    "persistence": "#94a3b8",
}


def render_benchmark_calibration_svg(
    snapshot: BenchmarkLeaderboardSnapshot,
    calibration_curve: Sequence[tuple[float, float, float]],
    *,
    export_report: Optional[ExportVerificationReport] = None,
    width: int = 920,
    height: int = 380,
    title: str = "ST-PC-UQ-GKAN Benchmark & Conformal Calibration",
) -> str:
    """Renders a dual-panel SVG leaderboard + conformal reliability diagram."""
    if not calibration_curve:
        raise ValueError("calibration_curve must contain at least one (nominal, empirical, err) point")

    pad_x = 24
    header_h = 58
    footer_h = 28
    gap = 28
    panel_w = (width - pad_x * 2 - gap) / 2.0
    panel_h = height - header_h - footer_h - 10

    ranked = snapshot.ranked_by_nse()
    max_rmse = max(1e-6, max(e.rmse_nt_min for e in ranked))

    badge_text = "BENCHMARK ONLY"
    badge_color = "#38bdf8"
    if export_report is not None:
        badge_text = "EXPORT READY" if export_report.release_ready else "PARITY CHECK"
        badge_color = "#10b981" if export_report.release_ready else "#f59e0b"

    export_summary = (
        f" · {export_report.config.export_format.upper()} ({export_report.config.precision}) "
        f"p95={export_report.measured_p95_latency_ms:.1f}ms "
        f"max_diff={export_report.max_abs_diff:.2e}"
        if export_report is not None
        else ""
    )

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{escape(title)}">',
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#0f172a" />',
        f'  <text x="{pad_x}" y="25" fill="#f8fafc" font-family="monospace" font-size="14" '
        f'font-weight="bold">{escape(title)}</text>',
        f'  <text x="{pad_x}" y="44" fill="#94a3b8" font-family="monospace" font-size="11">'
        f'Suite {escape(snapshot.benchmark_id)} · target coverage '
        f'{snapshot.target_coverage * 100:.0f}%{escape(export_summary)}</text>',
        f'  <rect x="{width - pad_x - 122}" y="14" width="122" height="24" rx="6" '
        f'fill="{badge_color}" fill-opacity="0.18" stroke="{badge_color}" stroke-width="1.2" />',
        f'  <text x="{width - pad_x - 61}" y="30" text-anchor="middle" fill="{badge_color}" '
        f'font-family="monospace" font-size="11" font-weight="bold">{badge_text}</text>',
    ]

    # Left panel: Model leaderboard ranked by NSE
    lx, ly = float(pad_x), float(header_h)
    lines.extend(
        [
            f'  <rect x="{lx:.1f}" y="{ly:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" '
            f'rx="8" fill="#111827" stroke="#334155" stroke-width="1.2" />',
            f'  <text x="{lx + 12:.1f}" y="{ly + 20:.1f}" fill="#38bdf8" font-family="monospace" '
            f'font-size="11" font-weight="bold">Baseline NSE &amp; RMSE Comparison</text>',
        ]
    )

    row_area_top = ly + 34.0
    row_step = min(46.0, (panel_h - 46.0) / max(1, len(ranked)))
    bar_max_w = max(40.0, panel_w - 170.0)
    for idx, entry in enumerate(ranked):
        ry = row_area_top + idx * row_step
        color = _FAMILY_COLORS.get(entry.family, "#94a3b8")
        nse_clamped = min(1.0, max(0.05, entry.nse_skill))
        bar_w = round(nse_clamped * bar_max_w, 1)
        cov_ok = entry.empirical_coverage >= (snapshot.target_coverage - 0.03)
        cov_tag = "OK" if cov_ok else "LOW"
        lines.append(
            f'  <text x="{lx + 12:.1f}" y="{ry + 12:.1f}" fill="#e2e8f0" font-family="monospace" '
            f'font-size="10.5">{escape(entry.model_name[:18])}</text>'
        )
        lines.append(
            f'  <rect x="{lx + 148:.1f}" y="{ry + 2:.1f}" width="{bar_max_w:.1f}" height="13" '
            f'rx="3" fill="#1e293b" />'
        )
        lines.append(
            f'  <rect x="{lx + 148:.1f}" y="{ry + 2:.1f}" width="{bar_w:.1f}" height="13" '
            f'rx="3" fill="{color}" fill-opacity="0.88" />'
        )
        rmse_pct = (entry.rmse_nt_min / max_rmse) * 100.0
        lines.append(
            f'  <text x="{lx + 148:.1f}" y="{ry + 28:.1f}" fill="#94a3b8" font-family="monospace" '
            f'font-size="9.5">NSE {entry.nse_skill:.2f} · RMSE {entry.rmse_nt_min:.1f} nT/min '
            f'({rmse_pct:.0f}% max) · Cov {entry.empirical_coverage * 100:.0f}% [{cov_tag}]</text>'
        )

    # Right panel: Conformal Calibration Reliability Curve
    rx, ry = float(pad_x + panel_w + gap), float(header_h)
    lines.extend(
        [
            f'  <rect x="{rx:.1f}" y="{ry:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" '
            f'rx="8" fill="#111827" stroke="#334155" stroke-width="1.2" />',
            f'  <text x="{rx + 12:.1f}" y="{ry + 20:.1f}" fill="#34d399" font-family="monospace" '
            f'font-size="11" font-weight="bold">Conformal Calibration Reliability</text>',
        ]
    )

    plot_l = rx + 46.0
    plot_r = rx + panel_w - 22.0
    plot_t = ry + 36.0
    plot_b = ry + panel_h - 32.0
    plot_w = max(10.0, plot_r - plot_l)
    plot_h = max(10.0, plot_b - plot_t)

    # Ideal y = x diagonal
    lines.append(
        f'  <line x1="{plot_l:.1f}" y1="{plot_b:.1f}" x2="{plot_r:.1f}" y2="{plot_t:.1f}" '
        f'stroke="#64748b" stroke-width="1.4" stroke-dasharray="5 4" />'
    )
    lines.append(
        f'  <rect x="{plot_l:.1f}" y="{plot_t:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" '
        f'fill="none" stroke="#334155" stroke-width="1" />'
    )

    sorted_curve = sorted(calibration_curve, key=lambda pt: pt[0])
    curve_pts: list[str] = []
    for nom, emp, _err in sorted_curve:
        px = round(plot_l + min(1.0, max(0.0, nom)) * plot_w, 1)
        py = round(plot_b - min(1.0, max(0.0, emp)) * plot_h, 1)
        curve_pts.append(f"{px},{py}")

    if len(curve_pts) >= 2:
        lines.append(
            f'  <polyline points="{" ".join(curve_pts)}" fill="none" stroke="#22d3ee" '
            f'stroke-width="2.4" stroke-linejoin="round" />'
        )

    for nom, emp, err in sorted_curve:
        px = round(plot_l + min(1.0, max(0.0, nom)) * plot_w, 1)
        py = round(plot_b - min(1.0, max(0.0, emp)) * plot_h, 1)
        dot_color = "#10b981" if abs(err) <= 0.04 else "#f59e0b"
        lines.append(
            f'  <circle cx="{px}" cy="{py}" r="4.2" fill="{dot_color}" '
            f'stroke="#0f172a" stroke-width="1.2" />'
        )

    mean_abs_err = sum(abs(pt[2]) for pt in sorted_curve) / len(sorted_curve)
    lines.append(
        f'  <text x="{plot_l:.1f}" y="{plot_b + 18:.1f}" fill="#94a3b8" font-family="monospace" '
        f'font-size="9.5">Nominal Coverage (0 → 1) · Mean |cal error| = {mean_abs_err:.3f}</text>'
    )
    lines.append(
        f'  <text x="{pad_x}" y="{height - 10}" fill="#94a3b8" font-family="monospace" '
        f'font-size="10.5">{len(ranked)} model(s) evaluated · '
        f'{len(snapshot.well_calibrated_entries())} well-calibrated at '
        f'{snapshot.target_coverage * 100:.0f}% target</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)
