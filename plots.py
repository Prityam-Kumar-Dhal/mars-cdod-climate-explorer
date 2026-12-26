"""Publication-grade Matplotlib (300 DPI PNG export) and interactive Plotly visualizations
for Martian CDOD meteorological & climate-science diagnostics.
"""

from __future__ import annotations

import io
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from data_loader import GDS_YEARS, SOLS_PER_MY, VariableMeta

# Publication-grade global Matplotlib styling
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.linewidth": 1.3,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "mathtext.default": "regular",
})

GDS_COLORS = {
    25: "#D62728",  # Crimson (MY25 2001 GDS)
    28: "#FF7F0E",  # Amber-Orange (MY28 2007 GDS)
    34: "#9400D3",  # Deep Violet (MY34 2018 GDS)
}
NON_GDS_PALETTE = [
    "#1F77B4", "#2CA02C", "#17BECF", "#8C564B", "#7F7F7F",
    "#BCBD22", "#E377C2", "#393B79", "#637939", "#8C6D31",
]


def _style_axes(ax: mpl.axes.Axes, grid: bool = False) -> None:
    """Apply consistent bold tick marks, labels, and spine formatting."""
    ax.tick_params(axis="both", which="major", labelsize=10, width=1.2, length=5)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight("bold")
    if grid:
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#888888")
    for spine in ax.spines.values():
        spine.set_linewidth(1.25)


def fig_to_png_bytes(fig: mpl.figure.Figure, dpi: int = 300) -> bytes:
    """Render a Matplotlib figure to high-resolution PNG bytes (default 300 DPI)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    return buf.getvalue()


def _colorbar_bold(fig: mpl.figure.Figure, mappable, ax, label: str, orientation: str = "vertical"):
    cbar = fig.colorbar(mappable, ax=ax, orientation=orientation, pad=0.025, fraction=0.042)
    cbar.set_label(label, fontweight="bold", fontsize=10.5)
    cbar.ax.tick_params(labelsize=9.5, width=1.1)
    for t in cbar.ax.get_yticklabels() + cbar.ax.get_xticklabels():
        t.set_fontweight("bold")
    return cbar


def _add_geo_ticks(ax: mpl.axes.Axes, lons: np.ndarray, lats: np.ndarray) -> None:
    lon_ticks = np.arange(-180, 181, 60)
    lon_ticks = lon_ticks[(lon_ticks >= np.floor(lons.min()) - 3) & (lon_ticks <= np.ceil(lons.max()) + 3)]
    lat_ticks = np.arange(-90, 91, 30)
    lat_ticks = lat_ticks[(lat_ticks >= np.floor(lats.min()) - 3) & (lat_ticks <= np.ceil(lats.max()) + 3)]
    if len(lon_ticks) >= 2:
        ax.set_xticks(lon_ticks)
    if len(lat_ticks) >= 2:
        ax.set_yticks(lat_ticks)


# ==============================================================================
# TAB 1: Spatial Map Viewer & Reliability
# ==============================================================================

def plotly_spatial_map(
    field2d: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    meta: VariableMeta,
    title: str,
    rel2d: Optional[np.ndarray] = None,
    centroid: Optional[Dict[str, float]] = None,
    is_anomaly: bool = False,
    color_label: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> go.Figure:
    """Interactive Plotly equirectangular map with hover readout for value and reliability."""
    cmap = "RdBu_r" if is_anomaly else meta.cmap
    clabel = color_label or f"{meta.short_label} ({meta.units})"
    custom = None
    hover = "<b>Lon:</b> %{x:.1f}°E<br><b>Lat:</b> %{y:.1f}°N<br><b>Value:</b> %{z:.4f}"
    if rel2d is not None and rel2d.shape == field2d.shape:
        custom = np.expand_dims(rel2d, axis=-1)
        hover += "<br><b>cdodrel:</b> %{customdata[0]:.3f}"
    hover += "<extra></extra>"

    hm_kwargs: Dict[str, object] = dict(
        z=field2d,
        x=lons,
        y=lats,
        colorscale="RdBu_r" if is_anomaly else _mpl_to_plotly_cmap(cmap),
        colorbar=dict(title=dict(text=clabel, font=dict(size=12))),
        hovertemplate=hover,
        zmid=0.0 if is_anomaly else None,
    )
    if custom is not None:
        hm_kwargs["customdata"] = custom
    if vmin is not None:
        hm_kwargs["zmin"] = vmin
    if vmax is not None:
        hm_kwargs["zmax"] = vmax

    fig = go.Figure()
    fig.add_trace(go.Heatmap(**hm_kwargs))

    if centroid is not None:
        fig.add_trace(
            go.Scatter(
                x=[centroid["lon_c"]],
                y=[centroid["lat_c"]],
                mode="markers+text",
                marker=dict(
                    symbol="star",
                    size=16,
                    color="#00FFFF",
                    line=dict(color="#000000", width=1.8),
                ),
                text=[f"Centroid ({centroid['lat_c']:.1f}°, {centroid['lon_c']:.1f}°)"],
                textposition="top center",
                textfont=dict(color="#FFFFFF", size=11),
                name="Dust Centroid",
                hovertemplate=(
                    "<b>Dust Storm Centroid</b><br>"
                    f"Lat: {centroid['lat_c']:.2f}°N<br>"
                    f"Lon: {centroid['lon_c']:.2f}°E<br>"
                    f"Peak: {centroid['peak']:.3f}<br>"
                    f"Pixels ≥ thresh: {centroid['n_pixels']}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        xaxis=dict(title="Longitude (°E)", ticks="outside", constrain="domain"),
        yaxis=dict(title="Latitude (°N)", ticks="outside", scaleanchor="x", scaleratio=1),
        margin=dict(l=55, r=25, t=50, b=50),
        height=440,
        template="plotly_dark",
    )
    return fig


def _mpl_to_plotly_cmap(name: str) -> str:
    mapping = {
        "inferno": "Inferno",
        "magma": "Magma",
        "viridis": "Viridis",
        "cividis": "Cividis",
        "RdBu_r": "RdBu",
    }
    return mapping.get(name, "Inferno")


def mpl_spatial_map(
    field2d: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    meta: VariableMeta,
    title: str,
    subtitle: str = "",
    rel2d: Optional[np.ndarray] = None,
    rel_mode: str = "none",  # 'none', 'side_by_side', 'contour', 'hatch'
    rel_thresh: float = 0.5,
    centroid: Optional[Dict[str, float]] = None,
    is_anomaly: bool = False,
    color_label: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> mpl.figure.Figure:
    """Publication-grade Matplotlib global map with optional reliability overlay and centroid."""
    cmap = "RdBu_r" if is_anomaly else meta.cmap
    clabel = color_label or f"{meta.short_label} [{meta.units}]"

    if is_anomaly:
        abs_max = float(np.nanmax(np.abs(field2d))) if np.any(np.isfinite(field2d)) else 1.0
        abs_max = max(abs_max, 1e-6)
        vmin_use = -abs_max if vmin is None else vmin
        vmax_use = abs_max if vmax is None else vmax
    else:
        vmin_use = vmin
        vmax_use = vmax

    if rel_mode == "side_by_side" and rel2d is not None:
        fig, (ax, ax_r) = plt.subplots(1, 2, figsize=(13.5, 4.9), constrained_layout=True)
    else:
        fig, ax = plt.subplots(1, 1, figsize=(9.6, 5.0), constrained_layout=True)
        ax_r = None

    mesh = ax.pcolormesh(lons, lats, field2d, cmap=cmap, vmin=vmin_use, vmax=vmax_use, shading="auto")
    _colorbar_bold(fig, mesh, ax, clabel)

    if rel2d is not None and rel_mode == "contour":
        levels = np.linspace(0.3, 0.9, 4)
        cs = ax.contour(lons, lats, rel2d, levels=levels, colors="cyan", linewidths=1.0, alpha=0.85)
        ax.clabel(cs, inline=True, fontsize=8, fmt="%.1f")
    elif rel2d is not None and rel_mode == "hatch":
        low_conf = np.where(rel2d < max(rel_thresh, 0.5), 1.0, np.nan)
        if np.any(np.isfinite(low_conf)):
            ax.contourf(
                lons, lats, np.nan_to_num(low_conf, nan=0.0),
                levels=[0.5, 1.5], colors=["none"], hatches=["///"], alpha=0.65,
            )
            patch = mpatches.Patch(facecolor="none", edgecolor="black", hatch="///",
                                   label=f"cdodrel < {max(rel_thresh, 0.5):.2f}")
            ax.legend(handles=[patch], loc="lower left", fontsize=8.5, framealpha=0.9)

    if centroid is not None:
        ax.scatter(
            centroid["lon_c"], centroid["lat_c"],
            s=190, marker="*", facecolor="#00FFFF", edgecolor="black", linewidth=1.2, zorder=8,
            label=f"Centroid ({centroid['lat_c']:.1f}°N, {centroid['lon_c']:.1f}°E)",
        )
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.88)

    ax.set_xlabel("Longitude (°E)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Latitude (°N)", fontsize=11, fontweight="bold")
    full_title = title if not subtitle else f"{title}\n{subtitle}"
    ax.set_title(full_title, fontsize=12.5, fontweight="bold", pad=8)
    _add_geo_ticks(ax, lons, lats)
    _style_axes(ax, grid=True)
    ax.set_aspect("equal", adjustable="box")

    if ax_r is not None and rel2d is not None:
        mr = ax_r.pcolormesh(lons, lats, rel2d, cmap="viridis", vmin=0.25, vmax=1.0, shading="auto")
        _colorbar_bold(fig, mr, ax_r, "Kriging Reliability (cdodrel) [1]")
        ax_r.set_xlabel("Longitude (°E)", fontsize=11, fontweight="bold")
        ax_r.set_ylabel("Latitude (°N)", fontsize=11, fontweight="bold")
        ax_r.set_title("Kriging Reliability Field (cdodrel)", fontsize=12.5, fontweight="bold", pad=8)
        _add_geo_ticks(ax_r, lons, lats)
        _style_axes(ax_r, grid=True)
        ax_r.set_aspect("equal", adjustable="box")

    return fig


# ==============================================================================
# TAB 2: Hovmöller & Meridional/Zonal Profiles
# ==============================================================================

def mpl_hovmoller(
    grid: np.ndarray,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    x_label: str,
    y_label: str,
    cbar_label: str,
    title: str,
    cmap: str = "inferno",
    y_ticks: Optional[Sequence[float]] = None,
    x_ticks: Optional[Sequence[float]] = None,
) -> mpl.figure.Figure:
    """Publication-grade Hovmöller diagram (Time/Ls vs Lat or Lon)."""
    fig, ax = plt.subplots(figsize=(10.5, 4.7), constrained_layout=True)
    mesh = ax.pcolormesh(x_vals, y_vals, grid.T, cmap=cmap, shading="auto")
    _colorbar_bold(fig, mesh, ax, cbar_label)
    ax.set_xlabel(x_label, fontsize=11, fontweight="bold")
    ax.set_ylabel(y_label, fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=8)
    if x_ticks is not None:
        ax.set_xticks(x_ticks)
    if y_ticks is not None:
        ax.set_yticks(y_ticks)
    _style_axes(ax, grid=True)
    return fig


def mpl_zonal_meridional_profiles(
    lats: np.ndarray,
    zonal_mean: np.ndarray,
    zonal_std: np.ndarray,
    lons: np.ndarray,
    merid_mean: np.ndarray,
    merid_std: np.ndarray,
    meta: VariableMeta,
    title_prefix: str,
    per_my_zonal: Optional[Dict[int, np.ndarray]] = None,
    per_my_merid: Optional[Dict[int, np.ndarray]] = None,
) -> mpl.figure.Figure:
    """Two-panel zonal (vs Lat) and meridional (vs Lon) profiles with ±1σ spread envelope."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), constrained_layout=True)

    # Zonal mean vs Latitude
    ax1.fill_between(
        lats, zonal_mean - zonal_std, zonal_mean + zonal_std,
        color="#D95F02", alpha=0.22, label="Composite ±1σ",
    )
    if per_my_zonal:
        for i, (my, prof) in enumerate(sorted(per_my_zonal.items())):
            col = GDS_COLORS.get(my, NON_GDS_PALETTE[i % len(NON_GDS_PALETTE)])
            lw = 2.0 if my in GDS_YEARS else 1.15
            alpha = 0.95 if my in GDS_YEARS else 0.55
            ax1.plot(lats, prof, color=col, lw=lw, alpha=alpha, label=f"MY{my}")
    ax1.plot(lats, zonal_mean, color="#111111", lw=2.4, label="Mean Profile")
    ax1.set_xlabel("Latitude (°N)", fontsize=11, fontweight="bold")
    ax1.set_ylabel(f"{meta.short_label} [{meta.units}]", fontsize=11, fontweight="bold")
    ax1.set_title(f"{title_prefix} — Zonal Mean Profile", fontsize=12, fontweight="bold")
    _style_axes(ax1, grid=True)
    ax1.legend(fontsize=8.2, ncol=2, framealpha=0.9)

    # Meridional mean vs Longitude
    ax2.fill_between(
        lons, merid_mean - merid_std, merid_mean + merid_std,
        color="#1F77B4", alpha=0.22, label="Composite ±1σ",
    )
    if per_my_merid:
        for i, (my, prof) in enumerate(sorted(per_my_merid.items())):
            col = GDS_COLORS.get(my, NON_GDS_PALETTE[i % len(NON_GDS_PALETTE)])
            lw = 2.0 if my in GDS_YEARS else 1.15
            alpha = 0.95 if my in GDS_YEARS else 0.55
            ax2.plot(lons, prof, color=col, lw=lw, alpha=alpha, label=f"MY{my}")
    ax2.plot(lons, merid_mean, color="#111111", lw=2.4, label="Mean Profile")
    ax2.set_xlabel("Longitude (°E)", fontsize=11, fontweight="bold")
    ax2.set_ylabel(f"{meta.short_label} [{meta.units}]", fontsize=11, fontweight="bold")
    ax2.set_title(f"{title_prefix} — Meridional Mean Profile", fontsize=12, fontweight="bold")
    _style_axes(ax2, grid=True)
    ax2.legend(fontsize=8.2, ncol=2, framealpha=0.9)
    return fig


# ==============================================================================
# TAB 3: Time Series, Climatology & GDS Tracking
# ==============================================================================

def plotly_timeseries(
    x_vals: np.ndarray,
    stats_ts: Dict[str, np.ndarray],
    x_label: str,
    meta: VariableMeta,
    title: str,
    show_max: bool = True,
    show_p95: bool = True,
    clim_mean: Optional[np.ndarray] = None,
    clim_std: Optional[np.ndarray] = None,
    gds_spans: Optional[List[Tuple[float, float, str]]] = None,
) -> go.Figure:
    """Interactive Plotly time series for area-weighted Mean, P95, Max, and climatology."""
    fig = go.Figure()

    if gds_spans:
        for x0, x1, lbl in gds_spans:
            fig.add_vrect(
                x0=x0, x1=x1, fillcolor="rgba(255, 80, 40, 0.16)",
                line_width=0, annotation_text=lbl, annotation_position="top left",
                annotation_font=dict(size=10, color="#FF9980"),
            )

    if clim_mean is not None and clim_std is not None:
        fig.add_trace(go.Scatter(
            x=np.concatenate([x_vals, x_vals[::-1]]),
            y=np.concatenate([clim_mean + clim_std, (clim_mean - clim_std)[::-1]]),
            fill="toself", fillcolor="rgba(160, 180, 210, 0.22)",
            line=dict(color="rgba(0,0,0,0)"), name="Clim ±1σ", hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=x_vals, y=clim_mean, mode="lines",
            line=dict(color="#A0B4D2", width=1.6, dash="dash"), name="MY24–36 Clim Mean",
        ))

    if show_max:
        fig.add_trace(go.Scatter(
            x=x_vals, y=stats_ts["max"], mode="lines",
            line=dict(color="#FF6B4A", width=1.3), name="Spatial Max",
        ))
    if show_p95:
        fig.add_trace(go.Scatter(
            x=x_vals, y=stats_ts["p95"], mode="lines",
            line=dict(color="#FFB347", width=1.6), name="95th Percentile",
        ))
    fig.add_trace(go.Scatter(
        x=x_vals, y=stats_ts["mean"], mode="lines",
        line=dict(color="#38BDF8", width=2.4), name="cos(lat)-weighted Mean",
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        xaxis=dict(title=x_label, ticks="outside"),
        yaxis=dict(title=f"{meta.short_label} ({meta.units})", ticks="outside"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=55, r=20, t=65, b=50),
        height=410,
        template="plotly_dark",
    )
    return fig


def mpl_climatology_overlay(
    bin_centers: np.ndarray,
    ts_mean: np.ndarray,
    ts_std: np.ndarray,
    ts_min: np.ndarray,
    ts_max: np.ndarray,
    overlays: Dict[int, Tuple[np.ndarray, np.ndarray]],
    meta: VariableMeta,
    title: str,
) -> mpl.figure.Figure:
    """Publication-grade Ls climatology envelope (±1σ, min/max) with MY overlays."""
    fig, ax = plt.subplots(figsize=(10.5, 4.9), constrained_layout=True)

    ax.fill_between(bin_centers, ts_min, ts_max, color="#CBD5E1", alpha=0.45, label="MY24–MY36 Min–Max")
    ax.fill_between(
        bin_centers, ts_mean - ts_std, ts_mean + ts_std,
        color="#64748B", alpha=0.32, label="MY24–MY36 ±1σ",
    )
    ax.plot(bin_centers, ts_mean, color="#0F172A", lw=2.4, linestyle="--", label="Climatology Mean")

    for i, (my, (ls_arr, val_arr)) in enumerate(sorted(overlays.items())):
        order = np.argsort(ls_arr)
        is_gds = my in GDS_YEARS
        col = GDS_COLORS.get(my, NON_GDS_PALETTE[i % len(NON_GDS_PALETTE)])
        lw = 2.4 if is_gds else 1.4
        tag = f"MY{my} (GDS)" if is_gds else f"MY{my}"
        ax.plot(ls_arr[order], val_arr[order], color=col, lw=lw, label=tag, zorder=5 if is_gds else 3)

    ax.set_xlim(0, 360)
    ax.set_xticks(np.arange(0, 361, 45))
    ax.set_xlabel("Solar Longitude Ls (°)", fontsize=11, fontweight="bold")
    ax.set_ylabel(f"{meta.short_label} [{meta.units}]", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=8)
    _style_axes(ax, grid=True)
    ax.legend(loc="upper left", fontsize=8.8, ncol=3, framealpha=0.92)
    return fig


def mpl_zscore_anomaly(
    x_vals: np.ndarray,
    zscore: np.ndarray,
    x_label: str,
    title: str,
    gds_spans: Optional[List[Tuple[float, float, str]]] = None,
) -> mpl.figure.Figure:
    """Publication-grade Z-score standardized anomaly curve with shaded GDS periods."""
    fig, ax = plt.subplots(figsize=(10.5, 4.3), constrained_layout=True)

    if gds_spans:
        for x0, x1, lbl in gds_spans:
            ax.axvspan(x0, x1, color="#DC2626", alpha=0.14, zorder=0)
            ax.text(0.5 * (x0 + x1), 0.96, lbl, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8.5, fontweight="bold", color="#991B1B")

    ax.axhline(0.0, color="#111111", lw=1.2)
    ax.axhline(2.0, color="#B91C1C", lw=1.0, ls=":", label="±2σ threshold")
    ax.axhline(-2.0, color="#1D4ED8", lw=1.0, ls=":")

    pos = np.where(zscore >= 0, zscore, np.nan)
    neg = np.where(zscore <= 0, zscore, np.nan)
    ax.fill_between(x_vals, 0, pos, color="#DC2626", alpha=0.42, label="Positive anomaly")
    ax.fill_between(x_vals, 0, neg, color="#2563EB", alpha=0.42, label="Negative anomaly")
    ax.plot(x_vals, zscore, color="#0F172A", lw=1.15)

    ax.set_xlabel(x_label, fontsize=11, fontweight="bold")
    ax.set_ylabel("Standardized Anomaly (Z-score) [σ]", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=8)
    _style_axes(ax, grid=True)
    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.92)
    return fig


# ==============================================================================
# TAB 4: Statistical Distributions & Persistence
# ==============================================================================

def mpl_distributions_panel(
    sample_vals: np.ndarray,
    meta: VariableMeta,
    title_prefix: str,
    my_groups: Optional[Dict[int, np.ndarray]] = None,
) -> mpl.figure.Figure:
    """Four-panel distribution diagnostic: PDF/KDE, Empirical CDF, Q-Q plot, Violin/Box by MY."""
    clean = np.asarray(sample_vals, dtype=np.float64)
    clean = clean[np.isfinite(clean)]

    # Cap KDE/Q-Q subsampling for speed when inspecting full 13-year cube
    rng = np.random.default_rng(42)
    sub = rng.choice(clean, size=15000, replace=False) if clean.size > 15000 else clean

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)
    ax_pdf, ax_cdf, ax_qq, ax_vio = axes.ravel()

    # 1. PDF + KDE
    ax_pdf.hist(sub, bins=45, density=True, color="#3B82F6", alpha=0.45, edgecolor="#1E3A8A", lw=0.6)
    if sub.size > 10 and np.std(sub) > 1e-12:
        kde = stats.gaussian_kde(sub)
        xs = np.linspace(sub.min(), sub.max(), 250)
        ax_pdf.plot(xs, kde(xs), color="#B91C1C", lw=2.2, label="KDE")
        mu, sd = np.mean(sub), np.std(sub, ddof=1)
        ax_pdf.plot(xs, stats.norm.pdf(xs, mu, sd), color="#0F172A", lw=1.6, ls="--", label="Gaussian Fit")
        ax_pdf.legend(fontsize=8.8)
    ax_pdf.set_xlabel(f"{meta.short_label} [{meta.units}]", fontsize=10.5, fontweight="bold")
    ax_pdf.set_ylabel("Probability Density", fontsize=10.5, fontweight="bold")
    ax_pdf.set_title("PDF & Kernel Density Estimate", fontsize=11.5, fontweight="bold")
    _style_axes(ax_pdf, grid=True)

    # 2. Empirical CDF
    sorted_s = np.sort(sub)
    cdf_y = np.arange(1, len(sorted_s) + 1) / len(sorted_s)
    ax_cdf.plot(sorted_s, cdf_y, color="#0D9488", lw=2.2, label="Empirical CDF")
    if sub.size > 10 and np.std(sub) > 1e-12:
        mu, sd = np.mean(sub), np.std(sub, ddof=1)
        ax_cdf.plot(sorted_s, stats.norm.cdf(sorted_s, mu, sd), color="#111111", ls="--", lw=1.5, label="Gaussian CDF")
    ax_cdf.axhline(0.95, color="#DC2626", ls=":", lw=1.1, label="P95")
    ax_cdf.set_xlabel(f"{meta.short_label} [{meta.units}]", fontsize=10.5, fontweight="bold")
    ax_cdf.set_ylabel("Cumulative Probability", fontsize=10.5, fontweight="bold")
    ax_cdf.set_title("Empirical Cumulative Distribution (CDF)", fontsize=11.5, fontweight="bold")
    ax_cdf.legend(fontsize=8.8)
    _style_axes(ax_cdf, grid=True)

    # 3. Q-Q Plot vs Gaussian
    if sub.size > 10:
        qq_sub = rng.choice(sub, size=3000, replace=False) if sub.size > 3000 else sub
        (osm, osr), (slope, intercept, r_val) = stats.probplot(qq_sub, dist="norm")
        ax_qq.scatter(osm, osr, s=14, color="#6366F1", alpha=0.55, edgecolors="none")
        line_x = np.array([osm.min(), osm.max()])
        ax_qq.plot(line_x, slope * line_x + intercept, color="#DC2626", lw=2.0, label=f"Gaussian Ref (R²={r_val**2:.3f})")
        ax_qq.legend(fontsize=8.8)
    ax_qq.set_xlabel("Theoretical Normal Quantiles [σ]", fontsize=10.5, fontweight="bold")
    ax_qq.set_ylabel(f"Sample Quantiles [{meta.units}]", fontsize=10.5, fontweight="bold")
    ax_qq.set_title("Normal Q-Q Plot (Heavy-Tail Diagnostic)", fontsize=11.5, fontweight="bold")
    _style_axes(ax_qq, grid=True)

    # 4. Violin + Box plot across Martian Years
    if my_groups and len(my_groups) >= 1:
        keys = sorted(my_groups.keys())
        data_list = [my_groups[k][np.isfinite(my_groups[k])] for k in keys]
        positions = np.arange(1, len(keys) + 1)
        vp = ax_vio.violinplot(data_list, positions=positions, showmeans=False, showmedians=False, showextrema=False, widths=0.72)
        for body, my_k in zip(vp["bodies"], keys):
            body.set_facecolor(GDS_COLORS.get(my_k, "#60A5FA"))
            body.set_edgecolor("#1E293B")
            body.set_alpha(0.65)
        ax_vio.boxplot(
            data_list, positions=positions, widths=0.22, patch_artist=True,
            boxprops=dict(facecolor="white", alpha=0.85, linewidth=1.1),
            medianprops=dict(color="#111111", linewidth=1.8),
            showfliers=False,
        )
        ax_vio.set_xticks(positions)
        ax_vio.set_xticklabels([f"MY{k}" for k in keys], rotation=35 if len(keys) > 6 else 0)
        ax_vio.set_title("Distribution by Martian Year (GDS Highlighted)", fontsize=11.5, fontweight="bold")
    else:
        ax_vio.boxplot(sub, vert=True, widths=0.4, patch_artist=True, boxprops=dict(facecolor="#93C5FD"))
        ax_vio.set_xticks([1])
        ax_vio.set_xticklabels([title_prefix])
        ax_vio.set_title("Sample Box Plot", fontsize=11.5, fontweight="bold")
    ax_vio.set_ylabel(f"{meta.short_label} [{meta.units}]", fontsize=10.5, fontweight="bold")
    _style_axes(ax_vio, grid=True)

    fig.suptitle(f"{title_prefix} — Statistical Distributions ({meta.short_label})", fontsize=14, fontweight="bold")
    return fig


def mpl_acf_pacf(res: Dict[str, np.ndarray], title: str) -> mpl.figure.Figure:
    """Two-panel ACF and PACF persistence diagnostic with 95% confidence bands."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)
    lags = res["lags"]
    ci = res["ci_95"]

    for ax, key, lbl in [(ax1, "acf", "Autocorrelation (ACF)"), (ax2, "pacf", "Partial Autocorrelation (PACF)")]:
        vals = res[key]
        ax.axhline(0, color="#111111", lw=1.0)
        ax.fill_between(lags, -ci, ci, color="#94A3B8", alpha=0.28, label="95% Confidence Band")
        ax.axhline(ci, color="#DC2626", ls="--", lw=0.9)
        ax.axhline(-ci, color="#DC2626", ls="--", lw=0.9)
        markerline, stemlines, _ = ax.stem(lags, vals, linefmt="#1D4ED8", markerfmt="o", basefmt=" ")
        markerline.set_markersize(4.0)
        stemlines.set_linewidth(1.3)
        ax.set_xlabel("Lag [sols]", fontsize=11, fontweight="bold")
        ax.set_ylabel(lbl, fontsize=11, fontweight="bold")
        ax.set_ylim(-0.45, 1.08)
        ax.set_title(lbl, fontsize=12, fontweight="bold")
        _style_axes(ax, grid=True)
        ax.legend(loc="upper right", fontsize=8.5)

    ef = int(res["efolding_sols"])
    if ef > 0:
        ax1.axvline(ef, color="#D97706", ls=":", lw=1.6)
        ax1.text(ef + 0.8, 0.85, f"e-fold ≈ {ef} sols", color="#B45309", fontsize=9, fontweight="bold")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    return fig


# ==============================================================================
# TAB 5: Advanced Atmospheric & Spectral Diagnostics
# ==============================================================================

def mpl_fft_wavelet(
    t_vals: np.ndarray,
    t_label: str,
    fft_res: Dict[str, np.ndarray],
    wav_res: Dict[str, np.ndarray],
    title: str,
) -> mpl.figure.Figure:
    """Three-panel spectral figure: FFT PSD, Morlet Wavelet Power + COI + AR(1) 95%, Global Wavelet."""
    fig = plt.figure(figsize=(13.6, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 2.2, 0.85])
    ax_fft = fig.add_subplot(gs[0, 0])
    ax_wav = fig.add_subplot(gs[0, 1])
    ax_gws = fig.add_subplot(gs[0, 2], sharey=ax_wav)

    # Panel 1: FFT Power Spectral Density vs Period
    periods = fft_res["periods"]
    psd = fft_res["psd"]
    ax_fft.loglog(periods, psd, color="#1D4ED8", lw=1.6, label="Hann-windowed PSD")
    for p_ref, lbl in [(SOLS_PER_MY, "1 MY"), (SOLS_PER_MY / 2.0, "½ MY"), (30.0, "30 sol")]:
        if periods.min() <= p_ref <= periods.max():
            ax_fft.axvline(p_ref, color="#DC2626", ls="--", lw=1.0, alpha=0.7)
            ax_fft.text(p_ref, ax_fft.get_ylim()[1] * 0.65, f" {lbl}", rotation=90,
                        fontsize=7.8, fontweight="bold", color="#991B1B", va="top")
    if fft_res["top_periods"].size > 0:
        ax_fft.scatter(fft_res["top_periods"][:3], fft_res["top_power"][:3],
                       color="#F59E0B", edgecolor="black", s=45, zorder=5, label="Top Peaks")
    ax_fft.set_xlabel("Period [sols]", fontsize=10.5, fontweight="bold")
    ax_fft.set_ylabel("Power Spectral Density", fontsize=10.5, fontweight="bold")
    ax_fft.set_title("FFT Periodogram", fontsize=11.5, fontweight="bold")
    ax_fft.legend(fontsize=8)
    _style_axes(ax_fft, grid=True)

    # Panel 2: Morlet Wavelet Power Spectrum
    wp = wav_res["periods"]
    power = wav_res["power"]
    log_p = np.log2(np.maximum(power, 1e-6))
    vmin, vmax = np.percentile(log_p, [5, 99])
    mesh = ax_wav.pcolormesh(t_vals, wp, log_p, cmap="inferno", vmin=vmin, vmax=vmax, shading="auto")
    # AR(1) 95% significance contour
    try:
        ax_wav.contour(t_vals, wp, wav_res["sig95"], levels=[1.0], colors=["#00FFFF"], linewidths=1.3)
    except Exception:
        pass
    # Cone of Influence
    coi = wav_res["coi"]
    ax_wav.plot(t_vals, coi, color="white", lw=1.6, ls="--", label="COI")
    ax_wav.fill_between(t_vals, coi, wp.max(), color="white", alpha=0.22, hatch="///")
    ax_wav.set_yscale("log")
    ax_wav.set_ylim(wp.min(), wp.max())
    ax_wav.set_xlabel(t_label, fontsize=10.5, fontweight="bold")
    ax_wav.set_ylabel("Period [sols]", fontsize=10.5, fontweight="bold")
    ax_wav.set_title("Morlet Wavelet Power (log₂) & COI", fontsize=11.5, fontweight="bold")
    _colorbar_bold(fig, mesh, ax_wav, "log₂(Power)")
    _style_axes(ax_wav)

    # Panel 3: Global Wavelet Spectrum
    ax_gws.plot(wav_res["gws"], wp, color="#0F172A", lw=2.0, label="Global Power")
    ax_gws.plot(wav_res["gws_sig95"], wp, color="#DC2626", ls="--", lw=1.4, label="95% AR(1)")
    ax_gws.set_xlabel("Mean Power", fontsize=10.5, fontweight="bold")
    ax_gws.set_title("Global Spectrum", fontsize=11.5, fontweight="bold")
    ax_gws.legend(fontsize=8)
    plt.setp(ax_gws.get_yticklabels(), visible=False)
    _style_axes(ax_gws, grid=True)

    fig.suptitle(title, fontsize=13.5, fontweight="bold")
    return fig


def mpl_eof_pca(
    eof_res: Dict[str, np.ndarray],
    lats: np.ndarray,
    lons: np.ndarray,
    t_vals: np.ndarray,
    t_label: str,
    meta: VariableMeta,
    title: str,
) -> mpl.figure.Figure:
    """Publication-grade EOF/PCA figure: 3 spatial loadings, 3 PC time series, and scree plot."""
    eofs = eof_res["eofs"]
    pcs = eof_res["pcs"]
    exp_r = eof_res["explained_ratio"] * 100.0
    cum_r = eof_res["cum_explained"] * 100.0
    k = eofs.shape[0]

    fig = plt.figure(figsize=(13.6, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1.0])

    for i in range(k):
        ax_m = fig.add_subplot(gs[i, 0])
        field = eofs[i]
        abs_m = float(np.nanmax(np.abs(field))) if np.any(np.isfinite(field)) else 1.0
        abs_m = max(abs_m, 1e-6)
        mesh = ax_m.pcolormesh(lons, lats, field, cmap="RdBu_r", vmin=-abs_m, vmax=abs_m, shading="auto")
        _colorbar_bold(fig, mesh, ax_m, f"[{meta.units}]")
        ax_m.set_title(f"EOF {i+1} Spatial Loading ({exp_r[i]:.1f}% var.)", fontsize=11.2, fontweight="bold")
        ax_m.set_ylabel("Lat (°N)", fontsize=10, fontweight="bold")
        if i == k - 1:
            ax_m.set_xlabel("Longitude (°E)", fontsize=10, fontweight="bold")
        _add_geo_ticks(ax_m, lons, lats)
        _style_axes(ax_m, grid=True)

        ax_p = fig.add_subplot(gs[i, 1])
        ax_p.axhline(0, color="#111111", lw=0.9)
        ax_p.plot(t_vals, pcs[i], color="#1D4ED8" if i == 0 else ("#DC2626" if i == 1 else "#059669"), lw=1.2)
        ax_p.set_title(f"PC {i+1} Time Series (standardized)", fontsize=11.2, fontweight="bold")
        ax_p.set_ylabel("PC [σ]", fontsize=10, fontweight="bold")
        if i == k - 1:
            ax_p.set_xlabel(t_label, fontsize=10, fontweight="bold")
        _style_axes(ax_p, grid=True)

    fig.suptitle(f"{title}  (Top {k} Modes Explain {cum_r[k-1]:.1f}%)", fontsize=13.5, fontweight="bold")
    return fig


def mpl_scree_plot(eof_res: Dict[str, np.ndarray], title: str) -> mpl.figure.Figure:
    """Scree plot with individual and cumulative explained variance."""
    exp_r = eof_res["explained_ratio"] * 100.0
    cum_r = eof_res["cum_explained"] * 100.0
    modes = np.arange(1, len(exp_r) + 1)

    fig, ax1 = plt.subplots(figsize=(7.6, 3.8), constrained_layout=True)
    ax1.bar(modes, exp_r, color="#3B82F6", edgecolor="#1E3A8A", alpha=0.82, label="Individual %")
    ax1.set_xlabel("EOF Mode Number", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Explained Variance [%]", fontsize=11, fontweight="bold", color="#1E3A8A")
    ax1.set_xticks(modes)
    _style_axes(ax1, grid=True)

    ax2 = ax1.twinx()
    ax2.plot(modes, cum_r, color="#DC2626", marker="o", lw=2.2, label="Cumulative %")
    ax2.set_ylabel("Cumulative Variance [%]", fontsize=11, fontweight="bold", color="#991B1B")
    ax2.set_ylim(0, 105)
    for lbl in ax2.get_yticklabels():
        lbl.set_fontweight("bold")

    ax1.set_title(title, fontsize=12, fontweight="bold")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=9)
    return fig


def mpl_exceedance_curve(
    exc_res: Dict[str, object],
    threshold: float,
    series_label: str,
    title: str,
) -> mpl.figure.Figure:
    """Two-panel exceedance probability curve and return-level plot (in sols & MY)."""
    vals = exc_res["sorted_vals"]
    prob = exc_res["exceed_prob"] * 100.0
    rp_sols = exc_res["return_period_sols"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)

    if len(vals) > 0:
        ax1.semilogy(vals, prob, color="#DC2626", lw=2.2, label="Empirical Exceedance")
        ax1.axvline(threshold, color="#0F172A", ls="--", lw=1.6, label=f"Threshold = {threshold:.3f}")
        ax1.set_xlabel(series_label, fontsize=10.5, fontweight="bold")
        ax1.set_ylabel("Exceedance Probability [%]", fontsize=10.5, fontweight="bold")
        ax1.set_title("Empirical Exceedance Curve", fontsize=11.5, fontweight="bold")
        ax1.legend(fontsize=8.8)
        _style_axes(ax1, grid=True)

        ax2.semilogx(rp_sols, vals, color="#1D4ED8", lw=2.2, label="Return Level")
        ax2.axhline(threshold, color="#0F172A", ls="--", lw=1.6, label=f"Threshold = {threshold:.3f}")
        if rp_sols.max() >= SOLS_PER_MY:
            ax2.axvline(SOLS_PER_MY, color="#059669", ls=":", lw=1.4, label="1 MY (669 sols)")
        ax2.set_xlabel("Return Period [sols]", fontsize=10.5, fontweight="bold")
        ax2.set_ylabel(f"Return Level ({series_label})", fontsize=10.5, fontweight="bold")
        ax2.set_title("Extreme Value Return-Level Plot", fontsize=11.5, fontweight="bold")
        ax2.legend(fontsize=8.8)
        _style_axes(ax2, grid=True)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    return fig


def mpl_correlation_map(
    r_map: np.ndarray,
    p_map: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    ref_box: Tuple[float, float, float, float],
    title: str,
    hatch_nonsig: bool = True,
) -> mpl.figure.Figure:
    """Publication-grade Pearson correlation / teleconnection map with reference box marker."""
    fig, ax = plt.subplots(figsize=(9.8, 5.0), constrained_layout=True)
    mesh = ax.pcolormesh(lons, lats, r_map, cmap="RdBu_r", vmin=-1.0, vmax=1.0, shading="auto")
    _colorbar_bold(fig, mesh, ax, "Pearson Correlation (r) [1]")

    if hatch_nonsig and np.any(np.isfinite(p_map)):
        nonsig = np.where((p_map > 0.05) & np.isfinite(p_map), 1.0, 0.0)
        if np.any(nonsig > 0.5):
            ax.contourf(lons, lats, nonsig, levels=[0.5, 1.5], colors=["none"], hatches=["..."], alpha=0.55)

    lat0, lat1, lon0, lon1 = ref_box
    if abs(lat1 - lat0) < 1e-3 and abs(lon1 - lon0) < 1e-3:
        ax.scatter(lon0, lat0, s=160, marker="X", facecolor="#FACC15", edgecolor="black", linewidth=1.3, zorder=8,
                   label=f"Ref Point ({lat0:.1f}°, {lon0:.1f}°)")
    else:
        rect = mpatches.Rectangle(
            (lon0, lat0), lon1 - lon0, lat1 - lat0,
            facecolor="none", edgecolor="#FACC15", linewidth=2.2, zorder=8,
            label=f"Ref Box ({lat0:.0f}..{lat1:.0f}°N, {lon0:.0f}..{lon1:.0f}°E)",
        )
        ax.add_patch(rect)

    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.9)
    ax.set_xlabel("Longitude (°E)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Latitude (°N)", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=8)
    _add_geo_ticks(ax, lons, lats)
    _style_axes(ax, grid=True)
    ax.set_aspect("equal", adjustable="box")
    return fig
