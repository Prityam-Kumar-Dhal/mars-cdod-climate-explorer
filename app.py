"""Interactive Streamlit Climate Diagnostics Explorer for Montabone et al. (2015)
Martian Column Dust Optical Depth (CDOD) Kriged NetCDF Dataset (MY24–MY36).

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import base64
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import data_loader as dl
import plots as pl
import stats_engine as se

st.set_page_config(
    page_title="Mars CDOD Climate Diagnostics (MY24–MY36)",
    page_icon="🔴",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_data(show_spinner=False)
def _load_mars_texture_b64() -> str:
    """Load the pre-rendered seamless Mars equirectangular texture as a base64 data URI."""
    assets_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
    jpg_path = os.path.join(assets_dir, "mars_texture.jpg")
    if os.path.exists(jpg_path):
        with open(jpg_path, "rb") as f:
            return base64.b64encode(f.read()).decode("ascii")
    return ""


def inject_mars_theme(show_rotating_mars: bool = True, opacity: float = 0.52) -> None:
    """Inject cosmic backdrop, slowly rotating 3D-shaded Mars globe, and frosted-glass UI CSS."""
    tex_b64 = _load_mars_texture_b64() if show_rotating_mars else ""
    tex_css = (
        f'background-image: url("data:image/jpeg;base64,{tex_b64}");'
        if tex_b64
        else (
            "background-image: radial-gradient(circle at 35% 40%, #c2410c, #7c2d12 55%, #2b0f08 100%);"
        )
    )

    mars_html = ""
    if show_rotating_mars:
        mars_html = """
        <div class="mars-bg-scene" aria-hidden="true">
            <div class="mars-stars mars-stars-a"></div>
            <div class="mars-stars mars-stars-b"></div>
            <div class="mars-nebula"></div>
            <div class="mars-planet-wrap">
                <div class="mars-orbit-ring"></div>
                <div class="mars-halo"></div>
                <div class="mars-globe"></div>
            </div>
        </div>
        """

    st.markdown(
        f"""
        <style>
        /* Ensure cosmic canvas sits cleanly behind Streamlit main & header */
        [data-testid="stAppViewContainer"] {{
            background: radial-gradient(ellipse at 78% 72%, #1d0e12 0%, #090d19 46%, #04060d 100%) !important;
        }}
        [data-testid="stHeader"] {{
            background: transparent !important;
        }}
        [data-testid="stMain"] {{
            position: relative;
            z-index: 1;
            background: transparent !important;
        }}
        [data-testid="stSidebar"] {{
            background: rgba(9, 13, 25, 0.80) !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border-right: 1px solid rgba(249, 115, 22, 0.18);
            z-index: 2;
        }}

        /* Fixed deep-space & rotating Mars background */
        .mars-bg-scene {{
            position: fixed;
            inset: 0;
            overflow: hidden;
            pointer-events: none;
            z-index: 0;
        }}
        .mars-nebula {{
            position: absolute;
            right: -12vw;
            bottom: -16vh;
            width: min(92vmin, 920px);
            height: min(92vmin, 920px);
            border-radius: 50%;
            background: radial-gradient(
                circle,
                rgba(234, 88, 12, 0.20) 0%,
                rgba(154, 52, 18, 0.09) 42%,
                rgba(0, 0, 0, 0) 72%
            );
            filter: blur(18px);
        }}
        .mars-stars {{
            position: absolute;
            inset: 0;
            background-repeat: repeat;
            opacity: 0.6;
        }}
        .mars-stars-a {{
            background-image:
                radial-gradient(1.2px 1.2px at 14% 18%, rgba(255,255,255,0.85), transparent 60%),
                radial-gradient(1px 1px at 31% 72%, rgba(255,237,213,0.75), transparent 60%),
                radial-gradient(1.5px 1.5px at 56% 12%, rgba(255,255,255,0.9), transparent 60%),
                radial-gradient(1px 1px at 78% 24%, rgba(224,242,254,0.8), transparent 60%),
                radial-gradient(1.2px 1.2px at 90% 8%, rgba(255,255,255,0.75), transparent 60%),
                radial-gradient(1px 1px at 22% 45%, rgba(255,255,255,0.65), transparent 60%),
                radial-gradient(1.3px 1.3px at 66% 36%, rgba(254,215,170,0.7), transparent 60%),
                radial-gradient(1px 1px at 8% 82%, rgba(255,255,255,0.75), transparent 60%),
                radial-gradient(1.2px 1.2px at 44% 58%, rgba(255,255,255,0.65), transparent 60%),
                radial-gradient(1px 1px at 84% 64%, rgba(255,247,237,0.7), transparent 60%);
            background-size: 460px 460px;
            animation: mars-twinkle 7s ease-in-out infinite alternate;
        }}
        .mars-stars-b {{
            background-image:
                radial-gradient(1px 1px at 12% 62%, rgba(255,255,255,0.55), transparent 60%),
                radial-gradient(1.3px 1.3px at 39% 28%, rgba(255,237,213,0.6), transparent 60%),
                radial-gradient(1px 1px at 61% 84%, rgba(255,255,255,0.55), transparent 60%),
                radial-gradient(1.1px 1.1px at 73% 49%, rgba(186,230,253,0.5), transparent 60%),
                radial-gradient(1px 1px at 93% 41%, rgba(255,255,255,0.6), transparent 60%);
            background-size: 620px 620px;
            opacity: 0.45;
            animation: mars-twinkle 11s ease-in-out infinite alternate-reverse;
        }}
        .mars-planet-wrap {{
            position: absolute;
            right: -6vw;
            bottom: -14vh;
            width: min(74vmin, 700px);
            height: min(74vmin, 700px);
            opacity: {opacity:.2f};
            transform: rotate(-25.2deg); /* Mars axial obliquity */
        }}
        .mars-halo {{
            position: absolute;
            inset: -2.2%;
            border-radius: 50%;
            background: radial-gradient(
                circle at 38% 36%,
                rgba(251, 146, 60, 0.34) 48%,
                rgba(234, 88, 12, 0.24) 63%,
                rgba(0, 0, 0, 0) 74%
            );
            filter: blur(8px);
        }}
        .mars-orbit-ring {{
            position: absolute;
            left: -14%;
            right: -14%;
            top: 39%;
            height: 22%;
            border-radius: 50%;
            border: 1px solid rgba(253, 186, 116, 0.16);
            box-shadow: 0 0 18px rgba(251, 146, 60, 0.08);
            transform: rotate(7deg);
        }}
        .mars-globe {{
            position: absolute;
            inset: 0;
            border-radius: 50%;
            {tex_css}
            background-size: 200% 100%;
            background-repeat: repeat-x;
            box-shadow:
                inset 28px 18px 65px rgba(255, 198, 140, 0.28),
                inset -70px -42px 110px rgba(4, 3, 10, 0.90),
                inset -20px -10px 38px rgba(0, 0, 0, 0.65),
                0 0 60px rgba(234, 88, 12, 0.28),
                0 0 120px rgba(194, 65, 12, 0.16);
            animation: mars-spin 85s linear infinite;
            will-change: background-position;
        }}
        .mars-globe::after {{
            content: "";
            position: absolute;
            inset: 0;
            border-radius: 50%;
            background: radial-gradient(
                circle at 28% 28%,
                rgba(255, 224, 188, 0.18) 0%,
                rgba(234, 88, 12, 0.06) 36%,
                rgba(5, 4, 12, 0.56) 72%,
                rgba(2, 2, 8, 0.88) 100%
            );
        }}

        @keyframes mars-spin {{
            from {{ background-position: 0% 0%; }}
            to   {{ background-position: -200% 0%; }}
        }}
        @keyframes mars-twinkle {{
            0%   {{ opacity: 0.40; }}
            100% {{ opacity: 0.78; }}
        }}

        /* Subtle frosted-glass foreground surfaces */
        .block-container {{
            padding-top: 1.2rem;
            padding-bottom: 1.6rem;
        }}
        .mars-banner {{
            background: linear-gradient(105deg, rgba(67, 20, 7, 0.78) 0%, rgba(124, 45, 18, 0.62) 48%, rgba(15, 23, 42, 0.78) 100%);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(251, 146, 60, 0.38);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 237, 213, 0.14);
            border-radius: 12px;
            padding: 0.95rem 1.35rem;
            margin-bottom: 0.95rem;
        }}
        .mars-banner h1 {{
            color: #fff7ed;
            font-size: 1.50rem;
            margin: 0 0 0.22rem 0;
            font-weight: 800;
            letter-spacing: 0.015em;
            text-shadow: 0 2px 10px rgba(0, 0, 0, 0.45);
        }}
        .mars-banner p {{
            color: #fed7aa;
            font-size: 0.88rem;
            margin: 0;
        }}
        div[data-testid="stMetric"] {{
            background: rgba(15, 23, 42, 0.64);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(251, 146, 60, 0.22);
            border-radius: 10px;
            padding: 0.60rem 0.80rem;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.28);
        }}
        div[data-testid="stExpander"] {{
            background: rgba(15, 23, 42, 0.56);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 10px;
        }}
        button[data-baseweb="tab"] {{
            background: rgba(15, 23, 42, 0.42);
            border-radius: 8px 8px 0 0;
            padding: 0.45rem 0.85rem;
            margin-right: 0.25rem;
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-bottom: none;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            background: rgba(154, 52, 18, 0.48);
            border-color: rgba(251, 146, 60, 0.55);
            color: #ffedd5 !important;
        }}
        @media (prefers-reduced-motion: reduce) {{
            .mars-globe, .mars-stars {{ animation: none !important; }}
        }}
        </style>
        {mars_html}
        """,
        unsafe_allow_html=True,
    )


def render_mpl_with_download(
    fig: plt.Figure,
    filename: str,
    button_label: str = "⬇ Download 300 DPI PNG",
    key: str = "",
) -> None:
    """Display a Matplotlib figure, render 300 DPI PNG download button, and close figure."""
    png_bytes = pl.fig_to_png_bytes(fig, dpi=300)
    st.pyplot(fig, use_container_width=True)
    st.download_button(
        label=button_label,
        data=png_bytes,
        file_name=filename,
        mime="image/png",
        key=key or f"dl_{filename}",
    )
    plt.close(fig)


def _init_sync_state(soy_ref: np.ndarray, ls_ref: np.ndarray) -> None:
    if "sync_soy" not in st.session_state:
        st.session_state["sync_soy"] = 480  # classic dust season (~Ls 255°)
        st.session_state["sync_ls"] = round(dl.soy_to_ls(480, soy_ref, ls_ref), 1)


def _on_soy_change(soy_ref: np.ndarray, ls_ref: np.ndarray) -> None:
    soy_val = int(st.session_state["sync_soy"])
    st.session_state["sync_ls"] = round(dl.soy_to_ls(soy_val, soy_ref, ls_ref), 1)


def _on_ls_change(soy_ref: np.ndarray, ls_ref: np.ndarray) -> None:
    ls_val = float(st.session_state["sync_ls"])
    st.session_state["sync_soy"] = dl.ls_to_soy(ls_val, soy_ref, ls_ref)


def _build_time_axis(
    ds,
    mode: str,
    single_my: int,
    prefer_ls_single: bool = True,
) -> Tuple[np.ndarray, str, List[Tuple[float, float, str]]]:
    """Return x-axis array, label, and optional GDS highlight spans matching active mode."""
    my_arr = ds["MY"].values
    soy_arr = ds["SOY"].values
    ls_arr = ds["Ls"].values
    gds_spans: List[Tuple[float, float, str]] = []

    if mode == "Single MY":
        if prefer_ls_single:
            x_vals = ls_arr.astype(np.float64)
            x_label = f"Solar Longitude Ls (°) — MY{single_my}"
            if single_my in dl.GDS_YEARS:
                s0, s1 = dl.GDS_YEARS[single_my]
                gds_spans.append((s0, s1, f"MY{single_my} GDS"))
        else:
            x_vals = soy_arr.astype(np.float64)
            x_label = f"Sol-of-Year (SOY) — MY{single_my}"
            if single_my in dl.GDS_YEARS:
                s0, s1 = dl.GDS_YEARS[single_my]
                m = dl.ls_in_window_mask(ls_arr, s0, s1)
                if np.any(m):
                    gds_spans.append((float(soy_arr[m].min()), float(soy_arr[m].max()), f"MY{single_my} GDS"))
    else:
        x_vals = my_arr.astype(np.float64) + (soy_arr.astype(np.float64) - 0.5) / dl.SOLS_PER_MY
        x_label = "Martian Year (continuous MY + SOY/669)"
        for g_my, (s0, s1) in dl.GDS_YEARS.items():
            m = (my_arr == g_my) & dl.ls_in_window_mask(ls_arr, s0, s1)
            if np.any(m):
                gds_spans.append((float(x_vals[m].min()), float(x_vals[m].max()), f"MY{g_my} GDS"))

    return x_vals, x_label, gds_spans


def _mode_title_tag(mode: str, selected_years: List[int]) -> str:
    if mode == "Single MY":
        return f"MY{selected_years[0]}"
    if mode == "Full-Record (MY24–MY36)":
        return f"MY{selected_years[0]}–MY{selected_years[-1]}"
    return "MY" + ",".join(str(y) for y in selected_years)


# ==============================================================================
# Theme & Header
# ==============================================================================
inject_mars_theme(
    show_rotating_mars=bool(st.session_state.get("show_mars_bg", True)),
    opacity=float(st.session_state.get("mars_opacity", 0.56)),
)
st.markdown(
    """
    <div class="mars-banner">
        <h1>🔴 Martian CDOD Climate Diagnostics Explorer (MY24–MY36)</h1>
        <p>Montabone et al. (2015) Kriged Column Dust Optical Depth (9.3 μm) · Interactive Inspection, Hovmöller, Persistence, Wavelet, EOF &amp; Extreme Value Analysis</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# Sidebar Controls
# ==============================================================================
with st.sidebar:
    st.header("🛰 Data & Controls")
    data_dir = st.text_input(
        "NetCDF Folder Path",
        value=dl.DEFAULT_DATA_DIR,
        help="Scans for dustscenario_MY*_v2-0.nc with fallback to any v2-*.nc tag (e.g., v2-1, v2-5).",
    )
    files_map = dl.discover_files(data_dir)
    if not files_map:
        st.error(f"No matching `dustscenario_MY*_v2-*.nc` files found in:\n`{data_dir}`")
        st.stop()

    all_years = sorted(files_map.keys())
    all_file_items = tuple((my, files_map[my]["path"], files_map[my]["version"]) for my in all_years)

    with st.expander(f"Discovered {len(all_years)} files (MY{all_years[0]}–MY{all_years[-1]})", expanded=False):
        st.dataframe(
            pd.DataFrame(
                [
                    {"MY": my, "Version": f"v{files_map[my]['version']}", "File": files_map[my]["filename"]}
                    for my in all_years
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )

    st.divider()
    my_mode = st.radio(
        "Martian Year Mode",
        options=["Single MY", "Multi-MY Comparison", "Full-Record (MY24–MY36)"],
        index=0,
    )

    if my_mode == "Single MY":
        default_idx = all_years.index(34) if 34 in all_years else 0
        single_my = st.selectbox("Select Martian Year", options=all_years, index=default_idx, format_func=lambda y: f"MY{y}" + (" (GDS)" if y in dl.GDS_YEARS else ""))
        selected_years = [single_my]
    elif my_mode == "Multi-MY Comparison":
        default_multi = [y for y in (25, 28, 34, 30) if y in all_years] or all_years[:3]
        selected_years = st.multiselect(
            "Select Martian Years",
            options=all_years,
            default=default_multi,
            format_func=lambda y: f"MY{y}" + (" (GDS)" if y in dl.GDS_YEARS else ""),
        )
        if not selected_years:
            st.warning("Select at least one Martian Year.")
            st.stop()
        selected_years = sorted(selected_years)
        single_my = selected_years[0]
    else:
        selected_years = list(all_years)
        single_my = selected_years[0]

    var_name = st.selectbox(
        "Variable Selector",
        options=list(dl.VAR_META.keys()),
        index=0,
        format_func=lambda k: dl.VAR_META[k].label,
    )
    meta = dl.VAR_META[var_name]
    st.caption(meta.description)

    min_rel = st.slider(
        "Min Kriging Reliability (cdodrel)",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.02,
        help="Exclude grid points with cdodrel below this threshold from maps and statistics.",
    )
    if var_name == "cdodrel" and min_rel > 0.0:
        st.caption("ℹ️ Reliability mask is bypassed when displaying `cdodrel` itself so you can inspect the full confidence field.")

    # Reference SOY <-> Ls mapping from first selected year
    ref_ds = dl.load_single_my(
        files_map[single_my]["path"],
        single_my,
        files_map[single_my]["version"],
    )
    soy_ref, ls_ref = dl.soy_to_ls_map(ref_ds)
    _init_sync_state(soy_ref, ls_ref)

    st.divider()
    st.subheader("⏱ Time / Season Selector")
    st.slider(
        "Sol-of-Year (SOY)",
        min_value=1,
        max_value=669,
        key="sync_soy",
        on_change=_on_soy_change,
        args=(soy_ref, ls_ref),
    )
    st.slider(
        "Solar Longitude Ls (°)",
        min_value=0.0,
        max_value=360.0,
        step=0.5,
        key="sync_ls",
        on_change=_on_ls_change,
        args=(soy_ref, ls_ref),
    )
    selected_soy = int(st.session_state["sync_soy"])
    selected_ls = float(st.session_state["sync_ls"])

    use_ls_window = st.checkbox("Filter by Custom Ls Window", value=False)
    if use_ls_window:
        wcol1, wcol2 = st.columns(2)
        if wcol1.button("Dust Season", use_container_width=True):
            st.session_state["ls_win_start"] = 180.0
            st.session_state["ls_win_end"] = 330.0
        if wcol2.button("Full Year", use_container_width=True):
            st.session_state["ls_win_start"] = 0.0
            st.session_state["ls_win_end"] = 360.0
        ls_win_start = st.number_input("Ls Start (°)", 0.0, 360.0, float(st.session_state.get("ls_win_start", 180.0)), 5.0, key="ls_win_start")
        ls_win_end = st.number_input("Ls End (°)", 0.0, 360.0, float(st.session_state.get("ls_win_end", 330.0)), 5.0, key="ls_win_end")
        if ls_win_start > ls_win_end:
            st.caption("Wrap-around window across Ls = 360° / 0° active.")
    else:
        ls_win_start, ls_win_end = 0.0, 360.0

    st.divider()
    st.subheader("🗺 Spatial Domain Mask")
    preset_name = st.selectbox("Domain Preset", options=list(dl.SPATIAL_PRESETS.keys()), index=0)
    p_lat0, p_lat1, p_lon0, p_lon1 = dl.SPATIAL_PRESETS[preset_name]
    if preset_name == "Custom Box":
        lat_range = st.slider("Latitude Range (°N)", -90.0, 90.0, (-60.0, 60.0), 3.0)
        lon_range = st.slider("Longitude Range (°E)", -180.0, 180.0, (-180.0, 180.0), 3.0)
    else:
        lat_range = (p_lat0, p_lat1)
        lon_range = (p_lon0, p_lon1)
        st.caption(f"Lat: {lat_range[0]:.0f}° to {lat_range[1]:.0f}°N · Lon: {lon_range[0]:.0f}° to {lon_range[1]:.0f}°E")

    st.divider()
    with st.expander("🎨 Background Theme", expanded=False):
        st.toggle("Rotating Mars Background", value=True, key="show_mars_bg")
        st.slider("Mars Visibility", 0.15, 0.90, 0.56, 0.05, key="mars_opacity", disabled=not st.session_state.get("show_mars_bg", True))

# ==============================================================================
# Load Active Dataset & Lazy Climatology
# ==============================================================================
selected_file_items = tuple((my, files_map[my]["path"], files_map[my]["version"]) for my in selected_years)
with st.spinner("Loading NetCDF dust scenarios..."):
    if my_mode == "Single MY":
        ds_active = dl.load_single_my(
            files_map[single_my]["path"], single_my, files_map[single_my]["version"]
        )
    else:
        ds_active = dl.load_multi_my(selected_file_items)

# Extract variable & reliability DataArrays on spatial domain
da_full = dl.apply_spatial_subset(
    dl.get_variable_dataarray(ds_active, var_name, min_rel=min_rel),
    lat_range,
    lon_range,
)
da_rel_full = dl.apply_spatial_subset(
    ds_active["cdodrel"].astype(np.float32),
    lat_range,
    lon_range,
)

# Apply optional Ls window
ls_all = ds_active["Ls"].values.astype(np.float64)
if use_ls_window:
    win_mask = dl.ls_in_window_mask(ls_all, ls_win_start, ls_win_end)
    if not np.any(win_mask):
        st.error("No time steps fall inside the selected Ls window.")
        st.stop()
    da = da_full.isel(Time=win_mask)
    da_rel = da_rel_full.isel(Time=win_mask)
    ds_win = ds_active.isel(Time=win_mask)
else:
    da = da_full
    da_rel = da_rel_full
    ds_win = ds_active

vals = da.values  # float32 (T, nlat, nlon)
rel_vals = da_rel.values  # float32 (T, nlat, nlon)
lats = da.latitude.values.astype(np.float64)
lons = da.longitude.values.astype(np.float64)
soy_arr = ds_win["SOY"].values.astype(np.int32)
ls_arr = ds_win["Ls"].values.astype(np.float64)
my_arr = ds_win["MY"].values.astype(np.int32)

# Lazy MY24–MY36 climatology (cached per variable, min_rel, domain)
with st.spinner("Computing MY24–MY36 Ls climatology cache..."):
    clim = dl.compute_full_climatology_cached(
        all_file_items,
        var_name,
        min_rel,
        lat_range,
        lon_range,
        ls_bin_width=5.0,
    )

# Precompute area-weighted time series
ts_stats = se.area_weighted_timeseries(vals, lats)
clim_ts_at_sol = dl.interp_climatology_to_ls(ls_arr, clim["bin_centers"], clim["ts_mean"])
clim_sd_at_sol = dl.interp_climatology_to_ls(ls_arr, clim["bin_centers"], clim["ts_std"])
title_tag = _mode_title_tag(my_mode, selected_years)
window_tag = f"Ls {ls_win_start:.0f}°–{ls_win_end:.0f}°" if use_ls_window else "Full Year (Ls 0°–360°)"

# Top KPI summary bar
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Active Selection", title_tag, f"{len(soy_arr)} sols")
kpi2.metric("Variable", meta.short_label, f"Units: {meta.units}")
kpi3.metric(
    "Area-Weighted Mean",
    f"{float(np.nanmean(ts_stats['mean'])):{meta.fmt}}" if np.any(np.isfinite(ts_stats["mean"])) else "—",
    f"Max: {float(np.nanmax(ts_stats['max'])):{meta.fmt}}" if np.any(np.isfinite(ts_stats["max"])) else "—",
)
kpi4.metric(
    "Valid Grid Fraction",
    f"{float(np.nanmean(ts_stats['valid_frac'])) * 100:.1f}%",
    f"cdodrel ≥ {min_rel:.2f}",
)
kpi5.metric("Cursor Sol / Ls", f"SOY {selected_soy}", f"Ls {selected_ls:.1f}°")

# ==============================================================================
# Tabs
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1 · Spatial Map & Reliability",
    "2 · Hovmöller & Profiles",
    "3 · Time Series & GDS Tracking",
    "4 · Distributions & Persistence",
    "5 · Spectral, EOF & Extremes",
])

# ------------------------------------------------------------------------------
# TAB 1: Spatial Map Viewer & Reliability
# ------------------------------------------------------------------------------
with tab1:
    st.subheader(f"Spatial Map Viewer — {meta.short_label} ({title_tag} · {window_tag})")
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.1, 1.0])
    map_stat = c1.selectbox(
        "Map Statistic",
        options=["Selected SOY/Ls Snapshot", "Period Mean", "Period Max", "Period Std", "Anomaly vs MY24–36 Ls Clim"],
        index=0,
    )
    rel_overlay = c2.selectbox(
        "Reliability Overlay (Matplotlib)",
        options=["None", "Side-by-Side", "Contour Overlay", "Low-Confidence Hatch"],
        index=1,
    )
    show_centroid = c3.checkbox("Show Dust Centroid Marker", value=True)
    centroid_sigma = c4.slider("Centroid Threshold (σ)", 0.5, 4.0, 1.5, 0.25, disabled=not show_centroid)

    # Locate nearest snapshot sol
    if my_mode == "Single MY":
        snap_idx = int(np.argmin(np.abs(soy_arr - selected_soy)))
    else:
        snap_my = st.selectbox("Snapshot MY (for Single-Sol / Anomaly Snapshot)", options=selected_years, index=len(selected_years) - 1, format_func=lambda y: f"MY{y}")
        cand = np.where(my_arr == snap_my)[0]
        if cand.size > 0:
            snap_idx = int(cand[np.argmin(np.abs(soy_arr[cand] - selected_soy))])
        else:
            snap_idx = int(np.argmin(np.abs(soy_arr - selected_soy)))

    snap_ls = float(ls_arr[snap_idx])
    snap_soy = int(soy_arr[snap_idx])
    snap_my_actual = int(my_arr[snap_idx])
    is_anom = False
    color_label = f"{meta.short_label} [{meta.units}]"

    if map_stat == "Selected SOY/Ls Snapshot":
        field2d = vals[snap_idx].astype(np.float64)
        rel2d = rel_vals[snap_idx].astype(np.float64)
        map_title = f"{meta.short_label} — MY{snap_my_actual}, SOY {snap_soy} (Ls {snap_ls:.1f}°)"
        sub_txt = f"Kriging mask: cdodrel ≥ {min_rel:.2f}"
    elif map_stat == "Period Mean":
        with np.errstate(all="ignore"):
            field2d = np.nanmean(vals, axis=0)
            rel2d = np.nanmean(rel_vals, axis=0)
        map_title = f"{meta.short_label} — Period Mean ({title_tag}, {window_tag})"
        sub_txt = f"Mean over {len(soy_arr)} sols | cdodrel ≥ {min_rel:.2f}"
    elif map_stat == "Period Max":
        with np.errstate(all="ignore"):
            field2d = np.nanmax(vals, axis=0)
            rel2d = np.nanmean(rel_vals, axis=0)
        map_title = f"{meta.short_label} — Period Maximum ({title_tag}, {window_tag})"
        sub_txt = f"Max over {len(soy_arr)} sols | cdodrel ≥ {min_rel:.2f}"
    elif map_stat == "Period Std":
        with np.errstate(all="ignore"):
            field2d = np.nanstd(vals, axis=0, ddof=1)
            rel2d = np.nanmean(rel_vals, axis=0)
        map_title = f"{meta.short_label} — Temporal Std Dev ({title_tag}, {window_tag})"
        sub_txt = f"Std over {len(soy_arr)} sols | cdodrel ≥ {min_rel:.2f}"
        color_label = f"σ({meta.short_label}) [{meta.units}]"
    else:
        # Anomaly vs MY24-36 Ls climatology at the snapshot Ls
        bin_idx = int(np.clip(np.mod(snap_ls, 360.0) / float(clim["ls_bin_width"]), 0, len(clim["bin_centers"]) - 1))
        clim_grid = clim["grid_mean"][bin_idx].astype(np.float64)
        field2d = vals[snap_idx].astype(np.float64) - clim_grid
        rel2d = rel_vals[snap_idx].astype(np.float64)
        is_anom = True
        color_label = f"Δ {meta.short_label} [{meta.units}]"
        map_title = f"{meta.short_label} Anomaly vs MY24–36 Clim — MY{snap_my_actual}, Ls {snap_ls:.1f}°"
        sub_txt = f"Relative to 5° Ls-bin composite (SOY {snap_soy}) | cdodrel ≥ {min_rel:.2f}"

    centroid = se.storm_centroid(field2d, lats, lons, sigma_threshold=centroid_sigma) if show_centroid else None

    if centroid is not None:
        st.info(
            f"🎯 **Dust Storm Centroid** (≥ μ + {centroid_sigma:.2f}σ = `{centroid['threshold']:.3f} {meta.units}`): "
            f"**Lat `{centroid['lat_c']:.2f}°N`, Lon `{centroid['lon_c']:.2f}°E`** · "
            f"Peak = `{centroid['peak']:.3f} {meta.units}` · {centroid['n_pixels']} active grid cells"
        )
    elif show_centroid:
        st.caption("No grid cells exceeded the selected centroid σ threshold.")

    pfig = pl.plotly_spatial_map(
        field2d, lats, lons, meta, title=map_title, rel2d=rel2d,
        centroid=centroid, is_anomaly=is_anom, color_label=color_label,
    )
    st.plotly_chart(pfig, use_container_width=True)

    with st.expander("Publication-Grade Matplotlib Map & 300 DPI PNG Export", expanded=True):
        rel_mode_map = {
            "None": "none",
            "Side-by-Side": "side_by_side",
            "Contour Overlay": "contour",
            "Low-Confidence Hatch": "hatch",
        }
        mfig = pl.mpl_spatial_map(
            field2d, lats, lons, meta,
            title=map_title, subtitle=sub_txt,
            rel2d=rel2d, rel_mode=rel_mode_map[rel_overlay],
            rel_thresh=min_rel, centroid=centroid,
            is_anomaly=is_anom, color_label=color_label,
        )
        render_mpl_with_download(
            mfig,
            f"mars_{var_name}_{title_tag}_map_{map_stat.lower().replace(' ', '_')}.png",
            key="dl_tab1_map",
        )


# ------------------------------------------------------------------------------
# TAB 2: Hovmöller & Meridional/Zonal Profiles
# ------------------------------------------------------------------------------
with tab2:
    st.subheader(f"Hovmöller Diagrams & Spatial Profiles — {meta.short_label} ({title_tag})")
    hcol1, hcol2 = st.columns([1.2, 2.0])
    hov_x_axis = hcol1.radio(
        "Hovmöller Time Axis",
        options=["Solar Longitude (Ls)" if my_mode == "Single MY" else "Continuous Martian Year", "Sol-of-Year (SOY)" if my_mode == "Single MY" else "Continuous Sol Index"],
        horizontal=True,
    )

    if my_mode == "Single MY":
        if "Ls" in hov_x_axis:
            order = np.argsort(ls_arr)
            hx = ls_arr[order]
            hx_label = f"Solar Longitude Ls (°) — MY{single_my}"
            hx_ticks = np.arange(0, 361, 45)
        else:
            order = np.argsort(soy_arr)
            hx = soy_arr[order].astype(np.float64)
            hx_label = f"Sol-of-Year (SOY) — MY{single_my}"
            hx_ticks = None
        vals_ord = vals[order]
    else:
        if "Year" in hov_x_axis:
            hx = my_arr.astype(np.float64) + (soy_arr.astype(np.float64) - 0.5) / dl.SOLS_PER_MY
            hx_label = "Martian Year (continuous MY + SOY/669)"
            hx_ticks = None
        else:
            hx = np.arange(len(soy_arr), dtype=np.float64)
            hx_label = "Time Step Index [sols]"
            hx_ticks = None
        vals_ord = vals

    # If Multi-MY / Full-record, display clean decimation note if huge; pcolormesh handles ~8700 x 60 easily
    hov_lat = se.hovmoller_lat(vals_ord, lons)
    hov_lon = se.hovmoller_lon(vals_ord, lats)

    hc1, hc2 = st.columns(2)
    with hc1:
        f_hlat = pl.mpl_hovmoller(
            hov_lat, hx, lats,
            x_label=hx_label, y_label="Latitude (°N)",
            cbar_label=f"Zonal Mean {meta.short_label} [{meta.units}]",
            title=f"Time vs Latitude Hovmöller ({title_tag})",
            cmap=meta.cmap, x_ticks=hx_ticks, y_ticks=np.arange(-90, 91, 30),
        )
        render_mpl_with_download(f_hlat, f"mars_{var_name}_{title_tag}_hovmoller_lat.png", key="dl_hov_lat")

    with hc2:
        f_hlon = pl.mpl_hovmoller(
            hov_lon, hx, lons,
            x_label=hx_label, y_label="Longitude (°E)",
            cbar_label=f"cos(lat) Meridional Mean {meta.short_label} [{meta.units}]",
            title=f"Time vs Longitude Hovmöller ({title_tag})",
            cmap=meta.cmap, x_ticks=hx_ticks, y_ticks=np.arange(-180, 181, 60),
        )
        render_mpl_with_download(f_hlon, f"mars_{var_name}_{title_tag}_hovmoller_lon.png", key="dl_hov_lon")

    st.divider()
    with np.errstate(all="ignore"):
        zonal_mean = np.nanmean(hov_lat, axis=0)
        zonal_std = np.nanstd(hov_lat, axis=0, ddof=1)
        merid_mean = np.nanmean(hov_lon, axis=0)
        merid_std = np.nanstd(hov_lon, axis=0, ddof=1)

    per_my_zonal: Dict[int, np.ndarray] = {}
    per_my_merid: Dict[int, np.ndarray] = {}
    if len(selected_years) > 1 and len(selected_years) <= 13:
        show_ind = st.checkbox("Overlay individual Martian Years on profiles", value=(len(selected_years) <= 5))
        if show_ind:
            for y in selected_years:
                ym = my_arr == y
                if np.any(ym):
                    with np.errstate(all="ignore"):
                        per_my_zonal[y] = np.nanmean(vals[ym], axis=(0, 2))
                        per_my_merid[y] = np.nanmean(se.hovmoller_lon(vals[ym], lats), axis=0)

    f_prof = pl.mpl_zonal_meridional_profiles(
        lats, zonal_mean, zonal_std, lons, merid_mean, merid_std,
        meta=meta, title_prefix=f"{title_tag} ({window_tag})",
        per_my_zonal=per_my_zonal or None,
        per_my_merid=per_my_merid or None,
    )
    render_mpl_with_download(f_prof, f"mars_{var_name}_{title_tag}_profiles.png", key="dl_profiles")


# ------------------------------------------------------------------------------
# TAB 3: Time Series, Climatology & GDS Tracking
# ------------------------------------------------------------------------------
with tab3:
    st.subheader(f"Time Series, Seasonal Climatology & GDS Tracking — {meta.short_label}")
    tc1, tc2, tc3 = st.columns([1.2, 1.0, 1.0])
    ts_axis_choice = tc1.radio("X-Axis (Single MY)", options=["Ls (°)", "SOY (sol)"], horizontal=True, disabled=(my_mode != "Single MY"))
    show_max = tc2.checkbox("Show Spatial Max", value=True)
    show_p95 = tc3.checkbox("Show 95th Percentile", value=True)

    x_ts, x_ts_label, gds_spans = _build_time_axis(ds_win, my_mode, single_my, prefer_ls_single=("Ls" in ts_axis_choice))
    if my_mode == "Single MY" and "Ls" in ts_axis_choice:
        sort_idx = np.argsort(x_ts)
        x_plot = x_ts[sort_idx]
        ts_plot = {k: v[sort_idx] for k, v in ts_stats.items()}
        cm_plot = clim_ts_at_sol[sort_idx]
        cs_plot = clim_sd_at_sol[sort_idx]
    else:
        x_plot = x_ts
        ts_plot = ts_stats
        cm_plot = clim_ts_at_sol
        cs_plot = clim_sd_at_sol

    pts_fig = pl.plotly_timeseries(
        x_plot, ts_plot, x_ts_label, meta,
        title=f"Area-Weighted {meta.short_label} Time Series ({title_tag} · {window_tag})",
        show_max=show_max, show_p95=show_p95,
        clim_mean=cm_plot, clim_std=cs_plot, gds_spans=gds_spans,
    )
    st.plotly_chart(pts_fig, use_container_width=True)

    st.divider()
    st.markdown("#### Multi-Year Seasonal Climatology (Ls-binned Composite ±1σ & Min/Max)")
    overlay_defaults = [y for y in (25, 28, 34) if y in all_years]
    overlay_choices = st.multiselect(
        "Overlay Martian Years on MY24–MY36 Climatology",
        options=all_years,
        default=sorted(set(overlay_defaults + ([single_my] if my_mode == "Single MY" else []))),
        format_func=lambda y: f"MY{y}" + (" (GDS)" if y in dl.GDS_YEARS else ""),
    )

    overlays: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for y in overlay_choices:
        yds = dl.load_single_my(files_map[y]["path"], y, files_map[y]["version"])
        yda = dl.apply_spatial_subset(
            dl.get_variable_dataarray(yds, var_name, min_rel=min_rel),
            lat_range, lon_range,
        )
        y_ts = se.area_weighted_timeseries(yda.values, yda.latitude.values)["mean"]
        overlays[y] = (yds["Ls"].values.astype(np.float64), y_ts)

    f_clim = pl.mpl_climatology_overlay(
        clim["bin_centers"], clim["ts_mean"], clim["ts_std"],
        clim["ts_min"], clim["ts_max"], overlays, meta,
        title=f"MY24–MY36 Seasonal Climatology & GDS Comparison ({meta.short_label}, {preset_name})",
    )
    render_mpl_with_download(f_clim, f"mars_{var_name}_climatology_gds.png", key="dl_clim")

    st.divider()
    st.markdown("#### Standardized Z-Score Anomaly (Relative to MY24–MY36 Climatological Ls Cycle)")
    with np.errstate(invalid="ignore", divide="ignore"):
        zscore = np.where(cs_plot > 1e-8, (ts_plot["mean"] - cm_plot) / cs_plot, np.nan)
    f_anom = pl.mpl_zscore_anomaly(
        x_plot, zscore, x_ts_label,
        title=f"{meta.short_label} Standardized Anomaly (Z-score) — {title_tag} ({window_tag})",
        gds_spans=gds_spans,
    )
    render_mpl_with_download(f_anom, f"mars_{var_name}_{title_tag}_zscore_anomaly.png", key="dl_zscore")


# ------------------------------------------------------------------------------
# TAB 4: Statistical Distributions & Persistence
# ------------------------------------------------------------------------------
with tab4:
    st.subheader(f"Statistical Distributions & Persistence — {meta.short_label} ({title_tag})")
    dist_scope = st.radio(
        "Sample Basis for Distribution Diagnostics",
        options=["Area-Weighted Daily Mean Time Series", "Full Spatiotemporal Grid (Subsampled for KDE/Q-Q)"],
        horizontal=True,
    )

    if "Daily Mean" in dist_scope:
        sample_arr = ts_stats["mean"]
        total_pts = len(sample_arr)
        my_groups = {
            y: ts_stats["mean"][my_arr == y] for y in selected_years if np.any(my_arr == y)
        }
    else:
        sample_arr = vals.ravel()
        total_pts = int(vals.size)
        rng = np.random.default_rng(7)
        my_groups = {}
        for y in selected_years:
            sub_y = vals[my_arr == y].ravel()
            sub_y = sub_y[np.isfinite(sub_y)]
            if sub_y.size > 4000:
                sub_y = rng.choice(sub_y, size=4000, replace=False)
            if sub_y.size:
                my_groups[y] = sub_y

    f_dist = pl.mpl_distributions_panel(
        sample_arr, meta, title_prefix=f"{title_tag} ({window_tag})", my_groups=my_groups
    )
    render_mpl_with_download(f_dist, f"mars_{var_name}_{title_tag}_distributions.png", key="dl_dist")

    st.markdown("#### Descriptive Statistics Table")
    metrics = se.descriptive_metrics(vals, total_grid_points=vals.size)
    metrics_ts = se.descriptive_metrics(ts_stats["mean"], total_grid_points=len(ts_stats["mean"]))
    desc_df = pd.DataFrame(
        {
            "Metric": list(metrics.keys()),
            f"All Grid Points ({meta.units})": [
                f"{v:.4f}" if k not in ("Valid Fraction", "N Valid") else (f"{v*100:.2f}%" if k == "Valid Fraction" else f"{int(v):,}")
                for k, v in metrics.items()
            ],
            f"Area-Weighted Mean TS ({meta.units})": [
                f"{v:.4f}" if k not in ("Valid Fraction", "N Valid") else (f"{v*100:.2f}%" if k == "Valid Fraction" else f"{int(v):,}")
                for k, v in metrics_ts.items()
            ],
        }
    )
    st.dataframe(desc_df, hide_index=True, use_container_width=True)
    st.download_button(
        "⬇ Download Metrics CSV",
        data=desc_df.to_csv(index=False).encode("utf-8"),
        file_name=f"mars_{var_name}_{title_tag}_metrics.csv",
        mime="text/csv",
    )

    st.divider()
    st.markdown("#### Persistence Timescales: ACF & PACF")
    ac1, ac2 = st.columns([1.2, 1.4])
    max_lag = ac1.slider("Maximum Lag (sols)", 10, min(180, max(20, len(soy_arr) // 2 - 3)), min(60, max(15, len(soy_arr) // 3)))
    use_anom_acf = ac2.checkbox("Use deseasonalized anomaly (removes annual cycle)", value=True)
    acf_input = (ts_stats["mean"] - clim_ts_at_sol) if use_anom_acf else ts_stats["mean"]

    if len(acf_input) >= 12 and np.sum(np.isfinite(acf_input)) >= 10:
        acf_res = se.compute_acf_pacf(acf_input, max_lag=max_lag)
        if acf_res["n_missing"] > 0:
            st.caption(f"ℹ️ {acf_res['n_missing']} missing sol(s) were linearly interpolated prior to ACF/PACF.")
        tag = "Deseasonalized Anomaly" if use_anom_acf else "Raw Area-Weighted Mean"
        f_acf = pl.mpl_acf_pacf(acf_res, title=f"ACF & PACF Persistence — {meta.short_label} ({title_tag}, {tag})")
        render_mpl_with_download(f_acf, f"mars_{var_name}_{title_tag}_acf_pacf.png", key="dl_acf")
    else:
        st.warning("Not enough valid time steps for ACF/PACF computation.")


# ------------------------------------------------------------------------------
# TAB 5: Advanced Atmospheric & Spectral Diagnostics
# ------------------------------------------------------------------------------
with tab5:
    st.subheader(f"Advanced Atmospheric & Spectral Diagnostics — {meta.short_label} ({title_tag})")
    diag_tab_a, diag_tab_b, diag_tab_c, diag_tab_d = st.tabs([
        "Spectral & Wavelet",
        "EOF / PCA Decomposition",
        "Extreme Value / Exceedance",
        "Spatial Teleconnections",
    ])

    # --- 5A: FFT & Morlet Wavelet ---
    with diag_tab_a:
        sc1, sc2 = st.columns([1.3, 1.3])
        spec_source = sc1.radio(
            "Input Time Series",
            options=["Area-Weighted Mean", "Deseasonalized Anomaly (vs MY24–36 Clim)"],
            horizontal=True,
        )
        max_per_default = int(min(max(60, len(soy_arr) * 0.6), 1400))
        max_period = sc2.slider("Max Wavelet Period (sols)", 30, 1600, max_per_default, 10)
        s_in = (ts_stats["mean"] - clim_ts_at_sol) if "Anomaly" in spec_source else ts_stats["mean"]

        try:
            fft_res = se.compute_fft_psd(s_in, dt=1.0)
            wav_res = se.compute_morlet_wavelet(s_in, dt=1.0, min_period=4.0, max_period=float(max_period))
            t_spec, t_spec_label, _ = _build_time_axis(ds_win, my_mode, single_my, prefer_ls_single=False)
            if my_mode != "Single MY":
                t_spec = np.arange(len(s_in), dtype=np.float64)
                t_spec_label = f"Continuous Time [sols] ({title_tag})"
            f_spec = pl.mpl_fft_wavelet(
                t_spec, t_spec_label, fft_res, wav_res,
                title=f"Spectral & Morlet Wavelet Analysis — {meta.short_label} ({title_tag}, {spec_source})",
            )
            render_mpl_with_download(f_spec, f"mars_{var_name}_{title_tag}_spectral_wavelet.png", key="dl_wavelet")

            peaks_df = pd.DataFrame({
                "Rank": np.arange(1, len(fft_res["top_periods"]) + 1),
                "Dominant Period [sols]": np.round(fft_res["top_periods"], 2),
                "Period [MY]": np.round(fft_res["top_periods"] / dl.SOLS_PER_MY, 3),
                "PSD Power": fft_res["top_power"],
            })
            st.caption(f"AR(1) red-noise background coefficient α = `{wav_res['alpha_ar1']:.3f}` · Cyan contour = 95% confidence · Hatched = outside COI.")
            st.dataframe(peaks_df, hide_index=True, use_container_width=True)
        except Exception as exc:
            st.warning(f"Spectral analysis unavailable for current selection: {exc}")

    # --- 5B: EOF / PCA Decomposition ---
    with diag_tab_b:
        remove_seasonal = st.checkbox("Remove MY24–36 seasonal Ls cycle before EOF (isolate interannual/storm modes)", value=False)
        eof_input = vals.astype(np.float64)
        if remove_seasonal:
            b_idx = np.clip((np.mod(ls_arr, 360.0) / float(clim["ls_bin_width"])).astype(np.int32), 0, len(clim["bin_centers"]) - 1)
            eof_input = eof_input - clim["grid_mean"][b_idx].astype(np.float64)
        try:
            eof_res = se.compute_eof_pca(eof_input, lats, n_modes=3, n_scree=10)
            t_eof, t_eof_label, _ = _build_time_axis(ds_win, my_mode, single_my, prefer_ls_single=False)
            f_eof = pl.mpl_eof_pca(
                eof_res, lats, lons, t_eof, t_eof_label, meta,
                title=f"EOF / PCA Decomposition — {meta.short_label} ({title_tag})",
            )
            render_mpl_with_download(f_eof, f"mars_{var_name}_{title_tag}_eof_pca.png", key="dl_eof")
            f_scree = pl.mpl_scree_plot(
                eof_res, title=f"Explained Variance Scree Plot — {meta.short_label} ({title_tag})"
            )
            render_mpl_with_download(f_scree, f"mars_{var_name}_{title_tag}_eof_scree.png", key="dl_scree")
        except Exception as exc:
            st.warning(f"EOF/PCA decomposition unavailable for current selection: {exc}")

    # --- 5C: Extreme Value / Exceedance Analysis ---
    with diag_tab_c:
        ec1, ec2 = st.columns([1.1, 1.3])
        exc_mode = ec1.radio("Threshold Type", options=["Absolute Value", "Z-Score Anomaly (σ)"], horizontal=True)
        if exc_mode == "Absolute Value":
            exc_series = ts_stats["mean"]
            s_fin = exc_series[np.isfinite(exc_series)]
            default_thr = float(np.percentile(s_fin, 90)) if s_fin.size else 0.5
            s_min = float(np.min(s_fin)) if s_fin.size else 0.0
            s_max = float(np.max(s_fin)) if s_fin.size else 2.0
            if s_max <= s_min:
                s_max = s_min + 1.0
            threshold = ec2.slider(
                f"Exceedance Threshold ({meta.units})",
                min_value=round(s_min, 3), max_value=round(s_max, 3),
                value=round(min(max(default_thr, s_min), s_max), 3),
            )
            exc_label = f"{meta.short_label} [{meta.units}]"
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                exc_series = np.where(clim_sd_at_sol > 1e-8, (ts_stats["mean"] - clim_ts_at_sol) / clim_sd_at_sol, np.nan)
            threshold = ec2.slider("Exceedance Threshold (σ anomaly)", 0.5, 5.0, 2.0, 0.1)
            exc_label = "Standardized Anomaly [σ]"

        exc_res = se.exceedance_and_events(exc_series, ls_arr, soy_arr, my_arr, threshold)
        em1, em2, em3, em4, em5 = st.columns(5)
        em1.metric("Storm Sols", f"{exc_res['storm_sols']}", f"{exc_res['storm_frac']*100:.1f}% of valid")
        em2.metric("Main Event Onset Ls", f"{exc_res['onset_ls']:.1f}°" if np.isfinite(exc_res["onset_ls"]) else "—")
        em3.metric("Main Event Peak Ls", f"{exc_res['peak_ls']:.1f}°" if np.isfinite(exc_res["peak_ls"]) else "—")
        em4.metric("Peak Magnitude", f"{exc_res['peak_mag']:.3f}" if np.isfinite(exc_res["peak_mag"]) else "—")
        em5.metric("Main Event Duration", f"{exc_res['total_duration']} sols")

        f_exc = pl.mpl_exceedance_curve(
            exc_res, threshold, exc_label,
            title=f"Exceedance & Return-Level Analysis — {meta.short_label} ({title_tag})",
        )
        render_mpl_with_download(f_exc, f"mars_{var_name}_{title_tag}_exceedance.png", key="dl_exc")

        events_df: pd.DataFrame = exc_res["events"]
        if not events_df.empty:
            st.markdown("##### Detected Exceedance Events")
            st.dataframe(events_df.sort_values("Peak", ascending=False), hide_index=True, use_container_width=True)
            st.download_button(
                "⬇ Download Events CSV",
                data=events_df.to_csv(index=False).encode("utf-8"),
                file_name=f"mars_{var_name}_{title_tag}_storm_events.csv",
                mime="text/csv",
            )
        else:
            st.info("No contiguous events exceeded the chosen threshold.")

    # --- 5D: Spatial Correlation / Teleconnection Map ---
    with diag_tab_d:
        rc1, rc2, rc3 = st.columns([1.1, 1.1, 1.0])
        ref_type = rc1.radio("Reference Region", options=["Single Grid Point", "Lat/Lon Box"], horizontal=True)
        hatch_ns = rc2.checkbox("Hatch p > 0.05 (non-significant)", value=True)
        remove_clim_corr = rc3.checkbox("Use Anomalies (recommended)", value=True)

        if ref_type == "Single Grid Point":
            cc1, cc2 = st.columns(2)
            ref_lat = cc1.slider("Reference Latitude (°N)", float(lats.min()), float(lats.max()), float(lats[np.argmin(np.abs(lats - 0.0))]), 3.0)
            ref_lon = cc2.slider("Reference Longitude (°E)", float(lons.min()), float(lons.max()), float(lons[np.argmin(np.abs(lons - (-60.0)))]), 3.0)
            i_lat = int(np.argmin(np.abs(lats - ref_lat)))
            i_lon = int(np.argmin(np.abs(lons - ref_lon)))
            ref_box = (float(lats[i_lat]), float(lats[i_lat]), float(lons[i_lon]), float(lons[i_lon]))
            corr_cube = vals.astype(np.float64)
            if remove_clim_corr:
                b_idx = np.clip((np.mod(ls_arr, 360.0) / float(clim["ls_bin_width"])).astype(np.int32), 0, len(clim["bin_centers"]) - 1)
                corr_cube = corr_cube - clim["grid_mean"][b_idx].astype(np.float64)
            ref_series = corr_cube[:, i_lat, i_lon]
        else:
            cc1, cc2 = st.columns(2)
            rlat = cc1.slider("Box Latitude (°N)", float(lats.min()), float(lats.max()), (-25.0, 25.0), 3.0)
            rlon = cc2.slider("Box Longitude (°E)", float(lons.min()), float(lons.max()), (-90.0, -30.0), 3.0)
            ref_box = (rlat[0], rlat[1], rlon[0], rlon[1])
            corr_cube = vals.astype(np.float64)
            if remove_clim_corr:
                b_idx = np.clip((np.mod(ls_arr, 360.0) / float(clim["ls_bin_width"])).astype(np.int32), 0, len(clim["bin_centers"]) - 1)
                corr_cube = corr_cube - clim["grid_mean"][b_idx].astype(np.float64)
            m_lat = (lats >= rlat[0]) & (lats <= rlat[1])
            m_lon = (lons >= rlon[0]) & (lons <= rlon[1])
            sub_box = corr_cube[:, m_lat, :][:, :, m_lon]
            ref_series = se.area_weighted_timeseries(sub_box, lats[m_lat])["mean"]

        if np.sum(np.isfinite(ref_series)) >= 10:
            r_map, p_map = se.spatial_correlation_map(corr_cube, ref_series, min_pairs=10)
            tag_c = "Anomalies vs MY24–36 Clim" if remove_clim_corr else "Raw Values"
            f_corr = pl.mpl_correlation_map(
                r_map, p_map, lats, lons, ref_box,
                title=f"Spatial Teleconnection Map (Pearson r) — {meta.short_label} ({title_tag}, {tag_c})",
                hatch_nonsig=hatch_ns,
            )
            render_mpl_with_download(f_corr, f"mars_{var_name}_{title_tag}_teleconnection.png", key="dl_corr")
        else:
            st.warning("Reference point/box has fewer than 10 valid sols after reliability masking.")

st.caption(
    "Data source: Montabone et al. (2015), *Icarus* 251, 65–95 (`doi:10.1016/j.icarus.2014.12.034`) · "
    "Built with xarray, SciPy, PyWavelets, statsmodels, Plotly, Matplotlib & Streamlit."
)
