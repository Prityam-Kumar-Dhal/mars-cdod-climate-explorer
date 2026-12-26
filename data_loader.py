"""Data discovery, caching, derived variable computation, and masking utilities
for Montabone et al. (2015) Martian Column Dust Optical Depth (CDOD) NetCDF files.
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import xarray as xr

DEFAULT_DATA_DIR = r"D:\krigedcdod_v2"
SOLS_PER_MY = 669
CORE_VARS = ("cdod610", "cdodtot", "cdodrel")
CORE_1D_VARS = ("SOY", "Ls")

# Known major Global Dust Storm (GDS) years and approximate active Ls windows
GDS_YEARS: Dict[int, Tuple[float, float]] = {
    25: (185.0, 310.0),
    28: (265.0, 320.0),
    34: (185.0, 260.0),
}

SPATIAL_PRESETS: Dict[str, Tuple[float, float, float, float]] = {
    "Global": (-90.0, 90.0, -180.0, 180.0),
    "Tropics (±30°)": (-30.0, 30.0, -180.0, 180.0),
    "Northern Mid-Lats (30°–60°N)": (30.0, 60.0, -180.0, 180.0),
    "Southern Mid-Lats (30°–60°S)": (-60.0, -30.0, -180.0, 180.0),
    "North Polar Cap (>60°N)": (60.0, 90.0, -180.0, 180.0),
    "South Polar Cap (<60°S)": (-90.0, -60.0, -180.0, 180.0),
    "Custom Box": (-90.0, 90.0, -180.0, 180.0),
}


@dataclass(frozen=True)
class VariableMeta:
    key: str
    label: str
    short_label: str
    units: str
    description: str
    cmap: str
    diverging_cmap: str = "RdBu_r"
    fmt: str = ".3f"


VAR_META: Dict[str, VariableMeta] = {
    "cdod610": VariableMeta(
        key="cdod610",
        label="cdod610 — Normalized CDOD (610 Pa, 9.3 μm)",
        short_label="CDOD₆₁₀",
        units="Pa/Pa",
        description="IR absorption column dust optical depth at 9.3 μm normalized to the 610 Pa reference pressure level.",
        cmap="inferno",
        fmt=".3f",
    ),
    "cdodtot": VariableMeta(
        key="cdodtot",
        label="cdodtot — Total Column CDOD (9.3 μm)",
        short_label="CDOD_tot",
        units="1",
        description="Total atmospheric column IR absorption dust optical depth down to the local surface.",
        cmap="magma",
        fmt=".3f",
    ),
    "cdodrel": VariableMeta(
        key="cdodrel",
        label="cdodrel — Kriging Reliability",
        short_label="Reliability",
        units="1",
        description="Kriging interpolation reliability metric (higher indicates stronger observational constraint; may slightly exceed 1.0 in v2-5).",
        cmap="viridis",
        fmt=".3f",
    ),
    "Ps": VariableMeta(
        key="Ps",
        label="Ps — Estimated Surface Pressure (derived)",
        short_label="Pₛ",
        units="Pa",
        description="Derived lazily as (cdodtot / cdod610) × 610.0 Pa; masks division-by-zero (cdod610 ≤ 1e-4) and non-physical values outside [50, 2000] Pa.",
        cmap="cividis",
        fmt=".1f",
    ),
}


def _parse_version_tuple(version_str: str) -> Tuple[int, ...]:
    nums = re.findall(r"\d+", version_str)
    return tuple(int(n) for n in nums) if nums else (0,)


def discover_files(data_dir: str = DEFAULT_DATA_DIR) -> Dict[int, Dict[str, str]]:
    """Discover Montabone dust scenario NetCDF files keyed by Martian Year integer.

    Matches `dustscenario_MY*_v2-0.nc` and falls back to any `dustscenario_MY*_v2-*.nc`
    version tag (e.g., v2-1 for MY33, v2-5 for MY34–MY36). When multiple versions exist
    for the same MY, the highest version tag is selected.
    """
    if not data_dir or not os.path.isdir(data_dir):
        return {}

    candidates = set(glob.glob(os.path.join(data_dir, "dustscenario_MY*_v2-0.nc")))
    candidates.update(glob.glob(os.path.join(data_dir, "dustscenario_MY*_v2-*.nc")))

    pattern = re.compile(r"dustscenario_MY(\d+)_v([0-9]+(?:-[0-9]+)*)\.nc$", re.IGNORECASE)
    found: Dict[int, Dict[str, str]] = {}

    for path in sorted(candidates):
        fname = os.path.basename(path)
        m = pattern.search(fname)
        if not m:
            continue
        my = int(m.group(1))
        ver = m.group(2)
        if my not in found or _parse_version_tuple(ver) > _parse_version_tuple(found[my]["version"]):
            found[my] = {"path": path, "version": ver, "filename": fname}

    return dict(sorted(found.items()))


def _open_netcdf(path: str) -> xr.Dataset:
    """Open NetCDF file using default engine with scipy fallback (NetCDF-3 classic)."""
    try:
        return xr.open_dataset(path, engine="scipy")
    except Exception:
        return xr.open_dataset(path)


@st.cache_data(show_spinner=False, max_entries=24)
def load_single_my(path: str, my: int, version: str = "") -> xr.Dataset:
    """Load a single Martian Year NetCDF file keeping only core variables and coords."""
    with _open_netcdf(path) as raw:
        keep_vars = [v for v in (*CORE_1D_VARS, *CORE_VARS) if v in raw.data_vars]
        ds = raw[keep_vars].load()

    # Normalize dtypes for consistent concatenation and memory efficiency
    for v in CORE_VARS:
        if v in ds:
            ds[v] = ds[v].astype(np.float32)
    if "Ls" in ds:
        ds["Ls"] = ds["Ls"].astype(np.float32)
    if "SOY" in ds:
        ds["SOY"] = ds["SOY"].astype(np.int32)

    # Ensure strictly ascending geographic coordinates (raw NetCDF latitude is descending 88.5 -> -88.5)
    if "latitude" in ds.coords and ds["latitude"].size > 1 and float(ds["latitude"][0]) > float(ds["latitude"][-1]):
        ds = ds.sortby("latitude")
    if "longitude" in ds.coords and ds["longitude"].size > 1 and float(ds["longitude"][0]) > float(ds["longitude"][-1]):
        ds = ds.sortby("longitude")

    soy = ds["SOY"].values.astype(np.int32)
    mars_time = my * SOLS_PER_MY + soy
    ds = ds.assign_coords(
        MY=("Time", np.full(ds.sizes["Time"], my, dtype=np.int32)),
        mars_time=("Time", mars_time),
        SOY_coord=("Time", soy),
        Ls_coord=("Time", ds["Ls"].values.astype(np.float32)),
    )
    ds.attrs["MY"] = int(my)
    ds.attrs["version"] = version
    ds.attrs["source_file"] = os.path.basename(path)
    return ds


@st.cache_data(show_spinner=False, max_entries=6)
def load_multi_my(file_items: Tuple[Tuple[int, str, str], ...]) -> xr.Dataset:
    """Load and concatenate multiple Martian Years along a continuous Martian time index."""
    datasets: List[xr.Dataset] = []
    for my, path, ver in file_items:
        d = load_single_my(path, my, ver)
        # Swap Time index to continuous mars_time so concatenation is strictly monotonic
        d = d.assign_coords(sol_of_year=("Time", d["Time"].values.astype(np.float32)))
        d = d.assign_coords(Time=d["mars_time"].values.astype(np.int64))
        datasets.append(d)

    combined = xr.concat(datasets, dim="Time")
    combined = combined.sortby("Time")
    combined.attrs["years"] = [my for my, _, _ in file_items]
    return combined


def get_variable_dataarray(
    ds: xr.Dataset,
    var_name: str,
    min_rel: float = 0.0,
    ps_bounds: Tuple[float, float] = (50.0, 2000.0),
    apply_rel_mask_to_rel: bool = False,
) -> xr.DataArray:
    """Extract a variable or lazily compute derived surface pressure Ps, applying reliability mask.

    For `cdodrel` itself, reliability masking is skipped by default so the user can inspect
    the full reliability field alongside masked diagnostics.
    """
    if var_name == "Ps":
        c610 = ds["cdod610"].astype(np.float32)
        ctot = ds["cdodtot"].astype(np.float32)
        valid_denom = c610 > 1e-4
        ps = xr.where(valid_denom, (ctot / c610.where(valid_denom)) * 610.0, np.nan)
        ps = ps.where((ps >= ps_bounds[0]) & (ps <= ps_bounds[1]))
        da = ps.astype(np.float32)
        da.name = "Ps"
        da.attrs = {
            "long_name": "Estimated Surface Pressure",
            "units": "Pa",
        }
    else:
        da = ds[var_name].astype(np.float32).copy()

    if min_rel > 0.0 and "cdodrel" in ds:
        if var_name != "cdodrel" or apply_rel_mask_to_rel:
            da = da.where(ds["cdodrel"] >= min_rel)

    return da


def apply_spatial_subset(
    da: xr.DataArray,
    lat_range: Tuple[float, float],
    lon_range: Tuple[float, float],
) -> xr.DataArray:
    """Subset a DataArray to the selected lat/lon bounding box (order-independent)."""
    lat_min, lat_max = sorted(lat_range)
    lon_min, lon_max = sorted(lon_range)

    lat_vals = da.latitude.values
    lat_mask = (lat_vals >= lat_min) & (lat_vals <= lat_max)
    if np.any(lat_mask):
        sub = da.isel(latitude=np.where(lat_mask)[0])
    else:
        nearest_i = int(np.argmin(np.abs(lat_vals - 0.5 * (lat_min + lat_max))))
        sub = da.isel(latitude=[nearest_i])

    lon_vals = sub.longitude.values
    lon_mask = (lon_vals >= lon_min) & (lon_vals <= lon_max)
    if np.any(lon_mask):
        sub = sub.isel(longitude=np.where(lon_mask)[0])
    else:
        nearest_j = int(np.argmin(np.abs(lon_vals - 0.5 * (lon_min + lon_max))))
        sub = sub.isel(longitude=[nearest_j])
    return sub


def ls_in_window_mask(ls_vals: np.ndarray, ls_start: float, ls_end: float) -> np.ndarray:
    """Boolean mask for Solar Longitude values within [ls_start, ls_end], handling 0/360 wrap."""
    ls_mod = np.mod(ls_vals, 360.0)
    s = ls_start % 360.0
    e = ls_end % 360.0
    if abs(ls_end - ls_start) >= 359.9:
        return np.ones_like(ls_mod, dtype=bool)
    if s <= e:
        return (ls_mod >= s) & (ls_mod <= e)
    return (ls_mod >= s) | (ls_mod <= e)


def soy_to_ls_map(ds: xr.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Return sorted 1-year SOY (1..669) and corresponding Ls (0..360) lookup arrays."""
    soy = ds["SOY"].values.astype(np.int32)
    ls = ds["Ls"].values.astype(np.float32)
    df = pd.DataFrame({"SOY": soy, "Ls": ls}).groupby("SOY", as_index=False)["Ls"].median()
    df = df.sort_values("SOY")
    return df["SOY"].values, df["Ls"].values


def soy_to_ls(soy: int, soy_ref: np.ndarray, ls_ref: np.ndarray) -> float:
    idx = int(np.argmin(np.abs(soy_ref - soy)))
    return float(ls_ref[idx])


def ls_to_soy(ls_target: float, soy_ref: np.ndarray, ls_ref: np.ndarray) -> int:
    """Circular distance match from target Ls to closest Sol-of-Year."""
    diff = np.abs((ls_ref - ls_target + 180.0) % 360.0 - 180.0)
    idx = int(np.argmin(diff))
    return int(soy_ref[idx])


@st.cache_data(show_spinner=False, max_entries=16)
def compute_full_climatology_cached(
    file_items: Tuple[Tuple[int, str, str], ...],
    var_name: str,
    min_rel: float,
    lat_range: Tuple[float, float],
    lon_range: Tuple[float, float],
    ls_bin_width: float = 5.0,
) -> Dict[str, np.ndarray]:
    """Compute MY-wide Ls-binned spatial climatology (mean, std) and regional scalar climatology.

    Computing this lazily over the full archive enables accurate anomalies relative to
    the MY24–MY36 climatological Ls cycle even when viewing a single Martian Year.
    """
    n_bins = int(round(360.0 / ls_bin_width))
    bin_edges = np.linspace(0.0, 360.0, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # Use first file to get target grid dimensions after spatial subset
    sample_ds = load_single_my(file_items[0][1], file_items[0][0], file_items[0][2])
    sample_da = apply_spatial_subset(
        get_variable_dataarray(sample_ds, var_name, min_rel=min_rel),
        lat_range,
        lon_range,
    )
    lats = sample_da.latitude.values.astype(np.float64)
    lons = sample_da.longitude.values.astype(np.float64)
    nlat, nlon = len(lats), len(lons)

    # Accumulate Welford-free exact sum, sumsq, count (float64) per Ls bin
    grid_sum = np.zeros((n_bins, nlat, nlon), dtype=np.float64)
    grid_sumsq = np.zeros((n_bins, nlat, nlon), dtype=np.float64)
    grid_cnt = np.zeros((n_bins, nlat, nlon), dtype=np.int32)

    # Regional area-weighted time-series climatology per Ls bin
    cos_w = np.clip(np.cos(np.deg2rad(lats)), 0.0, None)[:, None]  # (nlat, 1)
    ts_values_by_bin: List[List[float]] = [[] for _ in range(n_bins)]

    for my, path, ver in file_items:
        ds = load_single_my(path, my, ver)
        da = apply_spatial_subset(
            get_variable_dataarray(ds, var_name, min_rel=min_rel),
            lat_range,
            lon_range,
        )
        arr = da.values.astype(np.float64)  # (T, nlat, nlon)
        ls_vals = np.mod(ds["Ls"].values.astype(np.float64), 360.0)
        bin_idx = np.clip((ls_vals / ls_bin_width).astype(np.int32), 0, n_bins - 1)

        # Regional cos(lat)-weighted mean for each sol
        finite = np.isfinite(arr)
        w3 = np.broadcast_to(cos_w[None, :, :], arr.shape)
        w_sum = np.sum(np.where(finite, w3, 0.0), axis=(1, 2))
        val_sum = np.sum(np.where(finite, arr * w3, 0.0), axis=(1, 2))
        sol_means = np.where(w_sum > 0, val_sum / np.where(w_sum > 0, w_sum, 1.0), np.nan)

        for b in range(n_bins):
            sel = bin_idx == b
            if not np.any(sel):
                continue
            block = arr[sel]
            fin = np.isfinite(block)
            grid_sum[b] += np.where(fin, block, 0.0).sum(axis=0)
            grid_sumsq[b] += np.where(fin, block * block, 0.0).sum(axis=0)
            grid_cnt[b] += fin.sum(axis=0)
            vals_b = sol_means[sel]
            vals_b = vals_b[np.isfinite(vals_b)]
            if vals_b.size:
                ts_values_by_bin[b].extend(vals_b.tolist())

    with np.errstate(invalid="ignore", divide="ignore"):
        grid_mean = np.where(grid_cnt > 0, grid_sum / grid_cnt, np.nan)
        grid_var = np.where(
            grid_cnt > 1,
            np.maximum(0.0, (grid_sumsq - grid_cnt * grid_mean * grid_mean) / (grid_cnt - 1)),
            np.nan,
        )
        grid_std = np.sqrt(grid_var)

    ts_mean = np.full(n_bins, np.nan, dtype=np.float64)
    ts_std = np.full(n_bins, np.nan, dtype=np.float64)
    ts_min = np.full(n_bins, np.nan, dtype=np.float64)
    ts_max = np.full(n_bins, np.nan, dtype=np.float64)
    ts_median = np.full(n_bins, np.nan, dtype=np.float64)

    for b in range(n_bins):
        if ts_values_by_bin[b]:
            vb = np.asarray(ts_values_by_bin[b], dtype=np.float64)
            ts_mean[b] = np.mean(vb)
            ts_std[b] = np.std(vb, ddof=1) if vb.size > 1 else 0.0
            ts_min[b] = np.min(vb)
            ts_max[b] = np.max(vb)
            ts_median[b] = np.median(vb)

    return {
        "bin_centers": bin_centers,
        "bin_edges": bin_edges,
        "ls_bin_width": np.float64(ls_bin_width),
        "lats": lats,
        "lons": lons,
        "grid_mean": grid_mean.astype(np.float32),
        "grid_std": grid_std.astype(np.float32),
        "ts_mean": ts_mean,
        "ts_std": ts_std,
        "ts_min": ts_min,
        "ts_max": ts_max,
        "ts_median": ts_median,
    }


def interp_climatology_to_ls(
    ls_targets: np.ndarray,
    bin_centers: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Circularly interpolate 1D Ls-binned climatology values onto arbitrary Ls angles."""
    ls_mod = np.mod(np.asarray(ls_targets, dtype=np.float64), 360.0)
    finite = np.isfinite(values)
    if not np.any(finite):
        return np.full_like(ls_mod, np.nan, dtype=np.float64)
    bc = bin_centers[finite]
    vv = values[finite]
    # Wrap both ends for seamless 0°/360° continuity
    bc_ext = np.concatenate([bc[-1:] - 360.0, bc, bc[:1] + 360.0])
    vv_ext = np.concatenate([vv[-1:], vv, vv[:1]])
    return np.interp(ls_mod, bc_ext, vv_ext)
