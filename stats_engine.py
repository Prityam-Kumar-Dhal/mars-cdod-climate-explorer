"""Meteorological and climate-science statistical diagnostics engine for Martian CDOD data.

Includes:
- cos(lat) area-weighted reductions and Hovmöller profiles
- Opacity-weighted dust storm centroid with circular longitude averaging
- Descriptive distribution metrics and normality diagnostics
- ACF / PACF persistence timescales
- FFT Power Spectral Density and complex Morlet Wavelet transform with COI & AR(1) significance
- Area-weighted EOF / PCA decomposition
- Extreme value / exceedance curves and storm-spell event tracking
- Vectorized spatial Pearson correlation (teleconnection) maps
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pywt
from scipy import signal, stats
from statsmodels.tsa.stattools import acf, pacf


def coslat_weights(lats: np.ndarray) -> np.ndarray:
    """Return normalized-ready cos(lat) weights clipped to >= 0."""
    return np.clip(np.cos(np.deg2rad(np.asarray(lats, dtype=np.float64))), 0.0, None)


def area_weighted_timeseries(
    values: np.ndarray,
    lats: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute cos(lat)-weighted spatial mean, std, max, P95, and valid fraction per sol.

    Parameters
    ----------
    values : ndarray, shape (T, nlat, nlon)
    lats : ndarray, shape (nlat,)
    """
    arr = np.asarray(values, dtype=np.float64)
    w_lat = coslat_weights(lats)
    w2d = np.broadcast_to(w_lat[:, None], arr.shape[1:])
    w3d = np.broadcast_to(w2d[None, :, :], arr.shape)

    finite = np.isfinite(arr)
    w_masked = np.where(finite, w3d, 0.0)
    w_sum = w_masked.sum(axis=(1, 2))
    safe_wsum = np.where(w_sum > 0, w_sum, np.nan)

    mean_ts = np.sum(np.where(finite, arr * w3d, 0.0), axis=(1, 2)) / safe_wsum
    diff_sq = np.where(finite, (arr - mean_ts[:, None, None]) ** 2 * w3d, 0.0)
    std_ts = np.sqrt(np.sum(diff_sq, axis=(1, 2)) / safe_wsum)

    with np.errstate(all="ignore"):
        max_ts = np.nanmax(arr, axis=(1, 2))
        p95_ts = np.nanpercentile(arr, 95, axis=(1, 2))

    # Replace all-NaN warnings cleanly
    all_nan = ~np.any(finite, axis=(1, 2))
    max_ts = np.where(all_nan, np.nan, max_ts)
    p95_ts = np.where(all_nan, np.nan, p95_ts)

    valid_frac = finite.mean(axis=(1, 2))
    return {
        "mean": mean_ts,
        "std": std_ts,
        "max": max_ts,
        "p95": p95_ts,
        "valid_frac": valid_frac,
    }


def storm_centroid(
    field2d: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    sigma_threshold: float = 1.5,
) -> Optional[Dict[str, float]]:
    """Compute opacity-weighted centroid (lat_c, lon_c) for pixels exceeding mean + sigma*std.

    Uses circular vector averaging for longitude so storms straddling ±180° do not wrap to 0°.
    """
    arr = np.asarray(field2d, dtype=np.float64)
    finite = np.isfinite(arr)
    if np.count_nonzero(finite) < 5:
        return None

    vals = arr[finite]
    mu = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    thresh = mu + sigma_threshold * sd

    mask = finite & (arr >= thresh)
    n_pix = int(np.count_nonzero(mask))
    if n_pix == 0:
        return None

    lat_g, lon_g = np.meshgrid(lats, lons, indexing="ij")
    weights = np.maximum(arr[mask] - mu, 0.0) * np.clip(np.cos(np.deg2rad(lat_g[mask])), 0.0, None)
    if np.sum(weights) <= 0:
        weights = np.maximum(arr[mask], 0.0)
    w_sum = float(np.sum(weights))
    if w_sum <= 0:
        return None

    lat_c = float(np.sum(weights * lat_g[mask]) / w_sum)
    lon_rad = np.deg2rad(lon_g[mask])
    sin_m = float(np.sum(weights * np.sin(lon_rad)) / w_sum)
    cos_m = float(np.sum(weights * np.cos(lon_rad)) / w_sum)
    lon_c = float(np.rad2deg(np.arctan2(sin_m, cos_m)))

    return {
        "lat_c": lat_c,
        "lon_c": lon_c,
        "threshold": thresh,
        "n_pixels": n_pix,
        "peak": float(np.max(arr[mask])),
        "mean_above": float(np.mean(arr[mask])),
    }


def hovmoller_lat(values: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Zonal mean (over longitude) yielding shape (T, nlat)."""
    del lons
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmean(values, axis=2)
    return out


def hovmoller_lon(values: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """cos(lat)-weighted meridional mean (over latitude) yielding shape (T, nlon)."""
    arr = np.asarray(values, dtype=np.float64)
    w = coslat_weights(lats)[None, :, None]
    fin = np.isfinite(arr)
    w_sum = np.sum(np.where(fin, w, 0.0), axis=1)
    v_sum = np.sum(np.where(fin, arr * w, 0.0), axis=1)
    return np.where(w_sum > 0, v_sum / np.where(w_sum > 0, w_sum, 1.0), np.nan)


def descriptive_metrics(
    values: np.ndarray,
    total_grid_points: Optional[int] = None,
) -> Dict[str, float]:
    """Compute comprehensive meteorological descriptive statistics on a 1D/ND array."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n_total = int(total_grid_points) if total_grid_points is not None else int(arr.size)
    valid = arr[np.isfinite(arr)]
    n_valid = int(valid.size)
    valid_frac = (n_valid / n_total) if n_total > 0 else np.nan

    if n_valid == 0:
        return {k: np.nan for k in (
            "Mean", "Median", "Std", "Variance", "Skewness", "Excess Kurtosis",
            "IQR", "P90", "P95", "P99", "CV", "Min", "Max", "Valid Fraction", "N Valid"
        )}

    mean = float(np.mean(valid))
    median = float(np.median(valid))
    std = float(np.std(valid, ddof=1)) if n_valid > 1 else 0.0
    var = float(std ** 2)
    skew = float(stats.skew(valid, bias=False)) if n_valid > 2 else np.nan
    kurt = float(stats.kurtosis(valid, fisher=True, bias=False)) if n_valid > 3 else np.nan
    q25, p90, p95, p99, q75 = np.percentile(valid, [25, 90, 95, 99, 75])
    iqr = float(q75 - q25)
    cv = float(std / mean) if abs(mean) > 1e-12 else np.nan

    return {
        "Mean": mean,
        "Median": median,
        "Std": std,
        "Variance": var,
        "Skewness": skew,
        "Excess Kurtosis": kurt,
        "IQR": iqr,
        "P90": float(p90),
        "P95": float(p95),
        "P99": float(p99),
        "CV": cv,
        "Min": float(np.min(valid)),
        "Max": float(np.max(valid)),
        "Valid Fraction": float(valid_frac),
        "N Valid": float(n_valid),
    }


def _fill_1d_gaps(series: np.ndarray) -> Tuple[np.ndarray, int]:
    """Linearly interpolate interior/edge NaNs in a 1D series for spectral/ACF analysis."""
    s = np.asarray(series, dtype=np.float64)
    fin = np.isfinite(s)
    n_missing = int(np.count_nonzero(~fin))
    if n_missing == 0 or np.count_nonzero(fin) < 2:
        return s, n_missing
    x = np.arange(s.size)
    filled = np.interp(x, x[fin], s[fin])
    return filled, n_missing


def compute_acf_pacf(series: np.ndarray, max_lag: int = 60) -> Dict[str, np.ndarray]:
    """Compute ACF and PACF with 95% Bartlett/large-sample confidence bands."""
    filled, n_missing = _fill_1d_gaps(series)
    n = len(filled)
    nlags = max(5, min(int(max_lag), n // 2 - 2))
    acf_vals, acf_ci = acf(filled, nlags=nlags, alpha=0.05, fft=True)
    try:
        pacf_vals, pacf_ci = pacf(filled, nlags=nlags, alpha=0.05, method="ywm")
    except Exception:
        pacf_vals = np.full(nlags + 1, np.nan)
        pacf_ci = np.full((nlags + 1, 2), np.nan)

    # Approximate e-folding decorrelation timescale (first lag where ACF <= 1/e)
    below = np.where(acf_vals <= np.exp(-1.0))[0]
    efold = int(below[0]) if len(below) else -1

    return {
        "lags": np.arange(nlags + 1),
        "acf": acf_vals,
        "acf_ci_low": acf_ci[:, 0] - acf_vals,
        "acf_ci_high": acf_ci[:, 1] - acf_vals,
        "pacf": pacf_vals,
        "pacf_ci_low": pacf_ci[:, 0] - pacf_vals,
        "pacf_ci_high": pacf_ci[:, 1] - pacf_vals,
        "ci_95": 1.96 / np.sqrt(max(n, 1)),
        "efolding_sols": efold,
        "n_missing": n_missing,
    }


def compute_fft_psd(series: np.ndarray, dt: float = 1.0) -> Dict[str, np.ndarray]:
    """Compute detrended, Hann-windowed FFT Power Spectral Density (periodogram)."""
    filled, n_missing = _fill_1d_gaps(series)
    if len(filled) < 8 or not np.all(np.isfinite(filled)):
        raise ValueError("Insufficient valid samples for spectral analysis.")

    detrended = signal.detrend(filled, type="linear")
    freqs, psd = signal.periodogram(detrended, fs=1.0 / dt, window="hann", scaling="density")
    pos = freqs > 0
    freqs = freqs[pos]
    psd = psd[pos]
    periods = 1.0 / freqs

    # Top 5 dominant peaks
    peak_idx, _ = signal.find_peaks(psd)
    if peak_idx.size > 0:
        order = peak_idx[np.argsort(psd[peak_idx])[::-1]][:5]
        top_periods = periods[order]
        top_power = psd[order]
    else:
        i_max = int(np.argmax(psd))
        top_periods = np.array([periods[i_max]])
        top_power = np.array([psd[i_max]])

    return {
        "freqs": freqs,
        "periods": periods,
        "psd": psd,
        "top_periods": top_periods,
        "top_power": top_power,
        "n_missing": n_missing,
    }


def compute_morlet_wavelet(
    series: np.ndarray,
    dt: float = 1.0,
    min_period: float = 4.0,
    max_period: Optional[float] = None,
    n_scales: int = 84,
) -> Dict[str, np.ndarray]:
    """Compute complex Morlet CWT power spectrum with cone of influence and AR(1) 95% contour."""
    filled, n_missing = _fill_1d_gaps(series)
    n = len(filled)
    if n < 16 or not np.all(np.isfinite(filled)):
        raise ValueError("Insufficient valid samples for wavelet analysis.")

    x = signal.detrend(filled, type="linear")
    std = float(np.std(x))
    if std <= 0:
        std = 1.0
    x_norm = x / std

    if max_period is None:
        max_period = min(max(30.0, n * dt * 0.65), 1600.0)
    max_period = max(max_period, min_period * 2.0)

    wavelet = "cmor1.5-1.0"  # Bandwidth=1.5, Center freq=1.0 (classic Morlet)
    periods = np.geomspace(min_period, max_period, n_scales)
    fc = pywt.central_frequency(wavelet)
    scales = periods * fc / dt

    coefs, freqs = pywt.cwt(x_norm, scales, wavelet, sampling_period=dt)
    power = (np.abs(coefs) ** 2)
    actual_periods = 1.0 / freqs

    # Torrence & Compo (1998) cone of influence for Morlet: sqrt(2) * s_e-folding ≈ sqrt(2) * t_edge
    t_idx = np.arange(n, dtype=np.float64)
    edge_dist = np.minimum(t_idx, n - 1 - t_idx) * dt
    # Convert edge distance to equivalent Fourier period bound
    coi = np.maximum(edge_dist / np.sqrt(2.0) * 1.03, min_period * 0.5)

    # AR(1) red-noise theoretical background spectrum for 95% significance (chi2_2 / 2 ≈ 2.996)
    alpha = float(np.corrcoef(x_norm[:-1], x_norm[1:])[0, 1]) if n > 2 else 0.0
    alpha = float(np.clip(alpha, 0.0, 0.99))
    freq_norm = freqs * dt  # cycles per sample
    red_noise = (1.0 - alpha ** 2) / (1.0 + alpha ** 2 - 2.0 * alpha * np.cos(2.0 * np.pi * freq_norm))
    sig95_ratio = power / (red_noise[:, None] * 2.9957)

    # Global wavelet spectrum (time-averaged power per period)
    gws = np.mean(power, axis=1)
    gws_sig95 = red_noise * 2.9957

    return {
        "periods": actual_periods,
        "power": power,
        "coi": coi,
        "sig95": sig95_ratio,
        "gws": gws,
        "gws_sig95": gws_sig95,
        "alpha_ar1": alpha,
        "n_missing": n_missing,
    }


def compute_eof_pca(
    values: np.ndarray,
    lats: np.ndarray,
    n_modes: int = 3,
    n_scree: int = 10,
    min_valid_time_frac: float = 0.5,
) -> Dict[str, np.ndarray]:
    """Compute area-weighted EOF/PCA modes from anomaly cube (T, nlat, nlon)."""
    arr = np.asarray(values, dtype=np.float64)
    nt, nlat, nlon = arr.shape
    if nt < 6:
        raise ValueError("At least 6 time steps are required for EOF/PCA decomposition.")

    flat = arr.reshape(nt, nlat * nlon)
    # Remove temporal mean at each grid cell to form anomalies
    with np.errstate(all="ignore"):
        cell_mean = np.nanmean(flat, axis=0)
    anom = flat - cell_mean[None, :]

    # Keep columns with sufficient valid observations
    valid_frac = np.isfinite(anom).mean(axis=0)
    keep_cols = valid_frac >= min_valid_time_frac
    if np.count_nonzero(keep_cols) < max(n_modes + 2, 10):
        raise ValueError("Too few valid grid cells after reliability masking for EOF/PCA.")

    sub = anom[:, keep_cols]
    # Impute residual masked entries with 0 (anomaly mean)
    sub = np.where(np.isfinite(sub), sub, 0.0)

    # Weight by sqrt(cos(lat)) so covariance reflects true planetary area
    w_lat = np.sqrt(coslat_weights(lats))
    w_2d = np.broadcast_to(w_lat[:, None], (nlat, nlon)).ravel()
    w_keep = w_2d[keep_cols]
    w_safe = np.where(w_keep > 1e-8, w_keep, 1e-8)

    X = sub * w_keep[None, :]
    # Fast economy SVD
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    eigvals = (S ** 2) / max(nt - 1, 1)
    total_var = float(np.sum(eigvals))
    if total_var <= 0:
        raise ValueError("Zero variance in selected domain; cannot compute EOF/PCA.")
    explained = eigvals / total_var

    k = min(n_modes, len(S))
    eofs = np.full((k, nlat, nlon), np.nan, dtype=np.float64)
    pcs = np.zeros((k, nt), dtype=np.float64)

    for i in range(k):
        # Sign convention: positive skewness / max-magnitude cell positive for interpretability
        spatial_w = Vt[i]
        spatial_phys = (spatial_w / w_safe) * (S[i] / np.sqrt(max(nt - 1, 1)))
        pc = U[:, i] * np.sqrt(max(nt - 1, 1))  # unit-variance standardized PC
        if np.nanmean(spatial_phys) < 0:
            spatial_phys = -spatial_phys
            pc = -pc
        buf = np.full(nlat * nlon, np.nan, dtype=np.float64)
        buf[keep_cols] = spatial_phys
        eofs[i] = buf.reshape(nlat, nlon)
        pcs[i] = pc

    return {
        "eofs": eofs,
        "pcs": pcs,
        "explained_ratio": explained[: min(n_scree, len(explained))],
        "cum_explained": np.cumsum(explained[: min(n_scree, len(explained))]),
        "n_valid_cells": int(np.count_nonzero(keep_cols)),
    }


def exceedance_and_events(
    series: np.ndarray,
    ls_vals: np.ndarray,
    soy_vals: np.ndarray,
    my_vals: np.ndarray,
    threshold: float,
) -> Dict[str, object]:
    """Compute empirical exceedance / return-period curve and contiguous storm-spell events."""
    s = np.asarray(series, dtype=np.float64)
    fin = np.isfinite(s)
    valid = np.sort(s[fin])[::-1]  # descending
    n_valid = len(valid)
    if n_valid == 0:
        return {
            "sorted_vals": np.array([]),
            "exceed_prob": np.array([]),
            "return_period_sols": np.array([]),
            "storm_sols": 0,
            "storm_frac": 0.0,
            "events": pd.DataFrame(),
            "onset_ls": np.nan,
            "peak_ls": np.nan,
            "peak_mag": np.nan,
            "total_duration": 0,
        }

    ranks = np.arange(1, n_valid + 1, dtype=np.float64)
    exceed_prob = ranks / (n_valid + 1.0)
    return_period_sols = 1.0 / exceed_prob

    above = fin & (s >= threshold)
    storm_sols = int(np.count_nonzero(above))
    storm_frac = storm_sols / n_valid

    # Find contiguous exceedance spells
    events: List[Dict[str, object]] = []
    padded = np.concatenate([[False], above, [False]])
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0]  # exclusive

    for idx, (st_i, en_i) in enumerate(zip(starts, ends), start=1):
        seg = s[st_i:en_i]
        rel_peak = int(np.nanargmax(seg))
        pk_i = st_i + rel_peak
        events.append({
            "Event": idx,
            "MY_start": int(my_vals[st_i]),
            "SOY_onset": int(soy_vals[st_i]),
            "Ls_onset": round(float(ls_vals[st_i]), 1),
            "MY_peak": int(my_vals[pk_i]),
            "Ls_peak": round(float(ls_vals[pk_i]), 1),
            "Peak": round(float(s[pk_i]), 4),
            "Mean": round(float(np.nanmean(seg)), 4),
            "Duration_sols": int(en_i - st_i),
        })

    events_df = pd.DataFrame(events)
    if not events_df.empty:
        main_ev = events_df.loc[events_df["Peak"].idxmax()]
        onset_ls = float(main_ev["Ls_onset"])
        peak_ls = float(main_ev["Ls_peak"])
        peak_mag = float(main_ev["Peak"])
        total_duration = int(main_ev["Duration_sols"])
    else:
        onset_ls = np.nan
        peak_ls = np.nan
        peak_mag = float(np.nanmax(s)) if n_valid else np.nan
        total_duration = 0

    return {
        "sorted_vals": valid,
        "exceed_prob": exceed_prob,
        "return_period_sols": return_period_sols,
        "storm_sols": storm_sols,
        "storm_frac": storm_frac,
        "events": events_df,
        "onset_ls": onset_ls,
        "peak_ls": peak_ls,
        "peak_mag": peak_mag,
        "total_duration": total_duration,
    }


def spatial_correlation_map(
    values: np.ndarray,
    ref_series: np.ndarray,
    min_pairs: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized Pearson r and two-sided p-value map between ref_series (T,) and values (T, nlat, nlon)."""
    arr = np.asarray(values, dtype=np.float64)
    nt, nlat, nlon = arr.shape
    flat = arr.reshape(nt, nlat * nlon)
    ref = np.asarray(ref_series, dtype=np.float64)[:, None]

    valid = np.isfinite(flat) & np.isfinite(ref)
    n_pairs = valid.sum(axis=0).astype(np.float64)

    x = np.where(valid, ref, 0.0)
    y = np.where(valid, flat, 0.0)

    safe_n = np.where(n_pairs >= min_pairs, n_pairs, np.nan)
    mx = x.sum(axis=0) / safe_n
    my = y.sum(axis=0) / safe_n

    dx = np.where(valid, x - mx[None, :], 0.0)
    dy = np.where(valid, y - my[None, :], 0.0)

    cov = (dx * dy).sum(axis=0)
    sx = np.sqrt((dx * dx).sum(axis=0))
    sy = np.sqrt((dy * dy).sum(axis=0))
    denom = sx * sy

    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where((n_pairs >= min_pairs) & (denom > 1e-12), cov / denom, np.nan)
        r = np.clip(r, -1.0, 1.0)
        df = n_pairs - 2.0
        t_stat = r * np.sqrt(df / np.maximum(1.0 - r * r, 1e-12))
        pval = np.where(np.isfinite(r) & (df > 0), 2.0 * stats.t.sf(np.abs(t_stat), df), np.nan)

    return r.reshape(nlat, nlon), pval.reshape(nlat, nlon)
