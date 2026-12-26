# Martian CDOD Climate Diagnostics Explorer (MY24–MY36)

Interactive Python Streamlit web application to inspect, compare, and run meteorological and climate-science statistical diagnostics on Montabone et al. (2015) kriged Martian Column Dust Optical Depth (CDOD) NetCDF files across MY24–MY36.

## Project Structure

- `app.py` — Interactive Streamlit UI with sidebar controls, synchronized `SOY`↔`Ls` selectors, spatial domain masks, and 5 diagnostic tabs.
- `data_loader.py` — Automatic NetCDF discovery (`v2-0.nc` with fallback to `v2-1.nc`, `v2-5.nc`, etc.), `scipy` NetCDF-3 reader, `@st.cache_data` single- and multi-MY concatenation along continuous Martian time (`MY * 669 + SOY`), lazy derived surface pressure `Ps = (cdodtot / cdod610) * 610.0`, and cached MY24–MY36 `Ls`-binned climatology.
- `stats_engine.py` — `cos(lat)` area-weighted reductions, circular-longitude storm centroid, descriptive statistics, ACF/PACF persistence, FFT periodogram, complex Morlet Wavelet transform (with Torrence & Compo COI and AR(1) 95% significance contour), area-weighted EOF/PCA decomposition, exceedance/return-level and storm-spell tracking, and vectorized Pearson teleconnection maps.
- `plots.py` — Interactive Plotly views and publication-grade Matplotlib figures (bold titles/labels/ticks, explicit units, `MY`/`Ls` annotations, 300 DPI PNG export).
- `requirements.txt` — Python package dependencies.

## Quick Start

1. Download this repository
2. Install dependencies (optional if using Anaconda environment that already includes them):

   ```bash
   pip install -r requirements.txt
   ```

3. Download the Martian CDOD NetCDF files (dustscenario_MY*_v2-*.nc) from Mars Climate Database, Dustscenario 

4. Open Terminal/PowerShell inside the downloaded repository 
5. Launch the app:

   ```bash
   streamlit run app.py
   ```
6. import the data by pasting the files path in the top left corner and press enter
## Data Notes

- Supports `dustscenario_MY*_v2-0.nc` (MY24–MY32), `v2-1.nc` (MY33), and `v2-5.nc` (MY34–MY36), automatically picking the highest version tag per Martian Year and ignoring extra version-specific metadata variables (`minMJD`, `maxMJD`, `aveMJD`) during concatenation.
- Uses `xarray` with the `scipy` backend (no separate `netCDF4` library required for NetCDF-3 classic files).
- Derived surface pressure `Ps` masks division-by-zero (`cdod610 <= 1e-4`) and non-physical values outside `[50, 2000]` Pa.
- Kriging reliability (`cdodrel`) can slightly exceed `1.0` in `v2-5` files; dust variables are masked by `cdodrel >= threshold` while the reliability layer itself stays visible for inspection.

## Reference

Montabone, L., et al. (2015), *Eight-year climatology of dust optical depth on Mars*, Icarus, 251, 65–95, doi:10.1016/j.icarus.2014.12.034.
