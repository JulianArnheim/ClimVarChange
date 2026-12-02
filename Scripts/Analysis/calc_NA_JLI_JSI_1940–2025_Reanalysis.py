"""
Calculate Jet Latitude Index (JLI) and Jet Speed Index (JSI) from White et al. (2019) or Bracegirdle (2022) at single levels,
plus the low-pass filtered 700–925 hPa mean index of Woollings et al. (2010), from ERA5 reanalysis

Notes
-----
    Data : https://cds.climate.copernicus.eu/cdsapp#!/search?type=dataset
    Author : Julian B Arnheim
"""

### Import modules
from scipy.interpolate import CubicSpline
import numpy as np
import os
import time
import xarray as xr

def compute_JLI_JSI(u_day, lats, band_width=1):
    ### Latitude band around the maximum daily zonal wind
    max_lat = lats[np.argmax(u_day)]
    in_band = (lats >= max_lat - band_width / 2) & (lats <= max_lat + band_width / 2)
    ### Skip if too few latitude points
    if in_band.sum() < 3:
        return np.nan, np.nan
    ### Cubic spline interpolation, then JLI and JSI at the interpolated maximum
    lat_interp = np.linspace(float(lats[in_band].min()), float(lats[in_band].max()), 10000)
    u_interp = CubicSpline(lats[in_band], u_day[in_band])(lat_interp)
    return lat_interp[np.argmax(u_interp)], u_interp[np.argmax(u_interp)]

def format_time(seconds):
    hours, minutes = int(seconds // 3600), int((seconds % 3600) // 60)
    return '{:02d}:{:02d}:{:.2f}'.format(hours, minutes, seconds % 60)

def lanczos_weights(window, cutoff):
    k = np.arange(-(window // 2), window // 2 + 1)  # lags [days]
    return 2 * cutoff * np.sinc(2 * cutoff * k) * np.sinc(k / (window // 2 + 1))  # low-pass weights with the Lanczos sigma factor (Duchon 1979)

def load_zonal_mean(lev):
    datau = []
    for start_year in range(year_min, 2030, 10):
        end_year = min(start_year + 9, year_max)
        input_file = os.path.join(data_dir, f'ERA5_NA_{start_year}-{end_year}_U{lev}_Daily.nc')
        if not os.path.exists(input_file):
            print(f'  Missing: {input_file}')
            continue
        with xr.open_dataset(input_file) as ds:
            datau.append(ds['u'].mean(dim='longitude').sortby('latitude').sortby('time').load())  # zonal mean over 60°W–0°, latitude ascending
        print(f'  Loaded U{lev}: {start_year}–{end_year}')
    return xr.concat(datau, dim='time')

### Start time
start_time = time.time()

### Directories
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
data_dir = os.path.join(base_dir, 'Data')

### Years and output filename
year_min, year_max = 1940, 2025
out_filename = os.path.join(data_dir, f'ERA5_NA_JLI_JSI_{year_min}-{year_max}_Daily.nc')

### Pressure levels and low-pass filter
levels, mean_levels = [700, 750, 800, 850, 900, 925], [925, 850, 775, 700]  # single levels, and the equally spaced levels averaged as in Woollings et al. (2010)
window, cutoff_period = 61, 10  # Lanczos filter weights and cutoff period [days]

print(f'\n---- Jet Latitude Index (JLI) and Jet Speed Index (JSI) ----\n')

### Load zonal mean zonal wind at every level used
zonal_means = {lev: load_zonal_mean(lev) for lev in sorted(set(levels + mean_levels))}
time_coord, lats = zonal_means[levels[0]]['time'].values, zonal_means[levels[0]]['latitude'].values
if not all(np.array_equal(u['time'].values, time_coord) and np.array_equal(u['latitude'].values, lats) for u in zonal_means.values()):
    raise ValueError('Time or latitude coordinates differ between pressure levels.')

### Single-level JLI and JSI, unfiltered daily 12 UTC values
data_vars = {}
for lev in levels:
    JLI_JSI = np.array([compute_JLI_JSI(u_day, lats) for u_day in zonal_means[lev].values])
    n_edge = int(np.isin(np.argmax(zonal_means[lev].values, axis=1), [0, lats.size - 1]).sum())  # days whose maximum lies on the domain edge
    data_vars[f'JLI_U{lev}'] = (('time',), JLI_JSI[:, 0], {'long_name': f'Jet Latitude Index at {lev} hPa', 'units': 'degrees_north', 'edge_maxima_days': n_edge})
    data_vars[f'JSI_U{lev}'] = (('time',), JLI_JSI[:, 1], {'long_name': f'Jet Speed Index at {lev} hPa', 'units': 'm s-1', 'edge_maxima_days': n_edge})
    print(f'{lev} hPa: {n_edge} of {time_coord.size} days have their maximum at {lats[0]:g}°N or {lats[-1]:g}°N')

### Woollings et al. (2010) index: 700–925 hPa mean wind, 10-day low-pass filtered, with the half-window at each end of the record left as NaN
u_mean = sum(zonal_means[lev].values for lev in mean_levels) / len(mean_levels)
u_lowpass = np.full(u_mean.shape, np.nan, dtype=np.float32)
u_lowpass[window // 2:-(window // 2)] = np.apply_along_axis(np.convolve, 0, u_mean, lanczos_weights(window, 1 / cutoff_period), mode='valid')
JLI_JSI = np.array([compute_JLI_JSI(u_day, lats) if np.all(np.isfinite(u_day)) else (np.nan, np.nan) for u_day in u_lowpass])
on_edge = np.isin(np.argmax(np.nan_to_num(u_lowpass, nan=-np.inf), axis=1), [0, lats.size - 1])  # a maximum on the domain edge is not a jet maximum
JLI_JSI[on_edge] = np.nan
attrs = {'levels': '925, 850, 775, 700 hPa', 'filter': f'Lanczos low-pass, {window} weights, {cutoff_period}-day cutoff', 'edge_maxima': 'set to NaN'}
data_vars['JLI_LP10'] = (('time',), JLI_JSI[:, 0], {'long_name': 'Jet Latitude Index, low-pass filtered 700–925 hPa mean', 'units': 'degrees_north', **attrs})
data_vars['JSI_LP10'] = (('time',), JLI_JSI[:, 1], {'long_name': 'Jet Speed Index, low-pass filtered 700–925 hPa mean', 'units': 'm s-1', **attrs})
print(f'Low-pass 700–925 hPa mean: {int(on_edge.sum())} edge maxima set to NaN, {window // 2} days left as NaN at each end')

### Save dataset
xr.Dataset(data_vars=data_vars, coords={'time': time_coord}).to_netcdf(out_filename)
print(f'Saved {out_filename}\n')

### End time
print(f'---- Script Duration [HH:MM:SS]: {format_time(time.time() - start_time)} ----\n')