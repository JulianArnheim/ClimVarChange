"""
Preprocess the Pan-Arctic Ice Modeling and Assimilation System (PIOMAS) assimilative ice-ocean model
monthly Sea Ice Concentration (SIC) from the University of Washington Polar Science Center, regridded for maps,
with Sea Ice Area (SIA) and Extent (SIE) computed on the native model grid

Notes
-----
    Data : https://psc.apl.uw.edu/research/projects/arctic-sea-ice-volume-anomaly/data/model_grid
    Author : Julian B Arnheim
"""

### Import modules
from scipy.interpolate import griddata
import numpy as np
import os
import time
import xarray as xr

def format_time(seconds):
    hours, minutes = int(seconds // 3600), int((seconds % 3600) // 60)
    return '{:02d}:{:02d}:{:.2f}'.format(hours, minutes, seconds % 60)

### Start time
start_time = time.time()

### Directories
data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Data'))
grid_file = os.path.join(data_dir, 'raw', 'grid.dat.txt')

### Variable
var = 'SIC'

### Years
year_min, year_max = 1979, 2025

### File
output_file = os.path.join(data_dir, f'PIOMAS_Arctic_{year_min}-{year_max}_{var}_Monthly.nc')

print(f'\n---- Preprocess PIOMAS SIC ----\n')

### Load PIOMAS curvilinear grid
nlat, nlon = 120, 360  # PIOMAS grid size
if os.path.exists(grid_file):
    with open(grid_file, 'r') as f:
        grid_numbers = np.fromiter((float(x) for line in f for x in line.split()), dtype=np.float32)
    expected_points = nlat * nlon
    if grid_numbers.size != 2 * expected_points:
        raise ValueError(f'Unexpected number of values in grid file: {grid_numbers.size}, expected {2*expected_points}')
    lons, lats = grid_numbers[:expected_points].reshape(nlat, nlon), grid_numbers[expected_points:].reshape(nlat, nlon)
    print(f'Loaded grid: lats {lats.shape}, lons {lons.shape}\n')
else:
    raise FileNotFoundError(f'Grid file not found: {grid_file}')

### Target .25° x .25° grid north of 30°N, matching the ERA5 grid used for sea ice area
target_lats, target_lons = np.arange(90, 29.75, -.25).astype(np.float32), np.arange(0, 360, .25).astype(np.float32)
target_xy = (90 - target_lats)[:, None] * np.exp(1j * np.deg2rad(target_lons))[None, :]  # azimuthal equidistant x/y about the pole avoids seam and pole artefacts

### Loop through each year
all_data = []
for year in range(year_min, year_max + 1):
    filename = os.path.join(data_dir, 'raw', f'area.H{year}')
    if os.path.exists(filename):
        data = np.clip(np.fromfile(filename, dtype=np.float32).reshape((12, nlat, nlon)), 0, 1)  # keep open water as 0, not NaN
        all_data.append(data)
        print(f'Loaded: {filename} -> shape {data.shape}')
    else:
        print(f'File not found: {filename}')
if not all_data:
    raise ValueError('No PIOMAS data loaded.')

### Concatenate all years along time axis and set land cells to 0, since PIOMAS fills land with a concentration of 1 in every month
all_data = np.concatenate(all_data, axis=0)
ntime = all_data.shape[0]
land = (all_data >= .999).all(axis=0)
all_data[:, land] = 0
print(f'\nConcatenated all years -> shape: {all_data.shape}, land cells set to 0: {int(land.sum())} of {land.size}\n')

### Native-grid cell areas on the WGS84 ellipsoid, the cross product of the grid-index derivatives of the Earth-centered cell positions
R_eq, R_polar = 6378137.0, 6356752.3  # equatorial and polar radii [m]
e2 = 1 - (R_polar**2 / R_eq**2)  # first eccentricity squared
phi, lam = np.deg2rad(lats.astype(np.float64)), np.deg2rad(lons.astype(np.float64))
N = R_eq / np.sqrt(1 - e2 * np.sin(phi) ** 2)  # prime vertical radius of curvature [m]
xyz = np.stack([N * np.cos(phi) * np.cos(lam),
                N * np.cos(phi) * np.sin(lam),
                N * (1 - e2) * np.sin(phi)], axis=-1)  # Earth-centered cell positions [m]
dxyz_i, dxyz_j = np.gradient(xyz, axis=0), np.gradient(xyz, axis=1)  # cell edge vectors along the two grid axes [m]
cell_area = np.linalg.norm(np.cross(dxyz_i, dxyz_j), axis=-1)  # [m²]
print(f'Native grid ocean area: {cell_area[~land].sum() / 1e12:.2f} million km²')

### Sea ice area on the native grid, where land is 0 [million km²]
SIA = (all_data * cell_area).sum(axis=(1, 2)) / 1e12

### Sea ice extent on the native grid, the area of cells with at least 15% concentration [million km²]
SIE = ((all_data >= .15) * cell_area).sum(axis=(1, 2)) / 1e12
print(f'Native grid mean SIA {SIA.mean():.2f} and SIE {SIE.mean():.2f} million km²\n')

### Regrid the valid PIOMAS domain to .25° grid
valid_idx = np.where(lats >= 45.0)  # only consider PIOMAS domain ~45–90°N for interpolation
regridded_data = np.full((ntime, len(target_lats), len(target_lons)), np.nan, dtype=np.float32)
flat_points = np.column_stack(((90 - lats[valid_idx]) * np.cos(np.deg2rad(lons[valid_idx])), (90 - lats[valid_idx]) * np.sin(np.deg2rad(lons[valid_idx]))))
for t in range(ntime):
    regridded_data[t] = griddata(flat_points, all_data[t][valid_idx], (target_xy.real, target_xy.imag), method='linear')
    if t % 50 == 0:
        print(f'Regridded month {t+1}/{ntime}')

### Generate monthly datetime64 coordinates
months = np.arange(np.datetime64(f'{year_min}-01'), np.datetime64(f'{year_max + 1}-01'), np.timedelta64(1, 'M'))
if months.size != ntime:
    raise ValueError(f'Mismatch between time steps ({ntime}) and generated months ({months.size})')

### Create xarray Dataset
ds = xr.Dataset({var: (('time', 'latitude', 'longitude'), regridded_data),
                 'SIA': ('time', SIA.astype(np.float32)),
                 'SIE': ('time', SIE.astype(np.float32))},
                coords={'time': months, 'latitude': target_lats, 'longitude': target_lons})
ds[var].attrs = {'long_name': 'Sea ice concentration, linearly regridded for maps', 'units': 'fraction'}
ds['SIA'].attrs = {'long_name': 'Sea ice area on the native PIOMAS grid', 'units': 'million km2'}
ds['SIE'].attrs = {'long_name': 'Sea ice extent (concentration of at least 15%) on the native PIOMAS grid', 'units': 'million km2'}

### Save to NetCDF
ds.to_netcdf(output_file)
print(f'Saved {output_file}\n{ds}\n')

### End time
print(f'---- Script Duration [HH:MM:SS]: {format_time(time.time() - start_time)} ----\n')