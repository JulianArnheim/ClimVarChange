"""
Preprocess the European Centre for Medium-Range Weather Forecasts (ECMWF) Reanalysis version 5 (ERA5)
monthly surface pressure (SP) dataset and its time mean, which masks pressure levels below ground

Notes
-----
    Data : https://cds.climate.copernicus.eu/cdsapp#!/search?type=dataset
    Author : Julian B Arnheim
"""

### Import modules
import os
import time
import xarray as xr

def format_time(seconds):
    hours, minutes = int(seconds // 3600), int((seconds % 3600) // 60)
    return '{:02d}:{:02d}:{:.2f}'.format(hours, minutes, seconds % 60)

### Start time
start_time = time.time()

### Directory
data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Data'))

print(f'\n---- Preprocess ERA5 SP ----\n')

### Preprocess a single file
input_file = os.path.join(data_dir, 'raw', f'ERA5_Global_1940-2025_SP_Monthly_raw.nc')
output_file, climatology_file = os.path.join(data_dir, f'ERA5_Global_1940-2025_SP_Monthly.nc'), os.path.join(data_dir, f'ERA5_Global_1940-2025_SP_Climatology.nc')
if os.path.exists(input_file):
    ds = xr.open_dataset(input_file, chunks={})  # dask chunks match the chunks stored on disk, so each is decompressed once
    print(f'Loaded: {input_file}')

    ### Rename coordinates and data variables, drop unwanted variables, convert data variable units
    ds = ds.rename({'sp': 'SP'} if 'sp' in ds.data_vars else {})
    ds = (ds.rename({'valid_time': 'time'}) if 'valid_time' in ds.coords else ds).drop_vars([c for c in ['number', 'expver'] if c in ds.coords])
    ds = ds.assign_coords({c: ds[c].astype('float32') for c in ds.coords if ds[c].dtype == 'float64'})
    ds['SP'] = (ds['SP'] / 100).assign_attrs(units='hPa', long_name='Surface pressure')

    ### Save the monthly file and the time mean, which the profile scripts use to mask levels below ground
    ds.to_netcdf(output_file)
    print(f'Saved {output_file}\n{ds}\n')
    xr.open_dataset(output_file, chunks={})[['SP']].mean(dim='time', keep_attrs=True).assign_attrs(description=f'Mean surface pressure over 1940–2025').to_netcdf(climatology_file)
    print(f'Saved {climatology_file}, the 1940–2025 mean surface pressure\n')
else:
    print(f'Input file not found: {input_file}\n')

### End time
print(f'---- Script Duration [HH:MM:SS]: {format_time(time.time() - start_time)} ----\n')