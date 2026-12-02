"""
Plot 250 hPa wind vectors (U250, V250) from ERA5 reanalysis

Notes
-----
    Data : https://cds.climate.copernicus.eu/cdsapp#!/search?type=dataset
    Author : Julian B Arnheim
"""

### Import modules
import cartopy.crs as ccrs, cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import os
import time
import xarray as xr

def cosine_weighted_spatial_mean(data, coord=None):
    coord = coord or ('lat' if 'lat' in data.coords else 'latitude' if 'latitude' in data.coords else None)
    if not coord:
        raise ValueError("No 'lat' or 'latitude' coordinate found in the data array.")
    if 'lat' in data.coords and 'latitude' in data.coords:
        raise ValueError("Both 'lat' and 'latitude' coordinates exist.")
    weights = np.cos(np.deg2rad(data[coord]))
    return (data * weights).sum(dim=coord) / (data.notnull() * weights).sum(dim=coord)

def format_time(seconds):
    hours, minutes = int(seconds // 3600), int((seconds % 3600) // 60)
    return '{:02d}:{:02d}:{:.2f}'.format(hours, minutes, seconds % 60)

### Start time
start_time = time.time()

### Directories
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', '..'))
data_dir = os.path.join(base_dir, 'Data/')
fig_dir = os.path.join(base_dir, 'Figures/Spatial/Global/UV250/Historical/')

### Years
year_min, year_max = 1940, 2025

### Epoch
epoch = (1981, 2010)

print(f'\n---- 250 hPa Wind (U250, V250) ----\n')

### Load data
surface_pressure = xr.open_dataset(os.path.join(data_dir, f'ERA5_Global_{year_min}-{year_max}_SP_Climatology.nc'))['SP']  # 1940–2025 mean surface pressure [hPa], masks levels below ground
components = ['U', 'V']
data = {comp.lower(): [] for comp in components}
for start_year in range(year_min, 2030, 10):
    end_year = min(start_year + 9, year_max)
    loaded = []
    for comp in components:
        filename = os.path.join(data_dir, f'ERA5_Global_{start_year}-{end_year}_{comp}Profile_Monthly.nc')
        if os.path.exists(filename):
            ds = xr.open_dataset(filename, chunks={'time': 120}).where(lambda x: x['level'] <= surface_pressure)
            da = ds[comp.lower()].sel(level=250).astype(np.float32)
            data[comp.lower()].append(da)
            loaded.append(comp)
    if loaded:
        print(f"Loaded {', '.join(loaded)}: {start_year}–{end_year}")
for comp in components:
    if not data[comp.lower()]:
        raise FileNotFoundError(f'No ERA5_Global_*_{comp}Profile_Monthly.nc files found.')
datau = xr.concat(data['u'], dim='time').sortby('time')
datav = xr.concat(data['v'], dim='time').sortby('time')
print()

### Month settings
months_options = {'1. ANNUAL': list(range(1, 13)), '2. DJF': [12, 1, 2], '3. JJA': [6, 7, 8]}

### Loop through each set of months
for sel_month, mons in months_options.items():

    ### String corrections
    text_months = sel_month.split()[1]

    ### Figure
    print(f'{text_months}')

    ### Process data
    U250, V250 = datau.sel(time=datau.time.dt.month.isin(mons)), datav.sel(time=datav.time.dt.month.isin(mons))
    if text_months == 'DJF':
        winter_year = xr.where(U250.time.dt.month == 12, U250.time.dt.year + 1, U250.time.dt.year)
        U250 = U250.assign_coords(winter_year=('time', winter_year.data)).groupby('winter_year').mean(dim='time').rename({'winter_year': 'year'})
        winter_year = xr.where(V250.time.dt.month == 12, V250.time.dt.year + 1, V250.time.dt.year)
        V250 = V250.assign_coords(winter_year=('time', winter_year.data)).groupby('winter_year').mean(dim='time').rename({'winter_year': 'year'})
    else:
        U250, V250 = U250.groupby('time.year').mean(dim='time'), V250.groupby('time.year').mean(dim='time')
    U250, V250 = U250.sel(year=slice(*epoch)).mean(dim='year'), V250.sel(year=slice(*epoch)).mean(dim='year')
    wind_mag = np.hypot(U250, V250)

    ### Spatial mean magnitude of the mean wind vector
    mean_val = cosine_weighted_spatial_mean(wind_mag.mean(dim='longitude')).compute().item()
    min_wind_speed, max_wind_speed = wind_mag.min().compute().item(), wind_mag.max().compute().item()
    print(f'Global [Min/Mean/Max]: {min_wind_speed:.4f} / {mean_val:.4f} / {max_wind_speed:.4f} m s⁻¹')

    ### Figure design
    plt.rc('text', usetex=True)
    plt.rc('font', **{'family': 'sans-serif', 'sans-serif': ['Avant Garde']})
    plt.rc('savefig', facecolor='w')
    plt.rc('axes', edgecolor='dimgray')
    plt.rc('xtick', color='dimgray')
    plt.rc('ytick', color='dimgray')
    plt.rc('axes', labelcolor='dimgray')
    plt.rc('axes', facecolor='w')

    ### Create figure
    fig = plt.figure(figsize=(6, 4.5))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson(), facecolor='gray')  # gray where there is no data, such as levels below ground
    ax.set_xticks([])
    ax.xaxis.set_ticklabels(ax.xaxis.get_ticklabels(), fontsize=5)
    ax.coastlines()
    ax.add_feature(cfeature.LAND, facecolor='none', linewidth=.5, zorder=2)
    ax.add_feature(cfeature.LAKES, edgecolor='k', facecolor='none', linewidth=.5, zorder=2)
    gridlines = ax.gridlines(draw_labels=True, linewidth=.5, zorder=4)
    gridlines.xlabel_style = gridlines.ylabel_style = {'size': 7}

    ### Plot
    cmap, levels = plt.get_cmap('YlOrRd', lut=192), np.arange(0, 50.1, 5)
    x, y = np.meshgrid(wind_mag.longitude, wind_mag.latitude)
    cf = ax.contourf(U250.longitude, U250.latitude, wind_mag, levels=levels, cmap=cmap, transform=ccrs.PlateCarree(), extend='max')
    ax.quiver(U250.longitude.values[::50], U250.latitude.values[::50], U250.values[::50, ::50], V250.values[::50, ::50], transform=ccrs.PlateCarree(), scale=300, width=.002, zorder=5)

    ### Colorbar
    cbar = plt.colorbar(cf, orientation='horizontal', aspect=40, pad=.1, shrink=.8, extend='both')
    cbar.ax.tick_params(labelsize=10, color='dimgray', labelcolor='k', labelright=True, labelleft=False, right=True, left=False)
    cbar.ax.set_xticks(np.linspace(0, 50, 6))
    cbar.ax.set_xticklabels(['0', '10', '20', '30', '40', '50'])
    cbar.ax.xaxis.set_ticks_position('bottom')
    cbar.ax.xaxis.set_label_position('bottom')
    cbar.ax.set_xlabel(r'\textbf{Magnitude of Mean Wind [m s\textsuperscript{-1}]}', fontsize=13, color='k', labelpad=8)

    ### Title
    plt.title(r'\textbf{250 hPa WIND}', color='k', fontsize=20, y=1.12)

    ### Annotation
    plt.text(.88, 1.05, rf'\textbf{{{"" if text_months == "ANNUAL" else f"{text_months} "}{epoch[0]}–{epoch[1]}}}', fontsize=9, rotation='horizontal', ha='left', va='top', transform=ax.transAxes)

    ### Save figure
    plt.subplots_adjust(top=.98, bottom=.03, left=.08, right=.92)
    plt.savefig(os.path.join(fig_dir, f'Reanalysis_Global_UV250_{text_months}_{epoch[0]}–{epoch[1]}.png'), dpi=1000)
    plt.close()

    ### Progress
    print(f'Check Mark [HH:MM:SS.SS]: {format_time(time.time() - start_time)}\n')

### End time
print(f'---- Script Duration [HH:MM:SS]: {format_time(time.time() - start_time)} ----\n')