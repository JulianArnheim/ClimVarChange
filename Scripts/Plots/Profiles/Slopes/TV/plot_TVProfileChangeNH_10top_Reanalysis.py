"""
Plot change in Temperature (T) and Meridional Wind (V) profile from ERA5 reanalysis

Notes
-----
    Data : https://cds.climate.copernicus.eu/cdsapp#!/search?type=dataset
    Author : Julian B Arnheim
"""

### Import modules
from scipy.stats import linregress, t as student_t
import dask.config as dask_config
import matplotlib.colors as mcolors, matplotlib.pyplot as plt
import numpy as np
import os
import time
import xarray as xr

def annual_zonal_means(var, data, first_year, text_months, text_longitudes, mons, lon_func):
    filename = os.path.join(data_dir, f'ERA5_Global_{first_year}-{year_max}_{var}Profile_{text_months}_{text_longitudes}_AnnualZonalMeans.nc')
    if os.path.exists(filename):
        print(f'Using Previously Computed ERA5 {var} Annual Zonal Means')
        ds = xr.open_dataset(filename)
        return ds.rename({'winter_year': 'year'}) if 'winter_year' in ds else ds
    print(f'File being made: {filename}')
    ds, full_year = None, year_min + 1 if text_months == 'DJF' else year_min  # DJF starts in 1941 because December 1939 is unavailable
    decade_files = [os.path.join(data_dir, f'ERA5_Global_{max(y, full_year)}-{min(y + 9, year_max)}_TProfile_{text_months}_{text_longitudes}_AnnualZonalMeans.nc') for y in range(year_min, 2030, 10)]
    if first_year > full_year:  # later start years are sliced from the full-record zonal means instead of re-reading the monthly data
        ds = annual_zonal_means(var, data, full_year, text_months, text_longitudes, mons, lon_func).sel(year=slice(first_year, year_max))
    elif var == 'T' and all(os.path.exists(file) for file in decade_files):  # decade caches from calc_CCIs hold the same masked zonal means
        decades = xr.concat([xr.open_dataset(file) for file in decade_files], dim='year').sortby('year').drop_duplicates('year')
        ds = decades if decades['year'].size == year_max - full_year + 1 and decades['t'].notnull().any() and decades['t'].sel(level=1000, latitude=-90).isnull().all() else None  # complete and masked
    if ds is None:
        data_sel = data.sel(time=data['time'].dt.month.isin(mons)).where(lon_func(data['longitude']), drop=True)
        season_year = data_sel['time'].dt.year + (data_sel['time'].dt.month == 12) * (text_months == 'DJF')  # December counts toward the following DJF
        ds = data_sel.mean(dim='longitude').assign_coords(year=('time', season_year.data)).groupby('year').mean(dim='time').sel(year=slice(full_year, year_max))
    ds.to_netcdf(filename)
    print(f'Saved {filename}, the ERA5 {var} Annual Zonal Means')
    return xr.open_dataset(filename)

def format_time(seconds):
    hours, minutes = int(seconds // 3600), int((seconds % 3600) // 60)
    return '{:02d}:{:02d}:{:.2f}'.format(hours, minutes, seconds % 60)

def slope_pvalue(x, y):
    fit = linregress(x, y)
    resid = y - fit.intercept - fit.slope * x
    r1 = max(np.nan_to_num(np.corrcoef(resid[:-1], resid[1:])[0, 1]), 0) if np.std(resid) > 0 else 0  # lag-1 autocorrelation of residuals
    n_eff = max(len(y) * (1 - r1) / (1 + r1), 3)  # effective sample size (Santer et al. 2000)
    return fit.slope * 10, (2 * student_t.sf(abs(fit.slope) / fit.stderr * np.sqrt((n_eff - 2) / (len(y) - 2)), n_eff - 2) if fit.stderr > 0 else fit.pvalue)

### Start time
start_time = time.time()

### Directories
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', '..'))
data_dir = os.path.join(base_dir, 'Data/')
fig_dir = os.path.join(base_dir, 'Figures/Profile/Slopes/NH/10 top/TV/')

### Years
year_min, year_max = 1940, 2025

print(f'\n---- Global Warming & Meridional Wind Response ----\n')

### Load surface pressure and T data
surface_pressure = xr.open_dataset(os.path.join(data_dir, f'ERA5_Global_{year_min}-{year_max}_SP_Climatology.nc'))['SP']  # 1940–2025 mean surface pressure [hPa], masks levels below ground
datat = []
for start_year in range(year_min, 2030, 10):
    end_year = min(start_year + 9, year_max)
    filename = os.path.join(data_dir, f'ERA5_Global_{start_year}-{end_year}_TProfile_Monthly.nc')
    if os.path.exists(filename):
        ds = xr.open_dataset(filename, chunks='auto').astype(np.float32).where(lambda x: x['level'] <= surface_pressure)
        datat.append(ds)
        print(f'Loaded T: {start_year}–{end_year}')
if datat:
    datat = xr.concat(datat, dim='time').sortby('time')
else:
    raise FileNotFoundError('No ERA5_Global_*_TProfile_Monthly.nc files found.')
print()

### Load V data
datav = []
for start_year in range(year_min, 2030, 10):
    end_year = min(start_year + 9, year_max)
    filename = os.path.join(data_dir, f'ERA5_Global_{start_year}-{end_year}_VProfile_Monthly.nc')
    if os.path.exists(filename):
        ds = xr.open_dataset(filename, chunks='auto').astype(np.float32).where(lambda x: x['level'] <= surface_pressure)
        datav.append(ds)
        print(f'Loaded V: {start_year}–{end_year}')
if datav:
    datav = xr.concat(datav, dim='time').sortby('time')
else:
    raise FileNotFoundError('No ERA5_Global_*_VProfile_Monthly.nc files found.')
print()

### Month settings
months_options = {'1. ANNUAL': list(range(1, 13)), '2. DJF': [12, 1, 2], '3. JJA': [6, 7, 8]}

### Sector settings
longitudes_options = {'1. NH (180°W–180°E)': lambda lon: (lon >= 0) & (lon < 360),
                      '2. AM (140°W–50°W)': lambda lon: (lon >= 360 - 140) & (lon < 360 - 50),  # -140 to -50
                      '3. AT (50°W–40°E)': lambda lon: ((lon >= 360 - 50) & (lon < 360)) | ((lon >= 0) & (lon <= 40)),  # -50 to 40
                      '4. AS (40°E–130°E)': lambda lon: (lon >= 40) & (lon <= 130),  # 40 to 130
                      '5. PA (130°E–140°W)': lambda lon: (lon >= 130) & (lon < 360 - 140)}  # 130 to -140

### Loop through each initial year option
for start_year in range(year_min, 1990, 10):

    ### Loop through each set of months
    for sel_month, mons in months_options.items():

        ### Loop through each sector
        for sel_longitude, lon_func in longitudes_options.items():

            ### String corrections
            text_months, text_longitudes = sel_month.split()[1], sel_longitude.split()[1]

            ### First valid year
            first_year = start_year + 1 if text_months == 'DJF' else start_year

            ### Figure
            print(f'{first_year} | {text_months} | {text_longitudes}')

            ### ----- TEMPERATURE (T) -----
            annual_zonal_mean_datat = annual_zonal_means('T', datat, first_year, text_months, text_longitudes, mons, lon_func)

            ### Calculate and save annual zonal mean slopes
            T_slopes_filename = os.path.join(data_dir, f'ERA5_Global_{first_year}-{year_max}_TProfile_Slopes_{text_months}_{text_longitudes}.nc')
            T_pvalues_filename = os.path.join(data_dir, f'ERA5_Global_{first_year}-{year_max}_TProfile_PValues_{text_months}_{text_longitudes}.nc')
            if os.path.exists(T_slopes_filename) and os.path.exists(T_pvalues_filename):
                T_slopes, T_pvalues = xr.open_dataset(T_slopes_filename), xr.open_dataset(T_pvalues_filename)
                print(f'Using Previously Computed ERA5 T Annual Zonal Mean Slopes and P-Values')
            else:
                print(f'Files being made: {T_slopes_filename} & {T_pvalues_filename}')
                years = annual_zonal_mean_datat['year'].values
                with dask_config.set(**{'array.slicing.split_large_chunks': True}):
                    T_slopes, T_pvalues = xr.apply_ufunc(slope_pvalue, years, annual_zonal_mean_datat, input_core_dims=[['year'], ['year']], output_core_dims=[[], []],
                                                         output_dtypes=[np.float32, np.float32], vectorize=True, dask='parallelized', dask_gufunc_kwargs={'allow_rechunk': True})
                T_slopes.to_netcdf(T_slopes_filename)
                T_pvalues.to_netcdf(T_pvalues_filename)
                print(f'Saved {T_slopes_filename} and {T_pvalues_filename}, the ERA5 T Annual Zonal Mean Slopes and P-Values')

            ### Area- and pressure-weighted FDR correction over the plotted domain
            sig_threshold = 2 * .05  # alpha_FDR = 0.10 controls field significance at the 95% confidence level (Wilks 2016)
            weights = np.cos(np.deg2rad(T_pvalues['latitude'].values))[None, :] * np.abs(np.gradient(T_pvalues['level'].values))[:, None]  # area and pressure-thickness weights
            weights /= np.nanmean(weights)
            p, w = T_pvalues['t'].where((T_pvalues['level'] >= 10) & (T_pvalues['latitude'] >= 0)).values.flatten(), np.broadcast_to(weights, T_pvalues['t'].shape).flatten()  # plotted domain only
            p, w = p[np.isfinite(p)], w[np.isfinite(p)]
            p_sorted, w_sorted = p[np.argsort(p)], w[np.argsort(p)]
            passed = p_sorted <= (np.cumsum(w_sorted) / np.sum(w_sorted) * sig_threshold)
            valid_pvalues = np.where(np.isfinite(T_pvalues['t']), T_pvalues['t'], np.nan)
            pvalues_fdr = xr.DataArray(valid_pvalues, dims=['level', 'latitude'], coords={'level': T_pvalues['level'], 'latitude': T_pvalues['latitude']}, name='t')
            insig_mask = pvalues_fdr > (p_sorted[np.max(np.where(passed))] if np.any(passed) else .0)

            ### ----- MERIDIONAL WIND (V) -----
            annual_zonal_mean_datav = annual_zonal_means('V', datav, first_year, text_months, text_longitudes, mons, lon_func)

            ### Calculate and save annual zonal mean slopes
            V_slopes_filename = os.path.join(data_dir, f'ERA5_Global_{first_year}-{year_max}_VProfile_Slopes_{text_months}_{text_longitudes}.nc')
            if os.path.exists(V_slopes_filename):
                V_slopes = xr.open_dataset(V_slopes_filename)
                print(f'Using Previously Computed ERA5 V Annual Zonal Mean Slopes')
            else:
                print(f'File being made: {V_slopes_filename}')
                years = annual_zonal_mean_datav['year'].values
                with dask_config.set(**{'array.slicing.split_large_chunks': True}):
                    V_slopes, _ = xr.apply_ufunc(slope_pvalue, years, annual_zonal_mean_datav, input_core_dims=[['year'], ['year']], output_core_dims=[[], []],
                                                 output_dtypes=[np.float32, np.float32], vectorize=True, dask='parallelized', dask_gufunc_kwargs={'allow_rechunk': True})
                V_slopes.to_netcdf(V_slopes_filename)
                print(f'Saved {V_slopes_filename}, the ERA5 V Annual Zonal Mean Slopes')

            ### Figure design
            plt.rc('text', usetex=True)
            plt.rc('font', **{'family': 'sans-serif', 'sans-serif': ['Avant Garde']})
            plt.rc('savefig', facecolor='w')
            plt.rc('axes', edgecolor='dimgray', facecolor='w', labelcolor='k')
            plt.rc('xtick', color='dimgray', labelcolor='k')
            plt.rc('ytick', color='dimgray', labelcolor='k')

            ### Create figure
            fig, ax = plt.subplots(figsize=(9, 5), subplot_kw={'facecolor': 'gray'})  # gray where there is no data, such as levels below ground

            ### Spines
            for side in ['top', 'right', 'bottom', 'left']:
                ax.spines[side].set_color('dimgray')
                ax.spines[side].set_linewidth(2)
                ax.spines[side].set_zorder(10)

            ### Ticks and domain
            xtick, zscale = np.arange(0, 91, 5), np.array([1000, 700, 500, 300, 200, 100, 50, 30, 10])
            ax.tick_params(axis='both', direction='out', which='major', pad=3, width=2, color='dimgray')
            ax.xaxis.set_ticks_position('bottom')
            ax.yaxis.set_ticks_position('left')
            plt.yscale('log')
            plt.minorticks_off()
            plt.gca().invert_yaxis()
            ax.invert_yaxis()
            ax.set_xticks(xtick)
            ax.set_yticks(zscale)
            ax.set_xticklabels([f'{tick}°' for tick in xtick], fontname='Avant Garde', fontsize=11)
            ax.set_yticklabels([str(p) for p in zscale], fontname='Avant Garde', fontsize=11)
            ax.set(xlim=[0, 90], ylim=[1000, 10])

            ### Uncertainty mask
            X, Y = np.meshgrid(pvalues_fdr['latitude'], pvalues_fdr['level'])
            ax.contourf(X, Y, np.where(insig_mask.values, 1, np.nan), levels=[.5, 1], colors='w', zorder=3)

            ### Custom color (T)
            cmap, levels = plt.get_cmap('RdBu_r'), np.arange(-.5, .55, .05)
            norm = mcolors.BoundaryNorm(np.concatenate([[-1], levels, [1]]), cmap.N)

            ### Plot
            im = ax.contourf(T_slopes['latitude'], T_slopes['level'], T_slopes.t, norm=norm, cmap=cmap, levels=levels, extend='both')

            ### Colorbar (T)
            cbar = plt.colorbar(im, ax=ax, orientation='horizontal', aspect=40, pad=.16, shrink=.8)
            cbar.ax.tick_params(labelsize=12, labelright=True, labelleft=False, right=True, left=False, color='dimgray')
            cbar.ax.set_xticks(np.linspace(-.5, .5, 11))
            cbar.ax.set_xticklabels(['-.5', '-.4', '-.3', '-.2', '-.1', '0', '+.1', '+.2', '+.3', '+.4', '+.5'], color='k')
            cbar.ax.minorticks_off()

            ### Contours (V)
            contour_levels = np.concatenate([np.arange(-10, 0, .1), np.arange(.1, 10, .1)])
            fmt = lambda x: f'{x:+.1f}'.replace('+0.', '+.').replace('-0.', '-.').rstrip('0').rstrip('.')
            CS = ax.contour(V_slopes['latitude'], V_slopes['level'], V_slopes['v'], levels=[l for l in contour_levels if l != 0], colors='k', linewidths=1.25, zorder=5)
            clabels = ax.clabel(CS, CS.levels, inline=True, fontsize=8, fmt=fmt, colors='k', manual=False, rightside_up=True, use_clabeltext=True)

            ### Both parameters mentioned in colorbar label
            xlabel = r'\textbf{Change in Temperature [°C decade\textsuperscript{-1}] and Meridional Wind [m s\textsuperscript{-1} decade\textsuperscript{-1}]}'
            cbar.ax.set_xlabel(xlabel, fontsize=14, color='k', labelpad=4)

            ### Title, labels, and annotations
            plt.title(rf'\textbf{{{sel_longitude[2:]} TEMPERATURE AND MERIDIONAL WIND TREND $(dT/dt, dV/dt)$}}', color='k', fontsize=16, y=1.06)
            plt.xlabel(r'\textbf{Latitude [°N]}', color='k', fontsize=15)
            plt.ylabel(r'\textbf{Pressure [hPa]}', color='k', fontsize=15)
            season_prefix = '' if text_months == 'ANNUAL' else f'{text_months} '
            plt.text(1, 1.05, rf'\textbf{{{season_prefix}{first_year}–{year_max}}}', fontsize=10, rotation='horizontal', ha='right', va='top', color='k', transform=ax.transAxes)
            plt.text(1, -.12, r'\textbf{\textit{Shading indicates trends are significant at the 95\% confidence level following area- and pressure-weighted FDR correction}}',
                     fontsize=3, rotation='horizontal', ha='right', color='dimgray', alpha=1, transform=ax.transAxes, va='bottom')

            ### Save figure
            plt.subplots_adjust(bottom=.05)
            plt.savefig(os.path.join(fig_dir, text_months, f'Reanalysis_{first_year}–{year_max}_TVProfileSlope_10top_{text_months}_{text_longitudes}.png'), dpi=1000)
            plt.close()

            ### Progress
            print(f'Check Mark [HH:MM:SS.SS]: {format_time(time.time() - start_time)}\n')

### End time
print(f'---- Script Duration [HH:MM:SS]: {format_time(time.time() - start_time)} ----\n')