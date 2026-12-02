# ClimVarChange

Scripts for computing and visualizing diagnostics of climate variability and change, with a focus on
Arctic amplification, midlatitude jet stream and blocking behavior, and their linkages, built on reanalysis data.

## Overview

The codebase follows a four-stage pipeline, reflected directly in the `Scripts/` subfolders:

1. **Download** (`Scripts/Utilities/download/`) pulls raw data from its original source (CDS API,
   NOAA PSL and CPC, PIOMAS, etc.) into `Data/raw/`. The ERSSTv6, HadISST and NOAA NAO scripts produce
   analysis-ready files and write them straight to `Data/`, so they have no preprocess step.
2. **Preprocess** (`Scripts/Utilities/preprocess/`) regrids, subsets, and cleans the raw data into
   analysis-ready NetCDF files in `Data/`.
3. **Analysis** (`Scripts/Analysis/`) computes derived diagnostics from the preprocessed data, such
   as Arctic amplification indices, blocking frequency, jet latitude/speed indices, and North
   Atlantic circulation regimes, saving the results back to `Data/` as NetCDF.
4. **Plots** (`Scripts/Plots/`) reads from `Data/` and produces the figures in `Figures/`. The complete figure set is
   available as archives on the [latest release](https://github.com/JulianArnheim/ClimVarChange/releases/latest).

Each script is self-contained and meant to be run directly, top to bottom.

## Quick start

1. Install the Python packages and a TeX distribution (see [Environment](#environment)), or build
   the Docker image with `bin/build_image.sh`.
2. Create the folder layout once, from the project root:
   ```
   python Scripts/Utilities/setup_ClimVarChange_Folders.py
   ```
3. Set up Climate Data Store access for the ERA5 downloads. Register at
   https://cds.climate.copernicus.eu, accept the licence of each ERA5 dataset you request, and save
   your personal access token in `~/.cdsapirc` (`%USERPROFILE%\.cdsapirc` on Windows):
   ```
   url: https://cds.climate.copernicus.eu/api
   key: <your-personal-access-token>
   ```
4. Run a variable's download and preprocess scripts, then any Analysis script its figures need,
   and finally the plot scripts. For example, the 200 hPa vertical pressure velocity maps need:
   ```
   python Scripts/Utilities/download/download_CDS_API_ERA5_Global_OMEGA200_Monthly.py
   python Scripts/Utilities/preprocess/preprocess_ERA5_Global_OMEGA200_Monthly.py
   python Scripts/Plots/Spatial/OMEGA/OMEGA200/Global/plot_OMEGA200_MapHistGlobal_Reanalysis.py
   ```

Every script that reads the monthly T, U or V profiles masks pressure levels below ground with the 1940–2025 mean
surface pressure (see [Below-ground pressure levels](#below-ground-pressure-levels)), so run
`download_CDS_API_ERA5_Global_SP_Monthly.py` and `preprocess_ERA5_Global_SP_Monthly.py` before any of them.

The full ERA5 set is large. Each 10-year monthly temperature-profile file is about 18 GB, each U and
V profile file about 8 GB, and most global monthly fields between 2 and 9 GB, so download only the
variables that the figures you need depend on.

## Directory structure

```
ClimVarChange/
├── Data/                         Raw and processed NetCDF data
│   └── raw/                      Untouched downloads, before preprocessing
├── Figures/                      Output figures
├── Scripts/
│   ├── Analysis/                 Derived climate diagnostics
│   │   calc_AA_T2M, calc_BLO_Sectors_5d, calc_CCIs, calc_JVI_Sectors,
│   │   calc_NA_JLI_JSI, calc_NARegimes, calc_SIN_Sectors, calc_ZON_Sectors
│   ├── Utilities/                setup_ClimVarChange_Folders (creates the Data/ and Figures/ layout)
│   │   ├── download/             Raw data retrieval (CDS API/ERA5, ERSSTv6,
│   │   │                         HadISST, NOAA PSL daily NAO and monthly ONI,
│   │   │                         NOAA CPC monthly NAO/EA and RONI, PIOMAS)
│   │   └── preprocess/           Regridding/cleaning of raw data
│   └── Plots/
│       ├── Bars/                 Change in the meridional temperature difference by level
│       ├── Histograms/
│       │   ├── JLI/              Jet Latitude/Speed Index histograms
│       │   └── SIN/              Sinuosity Index histograms
│       ├── Profiles/             Vertical temperature/wind profile figures
│       │   ├── Amplification/
│       │   ├── Diffs/{T,TU,TV}/
│       │   ├── Hist/{T,TPsi,TU,TV}/
│       │   ├── Hist Std/
│       │   └── Slopes/{T,TU,TV}/ (T/ also has a Series/ subfolder)
│       ├── Scatter/
│       │   ├── AT/
│       │   └── NH/
│       ├── Spatial/              Map figures
│       │   ├── Baroclinicity/, DDs/, ICEFRAC/Arctic/, NARegimes/, OMEGA/{OMEGA200,OMEGA500}/Global/,
│       │   │   PRECT/Global/, SIT/, SLP/, SP/, SST/{Global,NAWH}/, T2M/{Arctic,CONUS,Global,NH}/, UV/Global/
│       │   └── plot_U850_MapHistNA_NAO, plot_Z500_MapStormtrackNA
│       ├── Tables/
│       ├── Timeseries/           plot_CCIs, plot_Z500_NARegimes at the folder root
│       │   ├── DDs/{BLO,JVI,SIN,ZON}/
│       │   ├── ENSO/             ONI and RONI with El Niño/La Niña strength categories, RONI minus ONI,
│       │   │                     and JJA-to-JJA evolution of major El Niño events
│       │   ├── ICEFRAC/{SIA,SIE,SIV}/
│       │   ├── NAO/              Monthly CPC NAO timeseries and animation
│       │   ├── PRECT/{Arctic,Global,NH}/
│       │   ├── SST/{Arctic,Global,NAWH}/
│       │   ├── T2M/{Arctic,Global,NH}/
│       │   └── Z500/
│       └── Zonal Mean/
├── bin/                          build_image.sh and run_container.sh (Docker helpers)
├── Dockerfile                    Container image with the conda environment and TeX
├── .dockerignore
├── .gitattributes                LF line endings for every file
├── requirements.txt
├── LICENSE
├── README.md
├── SCRIPTRULES.txt               Script conventions
└── .gitignore
```

## Data and figure folders

The folder layout below is part of the code base. Run `Scripts/Utilities/setup_ClimVarChange_Folders.py` once before
anything else. It creates every folder listed here and leaves existing folders untouched. No other script creates
folders, so a missing folder makes `xr.Dataset.to_netcdf`, the download calls or `plt.savefig` fail with a
`FileNotFoundError`. Download scripts write to `Data/raw/` (or straight to `Data/` for ERSSTv6, HadISST and the NOAA NAO
index), and every other script reads from and writes to `Data/`. Each plot script sets its output folder in `fig_dir`.

Figure folders do not always mirror the script folders, because `Figures/` is organised by region
first and then by plot type. Timeseries, histogram and zonal-mean figures follow the script layout
(`Scripts/Plots/Timeseries/T2M/Arctic/` writes to `Figures/Timeseries/T2M/Arctic/`). Map figures go
to `Figures/Spatial/<Region>/<Variable>/<Diff|Historical|Historical Std|Slope>/` (for example
`Scripts/Plots/Spatial/T2M/Global/` writes to `Figures/Spatial/Global/T2M/Slope/`). The vertical pressure velocity
maps sit one level deeper, under `Figures/Spatial/Global/OMEGA/<OMEGA200|OMEGA500>/`. Profile figures
go to `Figures/Profile/<Type>/<Global|NH>/<10 top|100 top>/`, and profile slope figures add a season
subfolder. The Series profile slopes and the CONUS trend maps also save a copy without stippling to a
`no_stippling/` subfolder, with `_no_stippling` appended to the file name. Braces list sibling folders.

```
Data/
└── raw/
Figures/
├── Bars/
├── Histograms/{JLI,SIN}/
├── Profile/
│   ├── Amplification/{Global,NH}/{10 top,100 top}/
│   ├── Diffs/{Global,NH}/{10 top,100 top}/{T,TU,TV}/
│   ├── Historical/{Global,NH}/{10 top,100 top}/{T,TPsi,TU,TV}/
│   ├── Historical Std/{Global,NH}/{10 top,100 top}/
│   └── Slopes/
│       ├── {Global,NH}/{10 top,100 top}/{T,TU,TV}/{ANNUAL,DJF,JJA}/
│       └── Series/no_stippling/
├── Scatter/{AT,NH}/
├── Spatial/
│   ├── Arctic/
│   │   ├── {ICEFRAC,SIT}/{Diff,Historical,Historical Std,Slope}/
│   │   └── T2M/Local AA/{Latitudes,Periods,Sweeney2023}/
│   ├── CONUS/T2M/Slope/no_stippling/
│   ├── Global/
│   │   ├── {OMEGA/{OMEGA200,OMEGA500},PRECT,SLP,SP,SST,T2M}/{Diff,Historical,Historical Std,Slope}/
│   │   └── {UV10,UV100,UV250,UV500,UV700,UV850}/Historical/
│   ├── NA/
│   │   ├── {Baroclinicity,NAO,Regimes,Stormtrack}/
│   │   └── SST/NAWH/{ERA5,ERSSTv6,HadISST}/
│   └── NH/
│       ├── {BLO,SIN}/
│       └── T2M/{Diff,Historical,Historical Std,Slope}/
├── Table/
├── Timeseries/
│   ├── CCIs/{letters,no letters}/anom/
│   ├── DDs/{BLO,JVI,SIN,ZON}/
│   ├── ENSO/
│   ├── ICEFRAC/{SIA,SIE,SIV}/
│   ├── NAO/gifs/
│   ├── {PRECT,T2M}/{Arctic,Global,NH}/
│   ├── SST/{Arctic,Global,NAWH}/
│   └── Z500/
└── Zonal Mean/{SST,T2M}/
```

Within a leaf folder, most scripts exist in small families that share a common base and differ by a
handful of parameters, most often the vertical extent (`10top` vs. `100top`), hemisphere (`NH` vs.
global/full-latitude), or region (`Global`/`NH`/`Arctic`/`CONUS`).

## Naming conventions

**Scripts** (`Scripts/**/*.py`): every name starts with one of `calc_`, `download_`, `preprocess_` or `plot_`. The one
exception is the folder setup script, `setup_ClimVarChange_Folders.py`. Download and preprocess scripts follow
`<verb>_<Source/Dataset>_<Domain>_<Variable>_<Cadence>.py` (e.g. `preprocess_PIOMAS_Arctic_SIC_Monthly.py`). Analysis
and plot scripts name the diagnostic or variable, the region or variant and the data type, ending in `_Reanalysis` (e.g.
`calc_SIN_Sectors_1940–2025_Reanalysis.py`, `plot_Arctic_T2M_Anoms_Reanalysis.py`,
`plot_TProfileAmpNH_100top_Reanalysis.py`). Year ranges in filenames use a Unicode en dash (`–`, U+2013), e.g.
`plot_AA_T2M_1940–2025_Reanalysis.py`, never an ASCII hyphen; hyphens inside a variable name (e.g. `U925-U700`) are
ordinary ASCII hyphens.

**Data files** (`Data/**/*.nc`): `<Source>_<Domain>_<StartYear>-<EndYear>_<Variable>_<Cadence>[_raw].nc`,
with an ordinary ASCII hyphen in the year range (not the en dash used in script and figure names).
Raw, untouched downloads carry a `_raw` suffix and live under `Data/raw/`; preprocessed and derived
files drop the suffix and live directly under `Data/`. Raw PIOMAS files keep their source names and
formats (`area.H<year>` and `heff.H<year>` binaries and the `grid.dat.txt` model grid). Examples:
- `Data/raw/ERA5_NH_1940-1949_Z500_Daily_raw.nc` → preprocessed to `Data/ERA5_NH_1940-1949_Z500_Daily.nc`
- `Data/ERA5_Global_1940-2025_SST_Monthly.nc` (a full-period preprocessed file)
- `Data/ERA5_CCIs_1940-2025_Annual.nc` (an Analysis-derived diagnostic)

Analysis outputs follow `<Source>[_<Domain>]_<Diagnostic>[_<Variant>]_<Start>-<End>_<Cadence>.nc`
(e.g. `ERA5_BLO_1d_1940-1949_Daily.nc`). Plot scripts may cache intermediate products as
`<Source>_<Domain>_<Start>-<End>_<Variable>[_Slopes|_PValues]_<Season>_<Sector>[_AnnualZonalMeans].nc`
(e.g. `ERA5_Global_1940-2025_TProfile_DJF_NH_AnnualZonalMeans.nc`). Other caches are annual means
(`ERA5_Global_1940-2025_<Variable>_Annual.nc`, `<Dataset>_NAWH_SST[_Index]_<Season>_1940-2025_Annual.nc`),
epoch amplification profiles (`ERA5_Global_<Start>-<End>_to_<Start>-<End>_TProfileAmp_<Season>_<Sector>.nc`)
and the WACE trends (`ERA5_Global_1998-2012_{T2M,SLP}_{Slopes,PValues}_DJF.nc`). Delete a cache to
force it to be recomputed after the upstream data or the method change.

A few data files do not follow the pattern above. The surface pressure preprocess script also writes the 1940–2025 time
mean, `ERA5_Global_1940-2025_SP_Climatology.nc`, with `Climatology` in place of the cadence. The NOAA index files have
no domain (`CPC_NAO_EA_1950-2025_Monthly.nc`, `PSL_NAO_1948-2025_Daily.nc`). The raw ONI and RONI downloads are text
tables and the raw PIOMAS volume file is a CSV-style text table. The regime outputs end in
`<Season>_<FirstWinter>-<LastWinter>.nc`.

Multi-decade daily datasets (ERA5 daily Z500 and NA winds) and the monthly T, U and V profiles are
chunked into 10-year files by the download/preprocess scripts rather than one full-period file.

**Figures** (`Figures/**/*.png`): `Reanalysis_<Region>_<Variable>[_Anoms|_Change|_Diff|_Std][_Months/Seasons/...]_
<StartYear>–<EndYear>[_extra].png`, with the Unicode en dash in the year range (matching script
names, not Data file names). Examples:
- `Reanalysis_Global_T2M_1940–2025.png` (seasonal-cycle-by-year plot, monthly cadence)
- `Reanalysis_Global_T2M_Anoms_Seasons_1940–2025.png` (annual-anomaly trend, by season)
- `Reanalysis_AA_T2M_1940–2025_66.5N.png` (Arctic amplification, region defined by latitude bound)
- `Reanalysis_Arctic_ICEFRAC_Diff_DJF_1941–1970_1991–2020.png` (difference between two epochs)

Figures from non-reanalysis products replace the `Reanalysis_` prefix with the dataset name
(`PIOMAS_Arctic_SIT_...`, `ERSSTv6_NA_SST_Change_...`). Known exceptions to the pattern:
- Profile figures put the years first (`Reanalysis_1981–2010_TProfile_100top_DJF.png`,
  `Reanalysis_1940–2025_TProfileSlope_100top_DJF_NH.png`).
- The PIOMAS SIT climatology maps are `Reanalysis_SIT_<Season>.png` and `Reanalysis_SIT_Std_<Season>.png`,
  with no years and no `PIOMAS_` prefix.
- The PIOMAS SIV timeseries keep the `Reanalysis_` prefix (`Reanalysis_PIOMAS_SIV_...`).
- The NAWH trend map names its ERA5 figures `ERA5_NA_SST_Change_...`, like the other two datasets.

## Data sources

Currently used by the download/preprocess scripts:

- **ERA5** (Climate Data Store API): 2-m temperature, sea surface temperature, sea level pressure, surface pressure,
  geopotential height, 200 and 500 hPa vertical pressure velocity, precipitation, sea ice concentration,
  10/100-m and profile winds, temperature profile. Most variables are global monthly fields; North
  Atlantic 925-700 hPa winds and Northern Hemisphere 500 hPa height are also retrieved as regional
  daily fields.
- **ERSSTv6** and **HadISST**: sea surface temperature.
- **NOAA PSL**: daily NAO index, computed from NCEP/NCAR Reanalysis 1 500 hPa heights (used by the
  Histograms/JLI NAO scripts and the Spatial U850 NAO map), and the monthly Oceanic Niño Index
  (ONI) from ERSSTv6 Niño 3.4 SST anomalies.
- **NOAA CPC**: monthly NAO and EA teleconnection indices (used by the NAO/EA scatter and
  timeseries scripts), and the monthly Relative Oceanic Niño Index (RONI, from ERSSTv5), which CPC
  adopted as its primary ENSO index in 2026.
- **PIOMAS**: sea ice thickness, volume and concentration from a coupled ice-ocean model with data
  assimilation (Zhang & Rothrock 2003), not an observational dataset. Thickness is the grid-cell
  mean (effective) thickness. Concentration and thickness are regridded linearly to 0.25° for maps, but the PIOMAS
  sea ice area and extent in the ICEFRAC timeseries are summed on the native curvilinear grid, with cell areas on the
  WGS84 ellipsoid, because linear regridding is not area-conserving and mixes land zeros into coastal cells.

ERA5 sea-ice concentration before 1979 is prescribed from reconstructions rather than observed by
satellite. The ICEFRAC trend maps loop over start years from 1940 to 1980, and the ICEFRAC
epoch-difference maps compare 1941–1970 with 1991–2020, so any trend or difference that includes
years before 1979 partly reflects those reconstructions.

### ERA5 fields

| Key | CDS variable | Level | Domain and cadence | Variable and units in `Data/` |
|---|---|---|---|---|
| T2M | `2m_temperature` | Surface | Global, monthly | `t2m`, °C |
| SST | `sea_surface_temperature` | Surface | Global, monthly | `sst`, °C |
| SLP | `mean_sea_level_pressure` | Surface | Global, monthly | `SLP`, hPa |
| SP | `surface_pressure` | Surface | Global, monthly, plus the 1940–2025 mean | `SP`, hPa |
| PRECC | `convective_precipitation` | Surface | Global, monthly | `PRECC`, mm month⁻¹ |
| PRECL | `large_scale_precipitation` | Surface | Global, monthly | `PRECL`, mm month⁻¹ |
| ICEFRAC | `sea_ice_cover` | Surface | Global, monthly | `siconc`, fraction (plotted in %) |
| U10, V10 | 10-m wind components | Surface | Global, monthly | `u10`, `v10`, m s⁻¹ |
| U100, V100 | 100-m wind components | Surface | Global, monthly | `u100`, `v100`, m s⁻¹ |
| Z500 | `geopotential` | 500 hPa | Global, monthly | `z`, gpm |
| OMEGA200, OMEGA500 | `vertical_velocity` | 200 hPa, 500 hPa | Global, monthly | `OMEGA200`, `OMEGA500`, Pa s⁻¹ |
| TProfile | `temperature` | 37 levels, 1–1000 hPa | Global, monthly | `t`, °C |
| UProfile | `u_component_of_wind` | 37 levels, 1–1000 hPa | Global, monthly | `u`, m s⁻¹ |
| VProfile | `v_component_of_wind` | 37 levels, 1–1000 hPa | Global, monthly | `v`, m s⁻¹ |
| Z500 (daily) | `geopotential` | 500 hPa | 0–90°N, daily 12 UTC | `z`, gpm |
| U925-U700 | `u_component_of_wind` | 9 levels, 925–700 hPa | 15–75°N, 60°W–0°, daily 12 UTC | `u`, m s⁻¹ |

Every monthly download covers 1940–2025. The profile and daily fields are stored in 10-year files. Precipitation is
converted from ERA5's mean daily accumulation (m) to a monthly total (mm), and the plots add the two components to form
PRECT. Geopotential is divided by g = 9.80665 m s⁻². OMEGA200 and OMEGA500 keep ERA5's sign convention, so negative
values are rising motion.

ERA5 assimilates far fewer observations before the satellite era (1979). Upper-air fields and the
divergent circulation, including OMEGA200 and OMEGA500, then rely more on the forecast model, so trends and epoch
differences that start in the 1940s should be read with that in mind.

## Conventions

**Sectors.** Sector keys are kept short in code, titles, and variable and cache names. As a sector key, `NH`
means all longitudes (180°W–180°E). In profile script and folder names (`plot_TProfileChangeNH_...`,
`Figures/Profile/.../NH/`), `NH` instead means 0–90°N rather than the full 90°S–90°N section.

| Key | Longitudes |
|---|---|
| NH | 180°W–180°E (all longitudes) |
| AM | 140°W–50°W |
| AT | 50°W–40°E |
| AS | 40°E–130°E |
| PA | 130°E–140°W |

**Arctic boundary.** The regional Arctic timeseries (T2M, SST, PRECT) use 66.5°N. The `plot_AA_*`
timeseries loop over 60, 65, 66.5 and 70°N. The local-amplification maps and `plot_LocalAmpArctic`
use 70°N, and `plot_LocalAmpArctic_Latitudes` loops over 60 to 85°N (including 66.56°N). `calc_AA_T2M`
uses 70°N. `calc_CCIs` uses 60°N for its Arctic amplification index and 65°N for the temperature
gradients. Each figure states its boundary.

**DJF.** Winters are labelled by the January year. Because the records start in January, the first
DJF is `year_min + 1`.

**Significance.** Trend p-values come from a two-sided t-test on the least-squares slope, with the
degrees of freedom reduced for lag-1 autocorrelation of the residuals (effective sample size, Santer
et al. 2000). Trend stippling and masks then use an area-weighted Benjamini-Hochberg false discovery
rate (FDR) at α_FDR = 0.10 (`sig_threshold = 2 * .05`). Maps weight by cos(latitude). Profiles
weight by cos(latitude) times pressure thickness and include only the plotted domain (up to 100 or
10 hPa, and 0–90°N for NH profiles). Following Wilks (2016), α_FDR = 2α_global controls field
significance at the 95% confidence level (α_global = 0.05) for spatially correlated fields, so
figures describe shaded or stippled trends as significant at the 95% confidence level after
area-weighted (or area- and pressure-weighted) FDR correction. The one exception,
`plot_T2M_MapChangeGlobal_WACE_Reanalysis.py`, stipples local p < 0.05 without FDR correction.

**Area means.** Area means use cos(latitude) weights over valid points only. Sea surface temperature
means are two-dimensional, so each latitude band counts in proportion to its ocean area.

**Below-ground pressure levels.** ERA5 fills pressure levels that lie below the surface by extrapolation, for example
1000–700 hPa over the Greenland and Antarctic ice sheets and the lower levels over the Tibetan Plateau and the Rockies.
Every script that opens the monthly T, U or V profiles (`calc_CCIs`, all `Plots/Profiles/` scripts, the `Bars/` figure,
the `Spatial/Baroclinicity/` maps and the 250 to 850 hPa `Spatial/UV/` maps) sets a level to NaN wherever it exceeds the
1940–2025 mean surface pressure at that grid point. The OMEGA500 maps and the North Atlantic U850 map mask their single
level the same way. The mask is fixed in time, so trends are not affected by points entering or leaving it. Zonal means,
area means and pressure-weighted means then cover above-ground points only, and latitudes where a level is entirely
below ground are shaded `'gray'` (#808080) in the profile figures, as are below-ground points in the maps named above.
The gray marks missing data and is lighter than the `'dimgray'` axes. The profile, CCI and amplification caches written
before this mask was added must be deleted so that they are recomputed.

**Annual zonal-mean caches.** The `Slopes/` scripts read the monthly T, U and V profiles at most once per season and
sector. Each season and sector has one full-record file,
`ERA5_Global_1940-2025_<Variable>Profile_<Season>_<Sector>_AnnualZonalMeans.nc` (starting in 1941 for DJF), and the
files for the later start years keep its years from that start year onward. For T, the full-record file is joined from
the nine `calc_CCIs` decade caches when all of them exist, cover every year, contain data and are masked below ground
(NaN at 1000 hPa at 90°S). Otherwise it is computed from the monthly files. The `Slopes/T/Series/` scripts read the same
full-record files, and the `Hist/` scripts write the NH ones under the same names.

**Daily fields and diagnostics.** "Daily" ERA5 fields are single 12 UTC snapshots, not daily means. JLI and JSI are
computed from 12 UTC zonal-mean zonal wind over the North Atlantic (60°W–0°, 15–75°N) in two ways. The single-level
indices (`JLI_U700` to `JLI_U925`) are unfiltered daily values, as in White et al. (2019), and the JLI histograms use
850 hPa unless they compare levels. Each of these variables records in its `edge_maxima_days` attribute how many days
have their wind maximum on the domain edge. `JLI_LP10` and `JSI_LP10` follow Woollings et al. (2010) more closely. They
use the mean of 925, 850, 775 and 700 hPa, smoothed with a 61-weight Lanczos low-pass filter with a 10-day cutoff, and
they set days whose maximum lies on the domain edge, plus the first and last 30 days of the record, to NaN. Because the
filter removes synoptic variability, the filtered and unfiltered distributions are not interchangeable. The blocking
index applies the meridional Z500 gradient-reversal criterion at each longitude with a five-day persistence requirement
and no spatial-extent criterion. The JVI is computed once per calendar month and repeated on each day of that month in
the daily files. A month in which no grid point lies within 5 m of the mean height gets NaN. Because the 5 m tolerance
is fixed, the JVI depends on the grid spacing (0.25° here). The JVI scatter plots pair each daily SIN or ZON value with
the JVI of its month, so the colour bar counts days. Sinuosity is the great-circle length of the Z500 isohypse at the
30–70°N mean height divided by the length of the 50°N circle across the sector (Cattiaux et al. 2016). Because the
reference is fixed at 50°N, a flat isohypse lying poleward of 50°N is shorter than the reference, so sector SIN can fall
slightly below 1. Over 1940–2025, values below 1 occur on 0.25% of days in AT (minimum 0.94, mostly in late summer and
autumn), 0.03% in AS, 0.01% in AM and 0.01% in PA. The NH index stays above 1. The North Atlantic regimes are clustered
from linearly detrended daily Z500 anomalies relative to a smoothed daily climatology (see below).

## Analysis diagnostics

Each Analysis script, what it computes, what it reads and what it writes to `Data/`:
- `calc_AA_T2M`: Arctic amplification, Arctic (70–90°N) minus NH annual T2M anomaly relative to 1981–2010. Reads monthly
  T2M and writes `ERA5_AA_1_T2M_1940-2025_Annual.nc`.
- `calc_BLO_Sectors_5d`: Blocking, 1-day gradient reversal (GHGN < −10 m per °lat, GHGS > 0) at 35–75°N, then five-day
  persistence by sector. Reads daily NH Z500 and writes `ERA5_BLO_1d_*` and `ERA5_BLO_5d_Sectors_*` (10-year files).
- `calc_CCIs`: Upper-tropospheric warming, Arctic amplification, polar stratospheric temperature and upper and lower
  tropospheric temperature gradients, by season and sector, with below-ground levels masked. Reads monthly T profiles
  and mean SP and writes `ERA5_CCIs_1940-2025_Annual.nc`.
- `calc_JVI_Sectors`: Jet variability, latitude span of the central 95% of grid points within 5 m of the sector's
  30–70°N mean Z500, per month. Reads daily NH Z500 and writes `ERA5_JVI_Sectors_*` (10-year files).
- `calc_NA_JLI_JSI`: Jet latitude and speed, latitude and value of the maximum zonal-mean zonal wind, refined with a
  cubic spline, at six levels from 925 to 700 hPa, plus a 10-day low-pass filtered 700–925 hPa mean index. Reads daily
  NA winds and writes `ERA5_NA_JLI_JSI_1940-2025_Daily.nc`.
- `calc_NARegimes`: Four North Atlantic regimes (NAO+, BL, NAO−, AR) for DJF and DJFM. Reads daily NH Z500 and writes
  `ERA5_NA_Z500_Clustered_Regimes_*` and `ERA5_NA_Cluster_*`.
- `calc_SIN_Sectors`: Sinuosity of the Z500 isohypse at the 30–70°N mean height. Reads daily NH Z500 and writes
  `ERA5_SIN_Sectors_*` (10-year files).
- `calc_ZON_Sectors`: Zonal index, 20–50°N minus 60–90°N mean Z500. Reads daily NH Z500 and writes `ERA5_ZON_Sectors_*`
  (10-year files).

The regimes come from k-means clustering (500 initialisations) of the leading 14 principal components of detrended,
sqrt(cos φ)-weighted daily Z500 anomalies over 20–80°N, 90°W–30°E. The anomalies are taken from a daily climatology
built from every calendar day of the clustering epoch and smoothed with a 31-day running mean that wraps across the year
boundary, so early December and late February are centred like midwinter days. Each cluster is named by its strongest
dipole, and runs shorter than three days are reassigned.

Several plot families read these outputs, so run the matching Analysis script first:
- Daily-diagnostic timeseries, scatter plots, SIN histograms and the `Spatial/DDs` blocking maps read
  the BLO, JVI, SIN and ZON files.
- The JLI histograms read the JLI/JSI file, and their NAO versions also read the PSL daily NAO index.
- `plot_CCIs`, the CCIs table and `plot_TProfileHist_10top_CCIs` read the CCIs file.
- The `Spatial/NARegimes` maps and `plot_Z500_NARegimes` read the regime files.

## Map figures

Global, NH and Arctic maps share four figure types, each made for annual, DJF and JJA means:
- **Historical**: the 1981–2010 mean.
- **Historical Std**: the 1981–2010 interannual standard deviation of linearly detrended seasonal
  means. The PIOMAS SIT standard deviation is not detrended.
- **Diff**: the 1991–2020 mean minus the 1941–1970 mean (2006–2025 minus 1980–1999 for PIOMAS SIT).
- **Slope**: the least-squares trend per decade to 2025 from each start year 1940, 1950, …, 1980,
  with DJF trends starting one year later. PIOMAS SIT trends cover 1979–2025 only.

Colormaps follow the field: red-blue diverging maps for temperature and pressure, `BrBG` for precipitation (green is
wetter), `BrBG_r` for OMEGA200 and OMEGA500 (green is rising motion), `viridis` for standard deviations, `YlOrRd` for
wind speed, and `cmocean` maps for sea ice and the precipitation climatology. Colorbar labels state any power-of-ten
scaling of the tick values, for example [10⁻³ Pa s⁻¹].

## Environment

`requirements.txt` lists the packages actually imported across `Scripts/`: `numpy`, `xarray`, `netCDF4` (the NetCDF
backend xarray reads/writes through), `pandas`, `matplotlib`, `cartopy`, `cmocean`, `scipy` (`scipy.stats.linregress`
and `scipy.stats.t` for trends, `scipy.interpolate.griddata` for regridding), `statsmodels`, `scikit-learn`,
`scikit-image`, `shapely`, `dask`, `cdsapi` and `requests` (download scripts), and `paramiko` (the PIOMAS SFTP
download). Install with either `conda install --file requirements.txt` or `pip install -r requirements.txt`.

Figures are rendered with LaTeX text (`matplotlib.rc('text', usetex=True)`), which requires a
working TeX installation (`dvipng` and `texlive`) separate from the Python packages above.

**Paths.** Every script resolves the project root relative to its own location (`__file__`), so the
code runs from any folder name and on any machine without edits.

**Docker.** `bin/build_image.sh` builds the `climvarchange` image from `Dockerfile` (conda environment
plus TeX), and `bin/run_container.sh <script>` runs a script with the project mounted at
`/usr/local/src/ClimVarChange`. Run it from the project root, since it mounts the current folder,
e.g. `bin/run_container.sh Scripts/Utilities/setup_ClimVarChange_Folders.py`.

## Script conventions

`SCRIPTRULES.txt` records the conventions every script follows. Each script opens with a docstring
naming its sources and author, then runs top to bottom through banner-labelled blocks: imports, helper
functions, start time, directories, parameters, loading, computation or plotting, saving and end time.
Scripts print fixed opening and closing banners, save figures at 1000 dpi and resolve every path from
their own location. The closing banner reports the script's run time, and progress messages are printed
to the console rather than written with the logging module.

## Acknowledgments

The data visualization approach used throughout this repository, particularly the plotting style and figure conventions,
is inspired by the code and figures of Zachary Labe (https://zacklabe.com/). Many thanks to him for making his work
publicly accessible.

## Author

Julian B. Arnheim, Department of Earth System Science, University of California, Irvine (jarnheim@uci.edu)

## References

Every work cited in the scripts or in this README.

Arnheim, J. B., Peings, Y., & Magnusdottir, G. (2025). Contrasting Arctic amplification response in the Community Earth
System Model Large Ensembles and implications for the North Atlantic region. *Journal of Geophysical Research:
Atmospheres*, *130*, e2024JD042490. https://doi.org/10.1029/2024JD042490

Barnes, E. A. (2013). Revisiting the evidence linking Arctic amplification to extreme weather in midlatitudes.
*Geophysical Research Letters*, *40*(17), 4734–4739. https://doi.org/10.1002/grl.50880

Blackmon, M. L. (1976). A climatological spectral study of the 500 mb geopotential height of the Northern Hemisphere.
*Journal of the Atmospheric Sciences*, *33*(8), 1607–1623.
https://doi.org/10.1175/1520-0469(1976)033%3C1607:ACSSOT%3E2.0.CO;2

Blackmon, M. L., Wallace, J. M., Lau, N.-C., & Mullen, S. L. (1977). An observational study of the Northern Hemisphere
wintertime circulation. *Journal of the Atmospheric Sciences*, *34*(7), 1040–1053.
https://doi.org/10.1175/1520-0469(1977)034%3C1040:AOSOTN%3E2.0.CO;2

Bracegirdle, T. J. (2022). Early-to-late winter 20th century North Atlantic multidecadal atmospheric variability in
observations, CMIP5 and CMIP6. *Geophysical Research Letters*, *49*(11), e2022GL098212.
https://doi.org/10.1029/2022GL098212

Cattiaux, J., Peings, Y., Saint-Martin, D., Trou-Kechout, N., & Vavrus, S. J. (2016). Sinuosity of midlatitude
atmospheric flow in a warming world. *Geophysical Research Letters*, *43*(15), 8259–8268.
https://doi.org/10.1002/2016GL070309

Chung, C., & Nigam, S. (1999). Weighting of geophysical data in principal component analysis. *Journal of Geophysical
Research: Atmospheres*, *104*(D14), 16925–16928. https://doi.org/10.1029/1999JD900234

Duchon, C. E. (1979). Lanczos filtering in one and two dimensions. *Journal of Applied Meteorology*, *18*(8),
1016–1022. https://doi.org/10.1175/1520-0450(1979)018%3C1016:LFIOAT%3E2.0.CO;2

Falkena, S. K. J., de Wiljes, J., Weisheimer, A., & Shepherd, T. G. (2020). Revisiting the identification of
wintertime atmospheric circulation regimes in the Euro-Atlantic sector. *Quarterly Journal of the Royal Meteorological
Society*, *146*(731), 2801–2814. https://doi.org/10.1002/qj.3818

Francis, J. A., & Vavrus, S. J. (2015). Evidence for a wavier jet stream in response to rapid Arctic warming.
*Environmental Research Letters*, *10*(1), 014005. https://doi.org/10.1088/1748-9326/10/1/014005

Gong, T., & Luo, D. (2017). Ural blocking as an amplifier of the Arctic sea ice decline in winter. *Journal of
Climate*, *30*(7), 2639–2654. https://doi.org/10.1175/JCLI-D-16-0548.1

Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horányi, A., Muñoz-Sabater, J., Nicolas, J., Peubey, C., Radu,
R., Schepers, D., Simmons, A., Soci, C., Abdalla, S., Abellan, X., Balsamo, G., Bechtold, P., Biavati, G., Bidlot,
J., Bonavita, M., ... Thépaut, J.-N. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal
Meteorological Society*, *146*(730), 1999–2049. https://doi.org/10.1002/qj.3803

Hoskins, B. J., & Valdes, P. J. (1990). On the existence of storm-tracks. *Journal of the Atmospheric Sciences*,
*47*(15), 1854–1864. https://doi.org/10.1175/1520-0469(1990)047%3C1854:OTEOST%3E2.0.CO;2

Hurrell, J. W. (1995). Decadal trends in the North Atlantic Oscillation: Regional temperatures and precipitation.
*Science*, *269*(5224), 676–679. https://doi.org/10.1126/science.269.5224.676

Iversen, T., Bentsen, M., Bethke, I., Debernard, J. B., Kirkevåg, A., Seland, Ø., Drange, H., Kristjansson, J. E.,
Medhaug, I., Sand, M., & Seierstad, I. A. (2013). The Norwegian Earth System Model, NorESM1-M – Part 2: Climate
response and scenario projections. *Geoscientific Model Development*, *6*(2), 389–415.
https://doi.org/10.5194/gmd-6-389-2013

Liang, Y.-C., Lutsko, N. J., & Kwon, Y.-O. (2025). Exploring the atmospheric responses to Arctic sea-ice loss in
Google's NeuralGCM. *Journal of Advances in Modeling Earth Systems*, *17*, e2025MS005264.
https://doi.org/10.1029/2025MS005264

Outten, S., Li, C., King, M. P., Suo, L., Siew, P. Y. F., Cheung, H., Davy, R., Dunn-Sigouin, E., Furevik, T., He,
S., Madonna, E., Sobolowski, S., Spengler, T., & Woollings, T. (2023). Reconciling conflicting evidence for the cause
of the observed early 21st century Eurasian cooling. *Weather and Climate Dynamics*, *4*(1), 95–114.
https://doi.org/10.5194/wcd-4-95-2023

Park, I.-H., & Yeh, S.-W. (2024). Projections of the North Atlantic warming hole can be constrained using ocean
surface density as an emergent constraint. *Communications Earth & Environment*, *5*, 98.
https://doi.org/10.1038/s43247-024-01269-y

Park, I.-H., Yeh, S.-W., Dewitte, B., Wang, G., Kirtman, B. P., & An, S.-I. (2024). North Atlantic warming hole
modulates interhemispheric asymmetry of future temperature and precipitation. *Earth's Future*, *12*, e2023EF004146.
https://doi.org/10.1029/2023EF004146

Peings, Y., Cattiaux, J., Vavrus, S., & Magnusdottir, G. (2017). Late twenty-first-century changes in the midlatitude
atmospheric circulation in the CESM Large Ensemble. *Journal of Climate*, *30*(15), 5943–5960.
https://doi.org/10.1175/JCLI-D-16-0340.1

Peings, Y., Cattiaux, J., Vavrus, S. J., & Magnusdottir, G. (2018). Projected squeezing of the wintertime
North-Atlantic jet. *Environmental Research Letters*, *13*(7), 074016. https://doi.org/10.1088/1748-9326/aacc79

Rahmstorf, S., Box, J. E., Feulner, G., Mann, M. E., Robinson, A., Rutherford, S., & Schaffernicht, E. J. (2015).
Exceptional twentieth-century slowdown in Atlantic Ocean overturning circulation. *Nature Climate Change*, *5*(5),
475–480. https://doi.org/10.1038/nclimate2554

Santer, B. D., Wigley, T. M. L., Boyle, J. S., Gaffen, D. J., Hnilo, J. J., Nychka, D., Parker, D. E., & Taylor, K. E.
(2000). Statistical significance of trends and trend differences in layer-average atmospheric temperature time
series. *Journal of Geophysical Research: Atmospheres*, *105*(D6), 7337–7356. https://doi.org/10.1029/1999JD901105

Scherrer, S. C., Croci-Maspoli, M., Schwierz, C., & Appenzeller, C. (2006). Two-dimensional indices of atmospheric
blocking and their statistical relationship with winter climate patterns in the Euro-Atlantic region. *International
Journal of Climatology*, *26*(2), 233–249. https://doi.org/10.1002/joc.1250

Schweiger, A., Lindsay, R., Zhang, J., Steele, M., Stern, H., & Kwok, R. (2011). Uncertainty in modeled Arctic sea ice
volume. *Journal of Geophysical Research: Oceans*, *116*, C00D06. https://doi.org/10.1029/2011JC007084

Sweeney, A. J., Fu, Q., Po-Chedley, S., Wang, H., & Wang, M. (2023). Internal variability increased Arctic
amplification during 1980–2022. *Geophysical Research Letters*, *50*(24), e2023GL106060.
https://doi.org/10.1029/2023GL106060

Tibaldi, S., & Molteni, F. (1990). On the operational predictability of blocking. *Tellus A*, *42*(3), 343–365.
https://doi.org/10.3402/tellusa.v42i3.11882

Wallace, J. M., & Gutzler, D. S. (1981). Teleconnections in the geopotential height field during the Northern
Hemisphere winter. *Monthly Weather Review*, *109*(4), 784–812.
https://doi.org/10.1175/1520-0493(1981)109%3C0784:TITGHF%3E2.0.CO;2

White, R. H., Hilgenbrink, C., & Sheshadri, A. (2019). The importance of Greenland in setting the northern preferred
position of the North Atlantic eddy-driven jet. *Geophysical Research Letters*, *46*(23), 14126–14134.
https://doi.org/10.1029/2019GL084780

Wilks, D. S. (2016). "The stippling shows statistically significant grid points": How research results are routinely
overstated and overinterpreted, and what to do about it. *Bulletin of the American Meteorological Society*, *97*(12),
2263–2273. https://doi.org/10.1175/BAMS-D-15-00267.1

Woollings, T. (2008). Vertical structure of anthropogenic zonal-mean atmospheric circulation change. *Geophysical
Research Letters*, *35*(19), L19702. https://doi.org/10.1029/2008GL034883

Woollings, T., Hannachi, A., & Hoskins, B. (2010). Variability of the North Atlantic eddy-driven jet stream.
*Quarterly Journal of the Royal Meteorological Society*, *136*(649), 856–868. https://doi.org/10.1002/qj.625

Zhang, J., & Rothrock, D. A. (2003). Modeling global sea ice with a thickness and enthalpy distribution model in
generalized curvilinear coordinates. *Monthly Weather Review*, *131*(5), 845–861.
https://doi.org/10.1175/1520-0493(2003)131%3C0845:MGSIWA%3E2.0.CO;2