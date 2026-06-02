# Metocean Python Toolkit

Python scripts for metocean data analysis — ERA5 hindcast, statistical analysis, and extreme value estimation.

## Scripts

| Script | Description |
|--------|-------------|
| `00_generate_test_netcdf.py` | Generate synthetic ERA5-format NetCDF for testing |
| `00b_download_era5.py` | Download ERA5 data (waves + wind) via Copernicus CDS API |
| `01_netcdf_to_dataframe.py` | Load NetCDF → extract variables → export CSV |
| `02_basic_metocean_analysis.py` | Descriptive stats, monthly
