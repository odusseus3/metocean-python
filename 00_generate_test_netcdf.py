"""
Script 0 : Génération d'un fichier NetCDF de test
==================================================
Crée un fichier NetCDF synthétique qui simule une sortie ERA5
avec les variables metocean classiques sur un point de grille.

Variables générées :
    swh  — Significant Wave Height (Hs) en mètres
    mwp  — Mean Wave Period (Tp) en secondes
    mwd  — Mean Wave Direction en degrés
    u10  — Composante vent zonale à 10m (m/s)
    v10  — Composante vent méridionale à 10m (m/s)

Période : 5 ans de données horaires (2018–2022)
Grille   : 3x3 points lat/lon centrés sur la Mer du Nord

Librairies requises :
    pip install netcdf4 numpy pandas
"""

import numpy as np
import pandas as pd
from netCDF4 import Dataset
import os

# ─────────────────────────────────────────────
# PARAMÈTRES
# ─────────────────────────────────────────────

OUTPUT_FILE = "test_era5_northsea.nc"
SEED        = 42   # reproductibilité

# Grille spatiale (3x3 points)
LATITUDES  = np.array([54.0, 55.0, 56.0])   # °N
LONGITUDES = np.array([2.0,  3.0,  4.0])    # °E

# Période temporelle
DATE_START = "2018-01-01"
DATE_END   = "2022-12-31 23:00"
FREQ       = "1h"

rng = np.random.default_rng(SEED)

# ─────────────────────────────────────────────
# GÉNÉRATION DES DONNÉES SYNTHÉTIQUES
# ─────────────────────────────────────────────

print("Génération des données temporelles...")

times = pd.date_range(DATE_START, DATE_END, freq=FREQ)
n_t   = len(times)
n_lat = len(LATITUDES)
n_lon = len(LONGITUDES)

print(f"  Période  : {DATE_START} → {DATE_END}")
print(f"  N points : {n_t} heures  ({n_t / 8760:.1f} ans)")
print(f"  Grille   : {n_lat} x {n_lon} points lat/lon")

# ── Saisonnalité : Hs plus élevé en hiver ──
doy         = times.day_of_year.values                    # jour de l'année 1–365
seasonal    = 1.0 + 0.8 * np.cos(2 * np.pi * (doy - 15) / 365)  # max en janvier

# ── Hs (m) — distribution de Rayleigh avec saisonnalité ──
# Valeurs typiques Mer du Nord : mean ~1.2m, P99 ~5m, max ~8m
hs_base = rng.rayleigh(scale=0.9, size=(n_t, n_lat, n_lon))
hs      = np.clip(hs_base * seasonal[:, None, None], 0.1, 12.0).astype("f4")

# ── Tp (s) — corrélé à Hs (relation empirique Tp ≈ 4 * sqrt(Hs)) ──
tp_base = 3.5 * np.sqrt(hs) + rng.normal(0, 0.5, (n_t, n_lat, n_lon))
tp      = np.clip(tp_base, 2.0, 20.0).astype("f4")

# ── Direction vagues (°) — dominante SO (225°) avec dispersion ──
mwd_base = rng.vonmises(mu=np.deg2rad(225), kappa=1.5, size=(n_t, n_lat, n_lon))
mwd      = (np.rad2deg(mwd_base) % 360).astype("f4")

# ── Vent à 10m : composantes u/v ──
# Vent dominant SO, vitesse corrélée à Hs
wind_speed = 3.0 * hs[:, :, :] + rng.rayleigh(scale=1.5, size=(n_t, n_lat, n_lon))
wind_speed = np.clip(wind_speed, 0.5, 35.0).astype("f4")

wind_dir_rad = rng.vonmises(mu=np.deg2rad(45), kappa=1.2, size=(n_t, n_lat, n_lon))  # direction VERS
u10 = (-wind_speed * np.sin(wind_dir_rad)).astype("f4")   # composante zonale
v10 = (-wind_speed * np.cos(wind_dir_rad)).astype("f4")   # composante méridionale

print("  Données générées ✓")

# ─────────────────────────────────────────────
# ÉCRITURE DU FICHIER NETCDF
# ─────────────────────────────────────────────

print(f"\nÉcriture du fichier NetCDF : {OUTPUT_FILE} ...")

# Référence temporelle ERA5 : heures depuis 1900-01-01 00:00:00
time_ref    = pd.Timestamp("1900-01-01 00:00:00")
time_values = ((times - time_ref).total_seconds() / 3600).astype("i4")

with Dataset(OUTPUT_FILE, "w", format="NETCDF4") as nc:

    # ── Dimensions ──
    nc.createDimension("time",      n_t)
    nc.createDimension("latitude",  n_lat)
    nc.createDimension("longitude", n_lon)

    # ── Variables de coordonnées ──
    v_time = nc.createVariable("time", "i4", ("time",))
    v_time.units     = "hours since 1900-01-01 00:00:00.0"
    v_time.calendar  = "gregorian"
    v_time.long_name = "time"
    v_time[:]        = time_values

    v_lat = nc.createVariable("latitude", "f4", ("latitude",))
    v_lat.units     = "degrees_north"
    v_lat.long_name = "latitude"
    v_lat[:]        = LATITUDES

    v_lon = nc.createVariable("longitude", "f4", ("longitude",))
    v_lon.units     = "degrees_east"
    v_lon.long_name = "longitude"
    v_lon[:]        = LONGITUDES

    # ── Variables metocean ──
    def add_var(name, data, units, long_name, fill=-32767.0):
        v = nc.createVariable(name, "f4", ("time", "latitude", "longitude"),
                              fill_value=fill, zlib=True, complevel=4)
        v.units     = units
        v.long_name = long_name
        v[:]        = data
        return v

    add_var("swh", hs,  "m",     "Significant height of combined wind waves and swell")
    add_var("mwp", tp,  "s",     "Mean wave period")
    add_var("mwd", mwd, "degrees true", "Mean wave direction")
    add_var("u10", u10, "m s**-1", "10 metre U wind component")
    add_var("v10", v10, "m s**-1", "10 metre V wind component")

    # ── Attributs globaux (style ERA5) ──
    nc.Conventions  = "CF-1.6"
    nc.history      = "Fichier synthétique généré pour formation Python MetOcean"
    nc.institution  = "Test data"
    nc.source       = "Synthetic — ERA5 format"
    nc.area         = "North Sea"

file_size_mb = os.path.getsize(OUTPUT_FILE) / 1e6
print(f"  Fichier créé : {OUTPUT_FILE}  ({file_size_mb:.1f} MB)")

# ─────────────────────────────────────────────
# VÉRIFICATION RAPIDE
# ─────────────────────────────────────────────

print("\n── Vérification des statistiques ──")
print(f"  Hs  : mean={hs.mean():.2f} m  |  max={hs.max():.2f} m  |  P99={np.percentile(hs, 99):.2f} m")
print(f"  Tp  : mean={tp.mean():.2f} s  |  max={tp.max():.2f} s")
print(f"  U10 : mean={u10.mean():.2f} m/s  |  max={np.abs(u10).max():.2f} m/s")

print("""
✅ Fichier prêt.

Prochaines étapes :
  1. Lance 01_netcdf_to_dataframe.py avec :
       FILE_PATH  = "test_era5_northsea.nc"
       VARIABLES  = ["swh", "mwp", "mwd", "u10", "v10"]
       LATITUDE   = 55.0
       LONGITUDE  = 3.0
  2. Puis lance 02_basic_metocean_analysis.py sur le CSV généré.
""")
