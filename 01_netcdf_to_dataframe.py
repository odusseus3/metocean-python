"""
Script 1 : Lecture NetCDF → DataFrame / CSV
============================================
Objectif : charger un fichier NetCDF metocean (ERA5, HOMERE, WAVEWATCH III, etc.),
           explorer son contenu, extraire les variables voulues et exporter en CSV.

Librairies requises :
    pip install xarray netcdf4 pandas numpy

Usage :
    - Modifie la variable FILE_PATH avec ton fichier .nc
    - Adapte VARIABLES selon ce que contient ton fichier (voir étape 2)
"""

import xarray as xr
import pandas as pd
import numpy as np

# ─────────────────────────────────────────────
# PARAMÈTRES — À ADAPTER
# ─────────────────────────────────────────────

FILE_PATH = "test_era5_northsea.nc"          # chemin vers ton NetCDF

# Noms des variables dans ton NetCDF (peut varier selon la source)
# ERA5 exemple    : "swh", "mwp", "mwd", "u10", "v10"
# HOMERE exemple  : "hs", "tp", "dir"
# Adapte après avoir regardé l'étape 2 ci-dessous
VARIABLES = ["swh", "mwp", "mwd", "u10", "v10"]    # Hs, Tp, Direction

OUTPUT_CSV = "metocean_data.csv"       # fichier de sortie


# ─────────────────────────────────────────────
# ÉTAPE 1 — Charger le fichier
# ─────────────────────────────────────────────

print("Chargement du fichier NetCDF...")
ds = xr.open_dataset(FILE_PATH)


# ─────────────────────────────────────────────
# ÉTAPE 2 — Explorer le contenu du fichier
# ─────────────────────────────────────────────
# C'est l'équivalent du "ncdisp" en MATLAB.
# Affiche toutes les variables, dimensions, et unités disponibles.

print("\n=== CONTENU DU FICHIER ===")
print(ds)

print("\n=== VARIABLES DISPONIBLES ===")
for var in ds.data_vars:
    attrs = ds[var].attrs
    units = attrs.get("units", "?")
    long_name = attrs.get("long_name", "")
    print(f"  {var:20s} | unités: {units:15s} | {long_name}")

print("\n=== DIMENSIONS ===")
for dim, size in ds.dims.items():
    print(f"  {dim}: {size}")


# ─────────────────────────────────────────────
# ÉTAPE 3 — Sélection d'un point (lat/lon)
# ─────────────────────────────────────────────
# Si le NetCDF couvre une grille spatiale, on sélectionne
# le point le plus proche d'un site d'intérêt.
# Si le fichier est déjà un point unique, cette étape peut être sautée.

# Exemple : site en Mer du Nord
LATITUDE  = 55.0   # degrés N — à modifier
LONGITUDE = 3.0    # degrés E — à modifier

# Vérifie que des coordonnées lat/lon existent dans le fichier
if "latitude" in ds.coords or "lat" in ds.coords:
    lat_name = "latitude" if "latitude" in ds.coords else "lat"
    lon_name = "longitude" if "longitude" in ds.coords else "lon"

    print(f"\nSélection du point le plus proche de ({LATITUDE}°N, {LONGITUDE}°E)...")
    ds_point = ds.sel(
        {lat_name: LATITUDE, lon_name: LONGITUDE},
        method="nearest"
    )
    lat_actual = float(ds_point[lat_name])
    lon_actual = float(ds_point[lon_name])
    print(f"  → Point sélectionné : {lat_actual:.3f}°N, {lon_actual:.3f}°E")
else:
    # Fichier déjà à un seul point (pas de grille)
    ds_point = ds
    print("\nPas de grille spatiale détectée — utilisation directe du fichier.")


# ─────────────────────────────────────────────
# ÉTAPE 4 — Extraction des variables
# ─────────────────────────────────────────────

print(f"\nExtraction des variables : {VARIABLES}")

# Filtre les variables qui existent vraiment dans le fichier
variables_ok = [v for v in VARIABLES if v in ds_point.data_vars]
variables_missing = [v for v in VARIABLES if v not in ds_point.data_vars]

if variables_missing:
    print(f"  ⚠️  Variables non trouvées (vérifier les noms) : {variables_missing}")
    print(f"     Variables disponibles : {list(ds_point.data_vars)}")

# Conversion en DataFrame pandas
df = ds_point[variables_ok].to_dataframe()

# Supprimer les colonnes de coordonnées spatiales inutiles (lat/lon en index)
df = df.reset_index()
cols_to_drop = [c for c in df.columns if c in ("latitude", "longitude", "lat", "lon")]
df = df.drop(columns=cols_to_drop)

# Index temporel propre
df = df.set_index("time")
df.index = pd.to_datetime(df.index)
df.index.name = "datetime"

print(f"\nDataFrame résultant : {len(df)} lignes, {len(df.columns)} colonnes")
print(df.head(10))


# ─────────────────────────────────────────────
# ÉTAPE 5 — Renommage optionnel pour clarté
# ─────────────────────────────────────────────
# Adapte ce dictionnaire à tes noms de variables réels

rename_map = {
    "swh": "Hs_m",          # Significant Wave Height (ERA5)
    "mwp": "Tp_s",          # Mean Wave Period (ERA5)
    "mwd": "Dir_deg",       # Mean Wave Direction (ERA5)
    "hs":  "Hs_m",          # Hs (HOMERE/WAVEWATCH)
    "tp":  "Tp_s",          # Pic period
    "dir": "Dir_deg",       # Direction
    "u10": "U10_m_s",       # Vent zonal 10m
    "v10": "V10_m_s",       # Vent méridional 10m
}

# Renommer seulement les colonnes présentes
rename_actual = {k: v for k, v in rename_map.items() if k in df.columns}
df = df.rename(columns=rename_actual)

# Calcul vitesse vent si composantes u/v disponibles
if "U10_m_s" in df.columns and "V10_m_s" in df.columns:
    df["WindSpeed_m_s"] = np.sqrt(df["U10_m_s"]**2 + df["V10_m_s"]**2)
    df["WindDir_deg"]   = (270 - np.degrees(np.arctan2(df["V10_m_s"], df["U10_m_s"]))) % 360
    print("Vitesse et direction vent calculées depuis u10/v10.")

print(f"\nColonnes finales : {list(df.columns)}")


# ─────────────────────────────────────────────
# ÉTAPE 6 — Nettoyage basique
# ─────────────────────────────────────────────

n_before = len(df)
df = df.dropna(how="all")   # supprime lignes entièrement NaN
n_after = len(df)

if n_before != n_after:
    print(f"Lignes supprimées (NaN) : {n_before - n_after}")

print(f"\nPériode couverte : {df.index[0]} → {df.index[-1]}")
print(f"Pas de temps détecté : {df.index[1] - df.index[0]}")


# ─────────────────────────────────────────────
# ÉTAPE 7 — Export CSV
# ─────────────────────────────────────────────

df.to_csv(OUTPUT_CSV, float_format="%.3f")
print(f"\n✅ Fichier exporté : {OUTPUT_CSV}")
print("   → Ce CSV peut être rechargé avec : df = pd.read_csv('metocean_data.csv', index_col=0, parse_dates=True)")
