"""
Script 00b : Téléchargement ERA5 via API Copernicus CDS
=======================================================
Télécharge les données ERA5 (vagues + vent) directement depuis
le Climate Data Store (CDS) d'ECMWF.

Le fichier .nc généré est directement compatible avec les Scripts 01, 02, 03.

Variables téléchargées :
    swh  — Significant height of combined wind waves and swell (Hs)
    mwp  — Mean wave period (Tp)
    mwd  — Mean wave direction (Dir)
    u10  — 10m U wind component
    v10  — 10m V wind component

═══════════════════════════════════════════════════════
ÉTAPE PRÉALABLE OBLIGATOIRE — Créer un compte CDS
═══════════════════════════════════════════════════════
1. Va sur : https://cds.climate.copernicus.eu
2. Clique "Register" et crée un compte gratuit
3. Une fois connecté, va sur : https://cds.climate.copernicus.eu/profile
4. Copie ton "Personal Access Token" (longue chaîne de caractères)
5. Colle ce token dans la variable CDS_TOKEN ci-dessous

Installation :
    pip install cdsapi

Temps de téléchargement estimé :
    ~1 an de données houraires sur une petite zone : 2–10 minutes
    ~10 ans : 20–60 minutes (selon la taille de la zone)
"""

import cdsapi
import os

# ─────────────────────────────────────────────
# PARAMÈTRES — À ADAPTER
# ─────────────────────────────────────────────

CDS_TOKEN = "42288e2a-557c-440d-97a2-8c4fd3cbac72"

# Point d'intérêt — le script télécharge une petite boîte ±0.5° autour
LAT = 55.0   # degrés N
LON =  3.0   # degrés E

# Zone calculée automatiquement (±0.5° = ~2x2 points de grille ERA5)
AREA = [LAT + 0.5, LON - 0.5, LAT - 0.5, LON + 0.5]  # [N, O, S, E]

# Période temporelle — téléchargée année par année (limite CDS)
YEAR_START = 2013
YEAR_END   = 2022

# Résolution spatiale ERA5 natif
GRID = [0.25, 0.25]

# Pas de temps : 3h (réduit la taille x3 vs horaire — suffisant pour stats extrêmes)
# Pour revenir à horaire : hours = [f"{h:02d}:00" for h in range(0, 24)]
TIMESTEP_HOURS = [0, 3, 6, 9, 12, 15, 18, 21]

# Dossier de sortie (un fichier .nc par année)
OUTPUT_DIR = "era5_yearly"


# ─────────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)

cdsapirc_path = os.path.expanduser("~/.cdsapirc")
with open(cdsapirc_path, "w") as f:
    f.write(f"url: https://cds.climate.copernicus.eu/api\n")
    f.write(f"key: {CDS_TOKEN}\n")

days  = [f"{d:02d}" for d in range(1, 32)]
hours = [f"{h:02d}:00" for h in TIMESTEP_HOURS]

client = cdsapi.Client()

# Toutes les combinaisons année/mois à télécharger
combos = [(y, m) for y in range(YEAR_START, YEAR_END + 1) for m in range(1, 13)]
n_total = len(combos)
print(f"Téléchargement ERA5 : {YEAR_START}–{YEAR_END}  ({n_total} requêtes mensuelles)")
print(f"Point  : {LAT}°N  {LON}°E  (boîte ±0.5°)")
print(f"Pas    : {len(TIMESTEP_HOURS)}h  ({len(TIMESTEP_HOURS)} pas/jour)\n")


# ─────────────────────────────────────────────
# TÉLÉCHARGEMENT MOIS PAR MOIS
# ─────────────────────────────────────────────
# Une requête par mois = taille minimale, aucun risque de "cost limit exceeded"

downloaded = []

for i, (year, month) in enumerate(combos, 1):
    output_file = os.path.join(OUTPUT_DIR, f"era5_{year}_{month:02d}.nc")

    if os.path.exists(output_file):
        print(f"  [{i:3d}/{n_total}] {year}-{month:02d} — déjà présent ✓")
        downloaded.append(output_file)
        continue

    print(f"  [{i:3d}/{n_total}] {year}-{month:02d} — téléchargement...")

    client.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": ["reanalysis"],
            "variable": [
                "significant_height_of_combined_wind_waves_and_swell",
                "mean_wave_period",
                "mean_wave_direction",
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
            ],
            "year":  [str(year)],
            "month": [f"{month:02d}"],
            "day":   days,
            "time":  hours,
            "area":  AREA,
            "data_format": "netcdf",        # nouveau paramètre API CDS 2024
            "download_format": "unarchived",
        },
        output_file
    )

    size_mb = os.path.getsize(output_file) / 1e6
    print(f"           ✅ {size_mb:.1f} MB")
    downloaded.append(output_file)


# ─────────────────────────────────────────────
# FUSION EN UN SEUL FICHIER NetCDF
# ─────────────────────────────────────────────

print(f"\nFusion de {len(downloaded)} fichiers mensuels...")

try:
    import xarray as xr
    ds_all = xr.open_mfdataset(downloaded, combine="by_coords")
    output_merged = "era5_download.nc"
    ds_all.to_netcdf(output_merged)
    ds_all.close()
    size_mb = os.path.getsize(output_merged) / 1e6
    print(f"✅ Fichier fusionné : {output_merged}  ({size_mb:.0f} MB)")
    FINAL_FILE = output_merged

except Exception as e:
    print(f"⚠️  Fusion automatique échouée : {e}")
    print(f"   Utilise directement les fichiers annuels dans {OUTPUT_DIR}/")
    FINAL_FILE = downloaded[0]  # utilise la première année pour les instructions


# ─────────────────────────────────────────────
# INSTRUCTIONS SUITE
# ─────────────────────────────────────────────

lat_centre = (AREA[0] + AREA[2]) / 2
lon_centre = (AREA[1] + AREA[3]) / 2

print(f"""
Prochaines étapes — dans 01_netcdf_to_dataframe.py, modifie :
  FILE_PATH  = "{FINAL_FILE}"
  VARIABLES  = ["swh", "mwp", "mwd", "u10", "v10"]
  LATITUDE   = {lat_centre:.1f}
  LONGITUDE  = {lon_centre:.1f}

Puis lance :
  python 01_netcdf_to_dataframe.py
  python 02_basic_metocean_analysis.py
  python 03_extreme_value_analysis.py
""")
