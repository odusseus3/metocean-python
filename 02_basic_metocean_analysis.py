"""
Script 2 : Analyse metocean basique — Hs / Tp / Vent
=====================================================
Objectif : à partir du CSV généré par le Script 1 (ou tout CSV metocean),
           produire les analyses statistiques de base.

Analyses incluses :
    1. Statistiques descriptives (mean, std, percentiles)
    2. Stats mensuelles (Hs moyen par mois)
    3. Scatter plot Hs vs Tp
    4. Histogramme Hs
    5. Rose des vagues (Hs par secteur directionnel)
    6. Tableau percentiles Hs annuel et saisonnier

Librairies requises :
    pip install pandas numpy matplotlib scipy

Usage :
    - Lance ce script après avoir généré metocean_data.csv avec le Script 1
    - Ou charge directement un CSV avec les bonnes colonnes (voir PARAMÈTRES)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy import stats

# ─────────────────────────────────────────────
# PARAMÈTRES — À ADAPTER
# ─────────────────────────────────────────────

INPUT_CSV    = "metocean_data.csv"   # fichier d'entrée (généré par script 1)
COL_HS       = "Hs_m"               # nom colonne Hs
COL_TP       = "Tp_s"               # nom colonne Tp
COL_DIR      = "Dir_deg"            # nom colonne direction vagues (optionnel)
COL_WIND     = "WindSpeed_m_s"      # nom colonne vitesse vent (optionnel)
COL_WINDDIR  = "WindDir_deg"        # nom colonne direction vent (optionnel)

SITE_NAME    = "Site d'étude"       # nom du site pour les titres


# ─────────────────────────────────────────────
# CHARGEMENT
# ─────────────────────────────────────────────

print("Chargement des données...")
df = pd.read_csv(INPUT_CSV, index_col=0, parse_dates=True)

# Vérification des colonnes disponibles
print(f"Colonnes disponibles : {list(df.columns)}")
print(f"Période : {df.index[0].date()} → {df.index[-1].date()}")
print(f"N = {len(df)} enregistrements\n")

# Colonnes optionnelles présentes ?
has_dir   = COL_DIR in df.columns
has_wind  = COL_WIND in df.columns
has_wdir  = COL_WINDDIR in df.columns


# ─────────────────────────────────────────────
# 1. STATISTIQUES DESCRIPTIVES
# ─────────────────────────────────────────────

print("=" * 50)
print("1. STATISTIQUES DESCRIPTIVES")
print("=" * 50)

cols_analyse = [c for c in [COL_HS, COL_TP, COL_WIND] if c in df.columns]
stats_desc = df[cols_analyse].describe(percentiles=[.1, .25, .5, .75, .9, .95, .99])
print(stats_desc.round(3))


# ─────────────────────────────────────────────
# 2. PERCENTILES Hs — ANNUEL ET SAISONNIER
# ─────────────────────────────────────────────

print("\n" + "=" * 50)
print("2. PERCENTILES Hs (m)")
print("=" * 50)

percentiles = [50, 75, 90, 95, 99]

# Mapping saisons (hémisphère nord)
saison_map = {12: "Hiver", 1: "Hiver", 2: "Hiver",
              3: "Printemps", 4: "Printemps", 5: "Printemps",
              6: "Été", 7: "Été", 8: "Été",
              9: "Automne", 10: "Automne", 11: "Automne"}
df["Saison"] = df.index.month.map(saison_map)

perc_rows = {"Annuel": df[COL_HS].dropna()}
for saison in ["Hiver", "Printemps", "Été", "Automne"]:
    perc_rows[saison] = df.loc[df["Saison"] == saison, COL_HS].dropna()

perc_data = {}
for label, serie in perc_rows.items():
    perc_data[label] = {f"P{p}": np.percentile(serie, p) for p in percentiles}
    perc_data[label]["Max"] = serie.max()
    perc_data[label]["Mean"] = serie.mean()

df_perc = pd.DataFrame(perc_data).T[["Mean"] + [f"P{p}" for p in percentiles] + ["Max"]]
print(df_perc.round(2))


# ─────────────────────────────────────────────
# 3. STATS MENSUELLES
# ─────────────────────────────────────────────

print("\n" + "=" * 50)
print("3. Hs MOYEN PAR MOIS")
print("=" * 50)

monthly = df.groupby(df.index.month)[COL_HS].agg(["mean", "max", "std"])
monthly.index = ["Jan","Fév","Mar","Avr","Mai","Jun","Jul","Aoû","Sep","Oct","Nov","Déc"]
print(monthly.round(2))


# ─────────────────────────────────────────────
# FIGURES
# ─────────────────────────────────────────────

n_plots = 3 + (1 if has_dir else 0)
fig = plt.figure(figsize=(16, 12))
fig.suptitle(f"Analyse MetOcean — {SITE_NAME}", fontsize=14, fontweight="bold")


# ── Figure 1 : Histogramme Hs ──────────────────

ax1 = fig.add_subplot(2, 2, 1)
hs = df[COL_HS].dropna()

ax1.hist(hs, bins=40, color="steelblue", edgecolor="white", linewidth=0.5, density=True)
ax1.set_xlabel("Hs (m)")
ax1.set_ylabel("Densité de probabilité")
ax1.set_title("Distribution de Hs")

# Ajout percentiles P50, P90, P99
for p, color, ls in [(50, "orange", "--"), (90, "red", "--"), (99, "darkred", ":")]:
    val = np.percentile(hs, p)
    ax1.axvline(val, color=color, linestyle=ls, linewidth=1.5, label=f"P{p} = {val:.2f} m")
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)


# ── Figure 2 : Scatter Hs vs Tp ────────────────

ax2 = fig.add_subplot(2, 2, 2)

if COL_TP in df.columns:
    mask = df[COL_HS].notna() & df[COL_TP].notna()
    hs_sc = df.loc[mask, COL_HS]
    tp_sc = df.loc[mask, COL_TP]

    # Densité de points pour colorier le scatter
    xy = np.vstack([hs_sc, tp_sc])
    try:
        z = stats.gaussian_kde(xy)(xy)
        idx_sort = z.argsort()
        ax2.scatter(hs_sc.iloc[idx_sort], tp_sc.iloc[idx_sort],
                    c=z[idx_sort], s=3, cmap="viridis", alpha=0.7)
    except Exception:
        ax2.scatter(hs_sc, tp_sc, s=3, alpha=0.3, color="steelblue")

    ax2.set_xlabel("Hs (m)")
    ax2.set_ylabel("Tp (s)")
    ax2.set_title("Scatter Hs – Tp")
    ax2.grid(True, alpha=0.3)
else:
    ax2.text(0.5, 0.5, f"Colonne '{COL_TP}' non disponible",
             ha="center", va="center", transform=ax2.transAxes)
    ax2.set_title("Scatter Hs – Tp")


# ── Figure 3 : Hs mensuel (boxplot) ────────────

ax3 = fig.add_subplot(2, 2, 3)

month_data = [df.loc[df.index.month == m, COL_HS].dropna().values for m in range(1, 13)]
bp = ax3.boxplot(month_data, patch_artist=True, medianprops=dict(color="red", linewidth=2))

for patch in bp["boxes"]:
    patch.set_facecolor("lightsteelblue")

ax3.set_xticks(range(1, 13))
ax3.set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"])
ax3.set_xlabel("Mois")
ax3.set_ylabel("Hs (m)")
ax3.set_title("Distribution mensuelle de Hs")
ax3.grid(True, alpha=0.3, axis="y")


# ── Figure 4 : Rose des vagues (si direction disponible) ──

if has_dir:
    ax4 = fig.add_subplot(2, 2, 4, projection="polar")

    DIR_BINS = np.arange(0, 361, 22.5)     # 16 secteurs
    HS_BINS  = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 99]  # classes Hs
    COLORS   = cm.Blues(np.linspace(0.3, 1.0, len(HS_BINS) - 1))

    dir_vals = df[COL_DIR].dropna().values
    hs_vals  = df.loc[df[COL_DIR].notna(), COL_HS].values
    theta    = np.deg2rad(DIR_BINS[:-1] + 11.25)  # centre de chaque secteur
    width    = np.deg2rad(22.5)

    bottom = np.zeros(16)
    for i, (hs_low, hs_high) in enumerate(zip(HS_BINS[:-1], HS_BINS[1:])):
        mask_hs = (hs_vals >= hs_low) & (hs_vals < hs_high)
        counts, _ = np.histogram(dir_vals[mask_hs], bins=DIR_BINS)
        freq = counts / len(dir_vals) * 100  # en %
        ax4.bar(theta, freq, width=width, bottom=bottom,
                color=COLORS[i], label=f"{hs_low}–{hs_high} m", alpha=0.85)
        bottom += freq

    ax4.set_theta_zero_location("N")
    ax4.set_theta_direction(-1)
    ax4.set_title("Rose des vagues (Hs)", pad=15)
    ax4.legend(loc="lower right", bbox_to_anchor=(1.3, -0.1), fontsize=7, title="Hs (m)")

else:
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.text(0.5, 0.5, f"Colonne direction '{COL_DIR}' non disponible\npour la rose des vagues",
             ha="center", va="center", transform=ax4.transAxes)
    ax4.set_title("Rose des vagues")


plt.tight_layout()
plt.savefig("metocean_analysis.png", dpi=150, bbox_inches="tight")
print("\n✅ Figure sauvegardée : metocean_analysis.png")
plt.show()

print("\n✅ Analyse terminée.")
