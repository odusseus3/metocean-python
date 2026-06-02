"""
Script 3 : Statistiques extrêmes — Valeurs de retour Hs
========================================================
Objectif : calculer les valeurs de retour Hs (Hs10, Hs50, Hs100)
           à partir d'une série temporelle horaire.

Deux méthodes implémentées :
    1. BMA — Block Maxima Annual (maxima annuels + fitting GEV/Gumbel)
    2. POT — Peaks Over Threshold (dépassements de seuil + fitting GPD)

Ces deux méthodes sont le standard dans les études metocean offshore
(DNV-RP-C205, ISO 19901-1, DNVGL-ST-0437).

Librairies requises :
    pip install pandas numpy matplotlib scipy

Usage :
    Lance après avoir généré metocean_data.csv avec le Script 1
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from scipy.optimize import curve_fit

# ─────────────────────────────────────────────
# PARAMÈTRES
# ─────────────────────────────────────────────

INPUT_CSV   = "metocean_data.csv"
COL_HS      = "Hs_m"
SITE_NAME   = "Site Mer du Nord"

# Périodes de retour à calculer (années)
RETURN_PERIODS = [1, 2, 5, 10, 25, 50, 100, 200]

# Seuil POT : percentile utilisé pour définir le seuil (typiquement P95–P99)
POT_PERCENTILE = 95

# Séparation minimale entre deux pics POT (heures) — évite de compter
# deux fois la même tempête (typiquement 48–72h en offshore)
POT_MIN_SEPARATION_H = 72

# ─────────────────────────────────────────────
# CHARGEMENT
# ─────────────────────────────────────────────

print("Chargement des données...")
df = pd.read_csv(INPUT_CSV, index_col=0, parse_dates=True)
hs = df[COL_HS].dropna()

n_years = (hs.index[-1] - hs.index[0]).days / 365.25
print(f"Période : {hs.index[0].date()} → {hs.index[-1].date()}  ({n_years:.1f} ans)")
print(f"N = {len(hs)} valeurs horaires")
print(f"Hs max observé : {hs.max():.2f} m\n")


# ══════════════════════════════════════════════
# MÉTHODE 1 — BLOCK MAXIMA ANNUAL (BMA)
# ══════════════════════════════════════════════
#
# Principe : extraire le maximum de Hs pour chaque année civile,
#            puis fitter une loi GEV (ou Gumbel) sur ces maxima.
#
# Avantage  : simple, robuste, standard DNVGL
# Limite    : perd de l'information (un seul événement par an)
# Besoin    : minimum 10 ans de données recommandé

print("=" * 55)
print("MÉTHODE 1 — BLOCK MAXIMA ANNUAL (GEV + Gumbel)")
print("=" * 55)

# Maxima annuels
annual_max = hs.resample("YE").max().dropna()
# .resample("YE") = groupe par année, .max() = prend le maximum
# Equivalent MATLAB : accumarray(years, hs, [], @max)

n_ann = len(annual_max)
print(f"Maxima annuels extraits : {n_ann} années")
print(annual_max.round(2).to_string())

# ── Fitting GEV (Generalized Extreme Value) ──
# La GEV englobe 3 distributions selon le paramètre de forme ξ (xi) :
#   ξ > 0  → Fréchet  (queue lourde — vagues offshore typiques)
#   ξ = 0  → Gumbel   (queue exponentielle)
#   ξ < 0  → Weibull  (queue bornée)
#
# scipy.stats.genextreme : paramètres = (c=-ξ, loc=μ, scale=σ)
# Attention : scipy utilise c = -ξ (signe inversé vs convention DNVGL)

gev_c, gev_loc, gev_scale = stats.genextreme.fit(annual_max.values, loc=annual_max.mean())
xi_gev = -gev_c   # convention standard
print(f"\nFitting GEV : μ={gev_loc:.3f}  σ={gev_scale:.3f}  ξ={xi_gev:.3f}")

# ── Fitting Gumbel (cas particulier ξ=0) ──
gum_loc, gum_scale = stats.gumbel_r.fit(annual_max.values)
print(f"Fitting Gumbel : μ={gum_loc:.3f}  σ={gum_scale:.3f}")

# ── Valeurs de retour BMA ──
# Pour une période de retour T ans :
#   Probabilité de non-dépassement annuel = 1 - 1/T
#   Valeur de retour = quantile(1 - 1/T) de la distribution fittée

print(f"\n{'T (ans)':<10} {'Hs GEV (m)':<14} {'Hs Gumbel (m)':<14}")
print("-" * 38)

bma_gev    = {}
bma_gumbel = {}

for T in RETURN_PERIODS:
    p      = 1 - 1 / T                           # probabilité de non-dépassement
    hs_gev = stats.genextreme.ppf(p, gev_c, loc=gev_loc, scale=gev_scale)
    hs_gum = stats.gumbel_r.ppf(p, loc=gum_loc, scale=gum_scale)
    bma_gev[T]    = hs_gev
    bma_gumbel[T] = hs_gum
    print(f"  {T:<8} {hs_gev:<14.2f} {hs_gum:<14.2f}")


# ══════════════════════════════════════════════
# MÉTHODE 2 — PEAKS OVER THRESHOLD (POT)
# ══════════════════════════════════════════════
#
# Principe : identifier tous les pics de tempête dépassant un seuil u,
#            puis fitter une loi GPD (Generalized Pareto Distribution)
#            sur les dépassements (exceedances = Hs - u).
#
# Avantage  : utilise toutes les tempêtes (plus d'information)
# Limite    : sensible au choix du seuil u
# Standard  : DNV-RP-C205 Section 3.7

print("\n" + "=" * 55)
print("MÉTHODE 2 — PEAKS OVER THRESHOLD (GPD)")
print("=" * 55)

# ── Seuil ──
u = np.percentile(hs.values, POT_PERCENTILE)
print(f"Seuil u (P{POT_PERCENTILE}) = {u:.2f} m")

# ── Extraction des pics indépendants ──
# On identifie tous les maxima locaux au-dessus du seuil,
# en imposant une séparation minimale entre pics (indépendance des tempêtes)

above_threshold = hs[hs > u]

peaks = []
last_peak_time = None

for time, value in above_threshold.items():
    if last_peak_time is None:
        peaks.append((time, value))
        last_peak_time = time
    else:
        hours_since_last = (time - last_peak_time).total_seconds() / 3600
        if hours_since_last >= POT_MIN_SEPARATION_H:
            # Nouveau pic indépendant
            peaks.append((time, value))
            last_peak_time = time
        else:
            # Même tempête : garde seulement le maximum
            if value > peaks[-1][1]:
                peaks[-1] = (time, value)
                last_peak_time = time

peaks_df   = pd.DataFrame(peaks, columns=["time", "Hs"]).set_index("time")
exceedances = peaks_df["Hs"] - u   # dépassements au-dessus du seuil

n_peaks = len(peaks_df)
lambda_pot = n_peaks / n_years   # taux moyen de pics par an
print(f"Pics indépendants extraits : {n_peaks}  ({lambda_pot:.1f} pics/an)")
print(f"Hs max des pics : {peaks_df['Hs'].max():.2f} m")

# ── Fitting GPD sur les dépassements ──
# GPD(ξ, σ) : scipy utilise genpareto(c=ξ, scale=σ)
gpd_c, gpd_loc, gpd_scale = stats.genpareto.fit(exceedances.values, floc=0)
xi_gpd = gpd_c
print(f"\nFitting GPD : σ={gpd_scale:.3f}  ξ={xi_gpd:.3f}")

# ── Valeurs de retour POT ──
# Pour période de retour T ans :
#   N_T = T * lambda  (nombre de pics attendus en T ans)
#   Probabilité de non-dépassement de l'exceedance : 1 - 1/(T * lambda)
#   Valeur de retour = u + quantile GPD(1 - 1/(T*lambda))

print(f"\n{'T (ans)':<10} {'Hs POT-GPD (m)':<16}")
print("-" * 26)

pot_gpd = {}
for T in RETURN_PERIODS:
    p_exc  = 1 - 1 / (T * lambda_pot)
    p_exc  = min(p_exc, 0.9999)   # évite les valeurs > 1
    exc_T  = stats.genpareto.ppf(p_exc, gpd_c, loc=0, scale=gpd_scale)
    hs_T   = u + exc_T
    pot_gpd[T] = hs_T
    print(f"  {T:<8} {hs_T:<16.2f}")


# ══════════════════════════════════════════════
# TABLEAU RÉCAPITULATIF
# ══════════════════════════════════════════════

print("\n" + "=" * 55)
print("TABLEAU RÉCAPITULATIF — Valeurs de retour Hs (m)")
print("=" * 55)
print(f"\n{'T (ans)':<10} {'BMA-GEV':<12} {'BMA-Gumbel':<14} {'POT-GPD':<12}")
print("-" * 48)
for T in RETURN_PERIODS:
    print(f"  {T:<8} {bma_gev[T]:<12.2f} {bma_gumbel[T]:<14.2f} {pot_gpd[T]:<12.2f}")


# ══════════════════════════════════════════════
# FIGURES
# ══════════════════════════════════════════════

fig = plt.figure(figsize=(16, 12))
fig.suptitle(f"Analyse des valeurs extrêmes — {SITE_NAME}", fontsize=13, fontweight="bold")
gs = gridspec.GridSpec(2, 2, figure=fig)


# ── Figure 1 : Probability plot BMA (Gumbel paper) ──
# Vérifie visuellement la qualité du fitting
# Si les points suivent la droite → bon fitting

ax1 = fig.add_subplot(gs[0, 0])

# Positions de plotting empiriques (Gringorten formula — standard hydrologie)
n   = len(annual_max)
i   = np.arange(1, n + 1)
Fem = (i - 0.44) / (n + 0.12)   # probabilité empirique de non-dépassement
T_emp = 1 / (1 - Fem)            # période de retour empirique

# Réduction de Gumbel : y = -ln(-ln(F))
y_emp = -np.log(-np.log(Fem))
sorted_max = np.sort(annual_max.values)

# Droite Gumbel théorique
y_th  = np.linspace(y_emp.min() - 0.5, y_emp.max() + 1.5, 100)
hs_th = gum_loc + gum_scale * y_th

ax1.plot(y_th, hs_th, "b-", linewidth=1.5, label="Gumbel fitté", zorder=1)
ax1.scatter(y_emp, sorted_max, color="red", s=50, zorder=2, label="Maxima annuels")

# Axe X secondaire : période de retour
ax1_top = ax1.twiny()
t_ticks = [2, 5, 10, 25, 50, 100]
y_ticks = [-np.log(-np.log(1 - 1/t)) for t in t_ticks]
ax1_top.set_xlim(ax1.get_xlim())
ax1_top.set_xticks(y_ticks)
ax1_top.set_xticklabels([str(t) for t in t_ticks], fontsize=8)
ax1_top.set_xlabel("Période de retour (ans)", fontsize=9)

ax1.set_xlabel("Réduction de Gumbel  [-ln(-ln(F))]")
ax1.set_ylabel("Hs (m)")
ax1.set_title("Probability plot — BMA Gumbel")
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)


# ── Figure 2 : Courbe de valeurs de retour (les 3 méthodes) ──

ax2 = fig.add_subplot(gs[0, 1])

T_range = np.logspace(0, 3, 200)   # 1 à 1000 ans, échelle log

# GEV
p_range  = 1 - 1 / T_range
hs_gev_c = stats.genextreme.ppf(p_range, gev_c, loc=gev_loc, scale=gev_scale)

# Gumbel
hs_gum_c = stats.gumbel_r.ppf(p_range, loc=gum_loc, scale=gum_scale)

# POT-GPD
p_exc_range = np.clip(1 - 1 / (T_range * lambda_pot), 0, 0.9999)
exc_range   = stats.genpareto.ppf(p_exc_range, gpd_c, loc=0, scale=gpd_scale)
hs_pot_c    = u + exc_range

ax2.semilogx(T_range, hs_gev_c, "b-",  linewidth=2, label="BMA-GEV")
ax2.semilogx(T_range, hs_gum_c, "g--", linewidth=2, label="BMA-Gumbel")
ax2.semilogx(T_range, hs_pot_c, "r-",  linewidth=2, label="POT-GPD")

# Points empiriques
ax2.scatter(T_emp, sorted_max, color="black", s=40, zorder=5, label="Maxima annuels", marker="o")

# Lignes de référence Hs10 / Hs50 / Hs100
for T_ref, color in [(10, "orange"), (50, "red"), (100, "darkred")]:
    ax2.axvline(T_ref, color=color, linestyle=":", alpha=0.5, linewidth=1)
    ax2.text(T_ref * 1.05, ax2.get_ylim()[0] if ax2.get_ylim()[0] > 0 else 0.5,
             f"T={T_ref}",  fontsize=7, color=color)

ax2.set_xlabel("Période de retour (ans)")
ax2.set_ylabel("Hs (m)")
ax2.set_title("Courbe des valeurs de retour")
ax2.legend(fontsize=9)
ax2.grid(True, which="both", alpha=0.3)
ax2.set_xlim([1, 1000])


# ── Figure 3 : Série temporelle + maxima annuels ──

ax3 = fig.add_subplot(gs[1, 0])

# Sous-échantillonne pour la lisibilité (1 point / jour)
hs_daily = hs.resample("1D").max()
ax3.plot(hs_daily.index, hs_daily.values, color="steelblue",
         linewidth=0.4, alpha=0.7, label="Hs max journalier")

# Maxima annuels
ax3.scatter(annual_max.index, annual_max.values,
            color="red", s=60, zorder=5, label="Maximum annuel", marker="^")

# Seuil POT
ax3.axhline(u, color="orange", linestyle="--", linewidth=1.5,
            label=f"Seuil POT (P{POT_PERCENTILE} = {u:.2f} m)")

ax3.set_xlabel("Date")
ax3.set_ylabel("Hs (m)")
ax3.set_title("Série temporelle et extraction des extrêmes")
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)


# ── Figure 4 : Tableau récap visuel ──

ax4 = fig.add_subplot(gs[1, 1])
ax4.axis("off")

col_labels  = ["T (ans)", "BMA-GEV (m)", "BMA-Gumbel (m)", "POT-GPD (m)"]
table_data  = [[str(T),
                f"{bma_gev[T]:.2f}",
                f"{bma_gumbel[T]:.2f}",
                f"{pot_gpd[T]:.2f}"] for T in RETURN_PERIODS]

table = ax4.table(
    cellText=table_data,
    colLabels=col_labels,
    loc="center",
    cellLoc="center"
)
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.8)

# Met en évidence T=10, 50, 100
highlight_rows = {RETURN_PERIODS.index(T) + 1: T for T in [10, 50, 100] if T in RETURN_PERIODS}
for row_idx in highlight_rows:
    for col_idx in range(4):
        table[row_idx, col_idx].set_facecolor("#FFF3CD")

ax4.set_title("Valeurs de retour Hs — Récapitulatif", fontweight="bold", pad=15)


plt.tight_layout()
plt.savefig("extreme_value_analysis.png", dpi=150, bbox_inches="tight")
print("\n✅ Figure sauvegardée : extreme_value_analysis.png")
plt.show()

print("\n✅ Analyse terminée.")
print(f"""
Résultats clés :
  Hs10  (GEV)    = {bma_gev[10]:.2f} m
  Hs50  (GEV)    = {bma_gev[50]:.2f} m
  Hs100 (GEV)    = {bma_gev[100]:.2f} m
  Hs100 (POT)    = {pot_gpd[100]:.2f} m
""")
