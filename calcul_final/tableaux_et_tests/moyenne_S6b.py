#!/usr/bin/env python3
"""Colonne « moyenne des quatre RCM » du tableau S6b.
Corrélation entre la moyenne arithmétique année par année des indices AMJ des quatre RCM (EVAL) et la date CHIRPS,
avec le même intervalle de rééchantillonnage que les autres colonnes (physique.py : graine 5405087, 10 000 tirages
des 17 années). Aucun ajustement. Le script vérifie d'abord qu'il retrouve les intervalles déjà publiés d'un RCM.
Usage : python moyenne_S6b.py DOSSIER_essais_ml"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
E = Path(sys.argv[1]); R = E / 'resultats'
FE = ['AEJ', 'TEJ', 'AEW', 'WAM_u', 'WAM_v', 'Shear', 'GradT']; MOD = ['CANRCM4', 'HIRHAM5', 'RACMO22T', 'RCA4']
an = pd.read_csv(E / 'annual_predictors_AMJ.csv'); sd = pd.read_csv(R / 'source_dates.csv'); oc = pd.read_csv(R / 'onset_corr.csv')
y = sd[sd.model == 'CHIRPS'].sort_values('year').day_mean4.to_numpy(float)
X = {d: an[an.Dataset == d].sort_values('Year')[FE].to_numpy(float) for d in MOD + ['ENSEMBLE']}
assert np.allclose(X['ENSEMBLE'], np.mean([X[m] for m in MOD], axis=0), atol=1e-10)   # moyenne arithmétique, poids égaux
def corr(a, b):
    a = a - a.mean(-1, keepdims=True); b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
take = np.random.default_rng(5405087).integers(0, 17, size=(10000, 17))
def ligne(a):
    with np.errstate(invalid='ignore', divide='ignore'): q = corr(a[take], y[take])
    return float(corr(a, y)), *np.nanpercentile(q, [2.5, 97.5])
for m in MOD:   # contrôle : mêmes valeurs que onset_corr.csv
    for j, f in enumerate(FE):
        r, lo, hi = ligne(X[m][:, j]); t = oc[(oc.Model == m) & (oc.Predictor == f)].iloc[0]
        assert abs(r - t.r) < 1e-9 and abs(lo - t.p025) < 1e-9 and abs(hi - t.p975) < 1e-9, (m, f, r, lo, hi, t.r, t.p025, t.p975)
out = pd.DataFrame([[f, *ligne(X['ENSEMBLE'][:, j])] for j, f in enumerate(FE)], columns=['Predictor', 'r', 'p025', 'p975'])
out.to_csv(R / 'tableau_S6b_moyenne.csv', index=False); print('contrôle sur les quatre RCM : intervalles de onset_corr.csv retrouvés'); print(out.round(3).to_string(index=False))
print('intervalles incluant zéro :', int(((out.p025 < 0) & (out.p975 > 0)).sum()), 'sur 7')
