# Test par permutation pour le tableau S14 : les annees de la cible CHIRPS sont permutees, puis tout le protocole de l'estimateur est rejoue
# (pour chaque RCM : 17 ajustements en retirant une annee, reglages fixes du tableau S2, puis moyenne des quatre RCM et scores).
# Ridge et Extra Trees n'ont pas d'etape de selection d'hyperparametres : le protocole complet est donc reproduit.
# Usage : python perm500.py <graine> <nombre> <fichier de sortie>
import numpy as np, pandas as pd
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import chemins as C
sys.path.insert(0, str(C.ESSAIS))
from sklearn.base import clone
import alternatives as A
F = str(C.RESULTATS) + '/'; FE = ['AEJ', 'TEJ', 'AEW', 'WAM_u', 'WAM_v', 'Shear', 'GradT']; M = ['CANRCM4', 'HIRHAM5', 'RACMO22T', 'RCA4']; Y = list(range(1989, 2006))
d = pd.read_csv(F + 'source_dates.csv'); y = d[d.model == 'CHIRPS'].set_index('year').day_mean4.loc[Y].to_numpy(float)
a0 = pd.read_csv(C.ESSAIS / 'annual_predictors_AMJ.csv'); X = {k: a0[a0.Dataset == k].sort_values('Year')[FE].to_numpy() for k in M}
def loyo(est, yy):
    out = np.zeros((4, 17))
    for j, k in enumerate(M):
        for i in range(17):
            tr = np.arange(17) != i; out[j, i] = clone(est).fit(X[k][tr], yy[tr]).predict(X[k][i:i + 1])[0]
    return out.mean(0)
E = A.estimators(1); graine, n, sortie = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; rng = np.random.default_rng(graine); L = []
for k in range(n):
    yp = rng.permutation(y); mp = (yp.sum() - yp) / 16; clim = np.abs(mp - yp).mean(); ligne = dict(graine=graine, tirage=k)
    for nom in ('Ridge', 'ExtraTrees'):
        yh = loyo(E[nom], yp); ligne[nom + '_r'] = np.corrcoef(yh, yp)[0, 1]; ligne[nom + '_gain_MAE'] = clim - np.abs(yh - yp).mean(); ligne[nom + '_r_ecart'] = np.corrcoef(yh - mp, yp)[0, 1]
    L.append(ligne)
    if (k + 1) % 25 == 0: pd.DataFrame(L).to_csv(sortie, index=False)
pd.DataFrame(L).to_csv(sortie, index=False)
