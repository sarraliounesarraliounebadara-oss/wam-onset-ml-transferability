# Bilan des 500 permutations (tableau S14) : lit les deux series de essais_ml/resultats/permutations_LOYO, recalcule la valeur observee (cible non permutee) avec le meme code.
# Ecrit perm500_bilan.csv dans le dossier courant (memes valeurs que essais_ml/resultats/tableau_S14.csv).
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
E = A.estimators(1); m = (y.sum() - y) / 16; clim = np.abs(m - y).mean()
p = pd.concat([pd.read_csv(C.RESULTATS / 'permutations_LOYO' / ('permutations_500_serie_%s.csv' % x)) for x in 'ab'], ignore_index=True)
print('tirages', len(p), 'graines', sorted(p.graine.unique()), 'doublons', p.duplicated(['graine', 'tirage']).sum(), 'valeurs manquantes', int(p.isna().sum().sum()))
print('MAE climatologie observee %.4f' % clim)
L = []
for nom in ('Ridge', 'ExtraTrees'):
    yh = loyo(E[nom], y); r = np.corrcoef(yh, y)[0, 1]; mae = np.abs(yh - y).mean(); g = clim - mae; re = np.corrcoef(yh - m, y)[0, 1]
    c, cg, ce = p[nom + '_r'].to_numpy(), p[nom + '_gain_MAE'].to_numpy(), p[nom + '_r_ecart'].to_numpy()
    L.append(dict(estimateur=nom, MAE_obs=mae, r_obs=r, gain_obs=g, r_ecart_obs=re,
        r_perm_moy=c.mean(), r_perm_med=np.median(c), r_perm_p2_5=np.percentile(c, 2.5), r_perm_p97_5=np.percentile(c, 97.5), part_r_negatif=(c < 0).mean(),
        part_r_perm_inferieur_ou_egal_obs=(c <= r).mean(), p_r_inf=((c <= r).sum() + 1) / (len(c) + 1),
        gain_perm_moy=cg.mean(), gain_perm_p2_5=np.percentile(cg, 2.5), gain_perm_p97_5=np.percentile(cg, 97.5), part_gain_positif=(cg > 0).mean(),
        part_gain_perm_inferieur_ou_egal_obs=(cg <= g).mean(), part_gain_perm_superieur_ou_egal_obs=(cg >= g).mean(),
        r_ecart_perm_moy=ce.mean(), r_ecart_p2_5=np.percentile(ce, 2.5), r_ecart_p97_5=np.percentile(ce, 97.5), part_r_ecart_negatif=(ce < 0).mean(), part_r_ecart_inf_obs=(ce <= re).mean()))
t = pd.DataFrame(L).set_index('estimateur').T; pd.set_option('display.float_format', lambda v: '%.4f' % v); print(t)
t.to_csv('perm500_bilan.csv')
# stabilite entre les deux moities
for g_, q in p.groupby('graine'):
    print('graine', g_, 'n', len(q), ' Ridge r moy %.3f neg %.3f | ET r moy %.3f neg %.3f' % (q.Ridge_r.mean(), (q.Ridge_r < 0).mean(), q.ExtraTrees_r.mean(), (q.ExtraTrees_r < 0).mean()))
