# Tableau S13 (valeurs definitives) : indices ERA5 aux vrais niveaux et indices reconstruits, AMJ 1989-2005.
# Meme grille pour les deux versions (centres de maille AFR-44 a 0,44 degre, moyenne de boite non ponderee) et meme echantillonnage temporel :
#   AEJ et Gt : moyennes mensuelles ERA5 (toutes heures) pour les deux versions ;
#   AEW       : champs de 00 UTC pour les deux versions (v700 d'ERA5 ; v700 interpole = 3/7 v500 + 4/7 v850), lus dans calcul_final/era5/aew_s13.csv.
# Ecrit tableau_S13.csv et tableau_S13_series.csv dans le dossier courant (memes valeurs que dans essais_ml/resultats).
import numpy as np, pandas as pd, netCDF4 as nc
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import chemins as C
sys.path.insert(0, str(C.INDICES))
import era5_comparable as E
d, lat, lon, yr, mo = E.ouvrir(C.ERA5_U_MENSUEL); lev = [float(x) for x in d['pressure_level'][:]]; print('niveaux u :', lev, '| grille', len(lat), 'x', len(lon), '| pas', abs(lat[1] - lat[0]))
g = lambda p: E.amj(E.boite(np.ma.filled(d['u'][:, lev.index(p)].astype('f8'), np.nan), lat, lon, 'aej', 'modele'), yr, mo)
u600 = g(600.); aej = 0.714 * g(500.) + 0.286 * g(850.)
d, lat, lon, yr, mo = E.ouvrir(C.ERA5_T_MENSUEL); lev = [float(x) for x in d['pressure_level'][:]]; print('niveaux t :', lev)
c = lambda p: E.amj(E.boite(np.ma.filled(d['t'][:, lev.index(p)].astype('f8'), np.nan), lat, lon, 'sahara', 'modele'), yr, mo) - E.amj(E.boite(np.ma.filled(d['t'][:, lev.index(p)].astype('f8'), np.nan), lat, lon, 'guinee', 'modele'), yr, mo)
t925 = c(925.); t850 = c(850.)
d, lat, lon, yr, mo = E.ouvrir(C.ERA5_T2M_MENSUEL)
t2 = E.amj(E.boite(np.ma.filled(d['t2m'][:].astype('f8'), np.nan), lat, lon, 'sahara', 'modele'), yr, mo) - E.amj(E.boite(np.ma.filled(d['t2m'][:].astype('f8'), np.nan), lat, lon, 'guinee', 'modele'), yr, mo)
gt = 0.5 * t850 + 0.5 * t2
fin = pd.read_csv(C.ERA5_CSV / 'era5_comparable_AMJ.csv').set_index('Year'); print('controle : AEJ et Gt reconstruits = indices finaux ? ecarts max %.1e et %.1e' % (np.abs(aej - fin.AEJ.to_numpy()).max(), np.abs(gt - fin.GradT.to_numpy()).max()))
a = pd.read_csv(C.ERA5_CSV / 'aew_s13.csv', index_col=0)
rng = np.random.default_rng(1989)
def ligne(nom, vrai, rec, unite):
    r = np.corrcoef(vrai, rec)[0, 1]; bs = []
    for _ in range(10000):
        i = rng.integers(0, 17, 17); bs.append(np.corrcoef(vrai[i], rec[i])[0, 1])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    print('%-4s vrai niveau %+.2f %s (ET %.3f) | reconstruit %+.2f (ET %.3f) | rapport des ET %.2f | r = %.2f (IC 95 %% : %.2f a %.2f)' % (nom, vrai.mean(), unite, vrai.std(ddof=0), rec.mean(), rec.std(ddof=0), rec.std(ddof=0) / vrai.std(ddof=0), r, lo, hi))
    return dict(Index=nom, True_level_mean=vrai.mean(), Reconstructed_mean=rec.mean(), SD_ratio=rec.std(ddof=0) / vrai.std(ddof=0), r=r, r_p025=lo, r_p975=hi)
L = [ligne('AEJ', u600, aej, 'm/s'), ligne('Gt', t925, gt, 'K'), ligne('AEW', a.vrai_v700_00UTC.to_numpy(), a.reconstruit_00UTC.to_numpy(), 'm/s')]
pd.DataFrame(L).round(4).to_csv('tableau_S13.csv', index=False)
pd.DataFrame({'Year': range(1989, 2006), 'AEJ_600hPa': u600, 'AEJ_reconstruit': aej, 'Gt_925hPa': t925, 'Gt_reconstruit': gt, 'AEW_700hPa_00UTC': a.vrai_v700_00UTC.to_numpy(), 'AEW_reconstruit_00UTC': a.reconstruit_00UTC.to_numpy(), 'AEW_indice_final': a.indice_final.to_numpy()}).round(5).to_csv('tableau_S13_series.csv', index=False)
print('AEW : reconstruit 00 UTC contre indice final (moyennes journalieres) r = %.3f' % np.corrcoef(a.reconstruit_00UTC, a.indice_final)[0, 1])
