# Indice AEW d'ERA5 calcule comme pour les modeles : moyenne journaliere des 4 heures, v700 = 3/7 v500 + 4/7 v850,
# grille AFR-44 (0.44 deg), filtre passe-bande 2-10 jours (cdo), ecart-type glissant 11 jours par maille, moyenne de boite 5-15N, 10W-10E.
# Le filtre est applique a chaque segment mars-juillet (verifie sur 1989 : +0.1 % par rapport a l'annee entiere).
# Usage : python aew_era5.py [fichiers .nc]   (defaut : les fichiers des dossiers ERA5_V_6H de chemins.py). Sortie : calcul_final/era5.
import glob, importlib.util, numpy as np, netCDF4 as nc, pandas as pd
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import chemins as C
from scipy.interpolate import RegularGridInterpolator
spec = importlib.util.spec_from_file_location('X', str(C.INDICES / 'extraire_indices_cordex.py')); X = importlib.util.module_from_spec(spec); spec.loader.exec_module(X)
LO44 = -24.64 + 0.44 * np.arange(194); LA44 = -45.76 + 0.44 * np.arange(201); EPS = 1e-6
la = LA44[(LA44 >= 5 - EPS) & (LA44 <= 15 + EPS)]; lo = LO44[(LO44 >= -10 - EPS) & (LO44 <= 10 + EPS)]; P = np.array(np.meshgrid(la, lo, indexing='ij')).reshape(2, -1).T
lignes = []; jours = []
fichiers = sys.argv[1:] or [f for d_ in C.ERA5_V_6H for f in glob.glob(str(d_ / '*.nc'))]
for f in sorted(fichiers):
    d = nc.Dataset(f); lev = [float(x) for x in d['pressure_level'][:]]; lat = np.asarray(d['latitude'][:], 'f8'); lon = np.asarray(d['longitude'][:], 'f8'); o = np.argsort(lat)
    t = d['valid_time']; dt = nc.num2date(t[:], t.units); yr = np.array([x.year for x in dt]); mo = np.array([x.month for x in dt]); hr = np.array([x.hour for x in dt]); dy = np.array([x.day for x in dt])
    for y in sorted(set(yr)):
        s = (yr == y) & (mo >= 3) & (mo <= 7); n = int(s.sum())
        assert n == 612 and sorted(set(hr[s])) == [0, 6, 12, 18], (f, y, n)
        a = np.ma.filled(d['v'][np.where(s)[0][0]:np.where(s)[0][-1] + 1].astype('f8'), np.nan)
        assert a.shape[0] == 612 and not np.isnan(a).any(), (f, y)
        v7 = (3 / 7 * a[:, lev.index(500.)] + 4 / 7 * a[:, lev.index(850.)]).reshape(153, 4, len(lat), len(lon)).mean(1)       # moyenne journaliere
        g = np.array([RegularGridInterpolator((lat[o], lon), c[o])(P) for c in v7])                                             # (153, 1035)
        b, i0, i1 = X.passe_bande_cdo(g, 36.5, 182.5); e = X.ecart_type_glissant(b); ind = np.nanmean(e, axis=1)
        m = mo[s].reshape(153, 4)[:, 0]; j = dy[s].reshape(153, 4)[:, 0]; amj = (m >= 4) & (m <= 6)
        lignes.append((int(y), float(ind[amj].mean()), int(amj.sum()), g.shape[1])); jours += [('%04d-%02d-%02d' % (y, mm, jj), x) for mm, jj, x in zip(m, j, ind)]
        print('%d : AEW AMJ = %.3f m/s (%d jours, %d mailles)' % (y, ind[amj].mean(), amj.sum(), g.shape[1]), flush=True)
r = pd.DataFrame(lignes, columns=['Year', 'AEW', 'jours', 'mailles']).drop_duplicates('Year').sort_values('Year')
sortie = os.environ.get('WAM_ONSET_SORTIE', str(C.ERA5_CSV))
r.to_csv(os.path.join(sortie, 'era5_aew_AMJ.csv'), index=False); pd.DataFrame(jours, columns=['date', 'AEW']).to_csv(os.path.join(sortie, 'era5_aew_jours.csv'), index=False)
print('annees : %d | moyenne %.3f m/s | ET %.3f | min %.3f | max %.3f' % (len(r), r.AEW.mean(), r.AEW.std(ddof=1), r.AEW.min(), r.AEW.max()))
