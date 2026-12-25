# Tableau S13 : indice AEW d'ERA5 avec le v700 interpole (3/7 v500 + 4/7 v850), a 00 UTC (h00) et en moyenne journaliere des quatre heures (h4),
# meme grille (AFR-44), meme filtre 2-10 jours, meme ecart-type glissant 11 jours par maille, meme boite 5-15N 10W-10E.
# Usage : python aew_niveaux.py fichiers .nc (vent meridien ERA5 toutes les six heures). Ecrit aew_reconstruit.csv dans le dossier courant.
import importlib.util, numpy as np, netCDF4 as nc, pandas as pd
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import chemins as C
from scipy.interpolate import RegularGridInterpolator
spec = importlib.util.spec_from_file_location('X', str(C.INDICES / 'extraire_indices_cordex.py')); X = importlib.util.module_from_spec(spec); spec.loader.exec_module(X)
LO44 = -24.64 + 0.44 * np.arange(194); LA44 = -45.76 + 0.44 * np.arange(201); EPS = 1e-6
la = LA44[(LA44 >= 5 - EPS) & (LA44 <= 15 + EPS)]; lo = LO44[(LO44 >= -10 - EPS) & (LO44 <= 10 + EPS)]; P = np.array(np.meshgrid(la, lo, indexing='ij')).reshape(2, -1).T
out = {}
for f in sys.argv[1:]:
    d = nc.Dataset(f); lev = [float(x) for x in d['pressure_level'][:]]; lat = np.asarray(d['latitude'][:], 'f8'); lon = np.asarray(d['longitude'][:], 'f8'); o = np.argsort(lat)
    t = d['valid_time']; dt = nc.num2date(t[:], t.units); yr = np.array([x.year for x in dt]); mo = np.array([x.month for x in dt]); hr = np.array([x.hour for x in dt])
    for y in sorted(set(yr)):
        res = {}
        for nom, heures in (('h00', [0]), ('h4', [0, 6, 12, 18])):
            s = np.where((yr == y) & (mo >= 3) & (mo <= 7) & np.isin(hr, heures))[0]; assert len(s) == 153 * len(heures), (f, y, len(s))
            a = np.ma.filled(d['v'][s[0]:s[-1] + 1].astype('f8'), np.nan); sel = np.isin(hr[s[0]:s[-1] + 1], heures) & (mo[s[0]:s[-1] + 1] >= 3) & (mo[s[0]:s[-1] + 1] <= 7); a = a[sel]
            v7 = (3 / 7 * a[:, lev.index(500.)] + 4 / 7 * a[:, lev.index(850.)]).reshape(153, len(heures), len(lat), len(lon)).mean(1)
            g = np.array([RegularGridInterpolator((lat[o], lon), c[o])(P) for c in v7]); b, i0, i1 = X.passe_bande_cdo(g, 36.5, 182.5); ind = np.nanmean(X.ecart_type_glissant(b), axis=1)
            m = mo[s].reshape(153, len(heures))[:, 0]; res[nom] = float(ind[(m >= 4) & (m <= 6)].mean())
        out[int(y)] = res; print(y, res, flush=True)
r = pd.DataFrame(out).T.sort_index(); r.index.name = 'Year'; r.to_csv('aew_reconstruit.csv')
