# Indices ERA5 comparables aux modeles : moyennes mensuelles (toutes heures), grille AFR-44 (0.44 deg), boites des modeles, moyenne non ponderee,
# moyenne AMJ ponderee par le nombre de jours. TEJ, U, V, S a partir du fichier u/v 200-850 ; AEJ et Gt avec la meme convention.
# Usage : python era5_comparable.py [fichier csv de sortie]   (defaut : calcul_final/era5/era5_comparable_AMJ.csv)
import numpy as np, netCDF4 as nc, pandas as pd
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import chemins as C
from scipy.interpolate import RegularGridInterpolator
B = {"tej": (5.0, 12.0, -10.0, 20.0), "sahel": (7.5, 20.0, -10.0, 10.0), "guinee": (0.0, 7.5, -10.0, 10.0), "aej": (8.0, 15.0, -20.0, 20.0), "sahara": (20.0, 25.0, -10.0, 10.0)}
LO44 = -24.64 + 0.44 * np.arange(194); LA44 = -45.76 + 0.44 * np.arange(201); EPS = 1e-6
def ouvrir(f):
    d = nc.Dataset(f); lat = np.asarray(d['latitude'][:], 'f8'); lon = np.asarray(d['longitude'][:], 'f8'); t = d['valid_time']
    dt = nc.num2date(t[:], t.units); return d, lat, lon, np.array([x.year for x in dt]), np.array([x.month for x in dt])
def boite(champ, lat, lon, nom, mode):
    a0, a1, o0, o1 = B[nom]
    if mode == 'modele':      # interpolation bilineaire vers les centres de maille AFR-44 situes dans la boite, moyenne non ponderee
        la = LA44[(LA44 >= a0 - EPS) & (LA44 <= a1 + EPS)]; lo = LO44[(LO44 >= o0 - EPS) & (LO44 <= o1 + EPS)]
        assert la.min() >= lat.min() - 1e-9 and la.max() <= lat.max() + 1e-9 and lo.min() >= lon.min() - 1e-9 and lo.max() <= lon.max() + 1e-9, nom
        o = np.argsort(lat); P = np.array(np.meshgrid(la, lo, indexing='ij')).reshape(2, -1).T
        return np.array([RegularGridInterpolator((lat[o], lon), c[o])(P).mean() for c in champ])
    m = (lat[:, None] >= a0) & (lat[:, None] <= a1) & (lon[None, :] >= o0) & (lon[None, :] <= o1)   # grille ERA5 native
    w = (np.cos(np.deg2rad(lat))[:, None] * np.ones(len(lon))[None, :]) if mode == 'cos' else np.ones(m.shape)
    return (champ * (m * w)).sum((1, 2)) / (m * w).sum()
def amj(s, yr, mo):
    j = {4: 30, 5: 31, 6: 30}; return np.array([sum(s[(yr == y) & (mo == k)][0] * j[k] for k in (4, 5, 6)) / 91 for y in range(1989, 2006)])
def tout(mode):
    r = {}
    d, lat, lon, yr, mo = ouvrir(C.ERA5_UV_MENSUEL); lev = [float(x) for x in d['pressure_level'][:]]
    g = lambda v, p, b: amj(boite(np.ma.filled(d[v][:, lev.index(p)].astype('f8'), np.nan), lat, lon, b, mode), yr, mo)
    r['TEJ'] = g('u', 200., 'tej'); r['WAM_u'] = g('u', 850., 'sahel') - g('u', 850., 'guinee'); r['WAM_v'] = g('v', 850., 'sahel') - g('v', 850., 'guinee')
    r['Shear'] = (g('u', 200., 'sahel') - g('u', 200., 'guinee')) - r['WAM_u']
    d, lat, lon, yr, mo = ouvrir(C.ERA5_U_MENSUEL); lev = [float(x) for x in d['pressure_level'][:]]
    g = lambda p, b: amj(boite(np.ma.filled(d['u'][:, lev.index(p)].astype('f8'), np.nan), lat, lon, b, mode), yr, mo)
    r['AEJ'] = 0.714 * g(500., 'aej') + 0.286 * g(850., 'aej'); r['u850_bis'] = g(850., 'sahel') - g(850., 'guinee')
    d, lat, lon, yr, mo = ouvrir(C.ERA5_T_MENSUEL); lev = [float(x) for x in d['pressure_level'][:]]
    t85 = amj(boite(np.ma.filled(d['t'][:, lev.index(850.)].astype('f8'), np.nan), lat, lon, 'sahara', mode), yr, mo) - amj(boite(np.ma.filled(d['t'][:, lev.index(850.)].astype('f8'), np.nan), lat, lon, 'guinee', mode), yr, mo)
    d, lat, lon, yr, mo = ouvrir(C.ERA5_T2M_MENSUEL)
    t2 = amj(boite(np.ma.filled(d['t2m'][:].astype('f8'), np.nan), lat, lon, 'sahara', mode), yr, mo) - amj(boite(np.ma.filled(d['t2m'][:].astype('f8'), np.nan), lat, lon, 'guinee', mode), yr, mo)
    r['GradT'] = 0.5 * t85 + 0.5 * t2
    return r
if __name__ == '__main__':
    R = {m: tout(m) for m in ('modele', 'natif', 'cos')}
    FE = ['TEJ', 'AEJ', 'WAM_u', 'WAM_v', 'Shear', 'GradT']
    print('controle interne : U du fichier u/v = U du fichier u ? ecart max %.4f m/s' % np.abs(R['modele']['WAM_u'] - R['modele']['u850_bis']).max())
    print('%-6s | %-24s | %-30s' % ('indice', 'moyenne AMJ (ET)', 'sensibilite a la grille'))
    for f in FE:
        n = R['modele'][f]; print('%-6s | %7.2f (ET %.2f)        | natif %+.3f  cos %+.3f' % (f, n.mean(), n.std(ddof=1), R['natif'][f].mean() - n.mean(), R['cos'][f].mean() - n.mean()))
    sortie = sys.argv[1] if len(sys.argv) > 1 else C.ERA5_CSV / 'era5_comparable_AMJ.csv'
    pd.DataFrame({'Year': range(1989, 2006), **{f: R['modele'][f] for f in FE}}).to_csv(sortie, index=False); print('ecrit :', sortie)
