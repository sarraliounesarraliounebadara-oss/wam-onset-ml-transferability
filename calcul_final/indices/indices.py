# Indices journaliers calcules a partir des moyennes de boites
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from charger import lire_var, run5, VARS
NOMS = {'TEJ': 'TEJ', 'U': 'WAM_u', 'V': 'WAM_v', 'S': 'Shear', 'AEJ': 'AEJ', 'Gt': 'GradT'}   # nom article -> nom dans tables/*.nc
def formules(v):
    """Indices avant moyenne glissante, a partir des moyennes de boites v[variable][boite]. Un indice est omis si une variable manque."""
    r = {}
    if 'ua200' in v: r['TEJ'] = v['ua200']['tej']
    if 'ua850' in v: r['U'] = v['ua850']['sahel'] - v['ua850']['guinee']
    if 'va850' in v: r['V'] = v['va850']['sahel'] - v['va850']['guinee']
    if 'ua200' in v and 'ua850' in v: r['S'] = (v['ua200']['sahel'] - v['ua200']['guinee']) - r['U']
    if 'ua500' in v and 'ua850' in v: r['AEJ'] = 0.714 * v['ua500']['aej'] + 0.286 * v['ua850']['aej']
    if 'ta850' in v and 'tas' in v: r['Gt'] = 0.5 * (v['ta850']['sahara'] - v['ta850']['guinee']) + 0.5 * (v['tas']['sahara'] - v['tas']['guinee'])
    return r
def brut(modele, exp):
    """Series journalieres avant moyenne glissante. Renvoie dates, dict(indice -> array), dict(variable -> boites).
    Les variables incompletes sont alignees sur l'axe de dates le plus long (NaN la ou le fichier manque)."""
    lus = {}
    for var in VARS:
        d, cols, _ = lire_var(modele, exp, var)
        if d: lus[var] = (d, cols)
    dates = max((d for d, _ in lus.values()), key=len)
    pos = {x: i for i, x in enumerate(dates)}
    v = {}
    for var, (d, cols) in lus.items():
        if d == dates: v[var] = cols; continue
        assert all(x in pos for x in d), (modele, exp, var)
        ii = np.array([pos[x] for x in d]); v[var] = {}
        for k, a in cols.items():
            b = np.full(len(dates), np.nan); b[ii] = a; v[var][k] = b
    return dates, formules(v), v
def segments(dates):
    """Indices de debut/fin des blocs d'annees consecutives ; le 29 fevrier est retire (del29feb du traitement d'origine)."""
    garde = np.array([not d.endswith('-02-29') for d in dates]); idx = np.where(garde)[0]
    an = np.array([int(dates[i][:4]) for i in idx]); coupe = [0] + [k for k in range(1, len(idx)) if an[k] - an[k - 1] > 1] + [len(idx)]
    return [idx[a:b] for a, b in zip(coupe[:-1], coupe[1:])]
def lisse(dates, x):
    y = np.full(len(x), np.nan)
    for s in segments(dates): y[s] = run5(x[s])
    return y
def saison(dates, y, annee, m0=4, m1=6):
    sel = np.array([d[:4] == str(annee) and m0 <= int(d[5:7]) <= m1 for d in dates]); return y[sel]
