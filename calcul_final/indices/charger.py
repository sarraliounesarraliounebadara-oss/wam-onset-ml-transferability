# Lecture des tableaux de moyennes de boites (sorties de extraire_indices_cordex.py)
import glob, numpy as np
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import chemins as C
RACINES = [str(p) for p in C.RACINES_INDICES]      # voir chemins.py (defaut : /mnt/disque2)
VARS = ('ua200', 'ua500', 'ua850', 'va500', 'va850', 'ta850', 'tas', 'pr')
def lire_var(modele, exp, var):
    """Renvoie (dates[str], {boite: array}, infos) pour tous les fichiers d'une variable, tries par date."""
    # si plusieurs racines sont donnees, on prend pour chaque (modele, experience, variable) celle qui contient le plus de fichiers ; a egalite, la premiere
    cand = [sorted(glob.glob('%s/indices_cordex/%s/%s/%s/*.csv' % (r, modele, exp, var)), key=os.path.basename) for r in RACINES]
    fich = max(cand, key=len)
    dates, cols, infos, noms = [], None, [], None
    for f in fich:
        ent = {}; lignes = []
        with open(f) as h:
            for l in h:
                if l.startswith('#'):
                    k, _, v = l[2:].partition(' '); ent[k] = v.strip()
                else:
                    lignes.append(l.rstrip('\n'))
        noms_f = lignes[0].split(',')[1:]
        if noms is None: noms = noms_f; cols = {k: [] for k in noms}
        assert noms_f == noms, f
        d = [l.split(',')[0] for l in lignes[1:] if l]
        a = np.array([[float(x) for x in l.split(',')[1:]] for l in lignes[1:] if l])
        for j, k in enumerate(noms): cols[k].append(a[:, j])
        dates += d
        infos.append(dict(fichier=os.path.basename(f), jours=len(d), debut=d[0], fin=d[-1], defauts=ent.get('defauts', '?'),
                          calendrier=ent.get('calendrier', '?'), unites=ent.get('variable', '?'), script=ent.get('script', '?')))
    if cols is None: return [], {}, []
    return dates, {k: np.concatenate(v) for k, v in cols.items()}, infos
def run5(x):
    y = np.full(len(x), np.nan); y[2:-2] = np.convolve(x, np.ones(5) / 5, 'valid'); return y
