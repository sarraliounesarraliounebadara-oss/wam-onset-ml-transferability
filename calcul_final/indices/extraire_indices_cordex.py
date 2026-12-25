#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extraire_indices_cordex.py  -  IJOC 5405087

Traite les fichiers CORDEX journaliers UN PAR UN :
  1. telecharge le fichier (reprise automatique si la connexion coupe) ;
  2. verifie son axe du temps (jours consecutifs, sans doublon, dates du nom) ;
  3. calcule les moyennes de boite journalieres, avec les dates LUES DANS LE
     FICHIER lui-meme ;
  4. ecrit un petit tableau CSV ;
  5. supprime le fichier NetCDF.
Il n'y a donc jamais plus d'un gros fichier sur le disque.

Trois sources :
  --source canrcm4 : CanRCM4, telechargement direct depuis le site du CCCma (defaut) ;
  --source esgf    : HIRHAM5, RACMO22T et RCA4, telechargement direct depuis ESGF.
                     AUCUN COMPTE NI CONNEXION n'est necessaire : le script interroge
                     l'index ESGF, puis telecharge chaque fichier en HTTP et controle
                     sa taille et son empreinte (checksum) ;
  --source local   : traite les fichiers .nc deja presents dans --dossier.

Exemples
  # essai : un seul fichier, pour verifier que tout marche
  python3 extraire_indices_cordex.py --test

  # futur de CanRCM4 (RCP4.5 et RCP8.5, 2036-2065 et 2071-2100, 8 variables)
  python3 extraire_indices_cordex.py --exp rcp45,rcp85

  # historique et evaluation de CanRCM4 (1989-2005)
  python3 extraire_indices_cordex.py --exp historical,evaluation

  # ESGF : d'abord la liste de ce qui serait telecharge, sans rien telecharger
  python3 extraire_indices_cordex.py --source esgf --modeles RACMO22T --exp rcp45 --vars ua200 --lister

  # ESGF : essai sur un fichier, puis le futur d'un modele
  python3 extraire_indices_cordex.py --source esgf --modeles RACMO22T --test
  python3 extraire_indices_cordex.py --source esgf --modeles RACMO22T --exp rcp45,rcp85

  # fichiers ESGF deja telecharges dans un dossier (supprimes apres traitement)
  # Les fichiers modifies depuis moins de 10 minutes sont laisses de cote (ils
  # sont peut-etre encore en cours de telechargement) ; un fichier dont l'axe du
  # temps presente un defaut n'est jamais supprime.
  python3 extraire_indices_cordex.py --source local --dossier /mnt/disque2/esgf --supprimer

  # etat d'avancement
  python3 extraire_indices_cordex.py --bilan

  # vents meridiens AVEC conservation du champ regional (pour l'indice AEW) :
  # le tableau CSV est ecrit comme d'habitude, et un extrait regional (-5..25N,
  # 25W..25E) est garde dans /mnt/disque2/extraits_cordex. Les fichiers va500
  # et va850 deja traites SANS extrait sont retelecharges ; rien d'autre.
  python3 extraire_indices_cordex.py --source esgf --modeles HIRHAM5 --exp rcp45 \
          --vars va500,va850 --extraits va500,va850

  # indice AEW calcule a partir des extraits deja sur le disque (aucun
  # telechargement) : v700 = 3/7 va500 + 4/7 va850 en chaque maille, filtre
  # passe-bande 2-10 jours (equivalent de cdo bandpass,36.5,182.5), ecart-type
  # glissant sur 11 jours (cdo runstd,11), puis moyenne de boite.
  python3 extraire_indices_cordex.py --aew

  # --attendre : si un autre lancement de la meme source tourne deja, attendre
  # qu'il ait fini au lieu de s'arreter.

Le script peut etre relance autant de fois que necessaire : il saute ce qui
est deja fait. Sorties dans --sortie (defaut /mnt/disque2/indices_cordex).
Besoin : python3, numpy, netCDF4.
"""
import argparse
import atexit
import csv
import glob
import hashlib
import json
import os
import re
import socket
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

try:
    import netCDF4 as nc
except ImportError:
    sys.exit("Il manque le module netCDF4 :  pip install netCDF4")

VERSION = "1.4 (2026-12-23)"

# ---------------------------------------------------------------------------
# Boites : (lat_sud, lat_nord, lon_ouest, lon_est). Une maille est retenue si
# son CENTRE est dans la boite ; la moyenne est simple (non ponderee). Ces
# definitions reproduisent les indices de l'article a 1e-6 pres (controle fait
# sur HIRHAM5 et RACMO22T).
# ---------------------------------------------------------------------------
BOITES = {
    "tej": (5.0, 12.0, -10.0, 20.0),        # ua200 -> TEJ
    "sahel": (7.5, 20.0, -10.0, 10.0),      # ua200, ua850, va850, pr
    "guinee": (0.0, 7.5, -10.0, 10.0),      # ua200, ua850, va850, pr, ta850, tas
    "aej": (8.0, 15.0, -20.0, 20.0),        # ua500, ua850 -> AEJ
    "sahara": (20.0, 25.0, -10.0, 10.0),    # ta850, tas -> Gt
    # boites candidates pour l'indice AEW (va500, va850), a departager ensuite
    "c05_15_20W20E": (5.0, 15.0, -20.0, 20.0),
    "c05_15_10W10E": (5.0, 15.0, -10.0, 10.0),
    "c05_15_25W25E": (5.0, 15.0, -25.0, 25.0),
    "c08_15_10W10E": (8.0, 15.0, -10.0, 10.0),
    "c05_12_20W20E": (5.0, 12.0, -20.0, 20.0),
    "c10_20_10W10E": (10.0, 20.0, -10.0, 10.0),
    "c00_20_10W10E": (0.0, 20.0, -10.0, 10.0),
    "c05_20_20W20E": (5.0, 20.0, -20.0, 20.0),
    "c00_25_25W25E": (0.0, 25.0, -25.0, 25.0),
}
# Domaine traite a l'origine : sellonlatbox,-25,25,-5,25
DOMAINE = (-5.0, 25.0, -25.0, 25.0)
EPS = 1e-3

VARIABLES = ["ua200", "ua500", "ua850", "va500", "va850", "ta850", "tas", "pr"]
# Indice AEW : boites calculees (la premiere est celle de l'indice d'origine)
BOITES_AEW = ["c05_15_10W10E", "c05_15_20W20E", "c05_15_25W25E", "c08_15_10W10E", "c05_12_20W20E",
              "c10_20_10W10E", "c00_20_10W10E", "c05_20_20W20E", "sahel", "guinee", "tej", "aej"]
POIDS_500 = (850.0 - 700.0) / (850.0 - 500.0)      # v700 = POIDS_500 * va500 + (1 - POIDS_500) * va850
BANDE_JOURS = (36.5, 182.5)                        # cycles par an : periodes de 10 a 2 jours
BANDE_ANS = (0.1, 0.5)                             # cycles par an : periodes de 10 a 2 ans (colonnes de controle)
FENETRE = 11                                       # jours, ecart-type glissant
DOSSIER_EXTRAITS = None                            # fixe dans main()
# Fichiers de lancement, ecrits par --installer
LANCEURS = {
    "lancer_suite.sh": '#!/bin/bash\n# IJOC 5405087 - suite des telechargements avec le script 1.4\n# A lancer UNE SEULE FOIS, depuis le dossier qui contient extraire_indices_cordex.py :\n#   nohup bash lancer_suite.sh > suivi_suite.log 2>&1 &\n# 1. pilote AEW : va500 et va850 de HIRHAM5 RCP4.5 2071-2100, avec extraits regionaux, puis calcul de l\'indice ;\n# 2. tout le reste SAUF les vents meridiens (futur de RCA4, passe des quatre modeles).\n# Les vents meridiens des autres simulations sont telecharges ensuite par lancer_va.sh.\ncd "$(dirname "$0")"\nP="python3 extraire_indices_cordex.py"\nSANS_VA="ua200,ua500,ua850,ta850,tas,pr"\nTOUT="rcp45,rcp85,evaluation,historical"\ngrep -q \'^VERSION = "1.4\' extraire_indices_cordex.py || { echo "ARRET : le script du dossier n\'est pas la version 1.4"; exit 1; }\n\necho "=== Volume des vents meridiens (va500, va850) a telecharger par lancer_va.sh ==="\n$P --source esgf --modeles HIRHAM5,RACMO22T,RCA4 --exp $TOUT --vars va500,va850 --lister | grep "volume total"\necho "    CanRCM4 : environ 18 Go en plus"\n\n(   # chaine ESGF\n    echo "=== PILOTE AEW : HIRHAM5 RCP4.5 2071-2100 ==="\n    for essai in 1 2; do\n        $P --source esgf --attendre --modeles HIRHAM5 --exp rcp45 --vars va500,va850 --periodes 2071-2100 --extraits va500,va850\n    done\n    $P --aew\n    echo "=== PILOTE AEW TERMINE : envoyer le fichier indices_cordex/aew/HIRHAM5_rcp45.csv ==="\n    for essai in 1 2; do\n        $P --source esgf --attendre --modeles RACMO22T,HIRHAM5,RCA4 --exp $TOUT --vars $SANS_VA\n    done\n    echo "=== ESGF HORS VENTS MERIDIENS TERMINE ==="\n) &\n(   # chaine CanRCM4\n    for essai in 1 2; do\n        $P --attendre --exp $TOUT --vars $SANS_VA\n    done\n    echo "=== CANRCM4 HORS VENTS MERIDIENS TERMINE ==="\n) &\nwait\necho "=== SUITE TERMINEE ==="\n$P --bilan\n',
    "lancer_va.sh": '#!/bin/bash\n# IJOC 5405087 - vents meridiens va500 et va850 des quatre modeles, avec extraits regionaux, puis indice AEW\n# A lancer UNE SEULE FOIS, apres validation du pilote :\n#   nohup bash lancer_va.sh > suivi_va.log 2>&1 &\n# Peut etre lance pendant que lancer_suite.sh tourne encore : chaque partie attend son tour.\ncd "$(dirname "$0")"\nP="python3 extraire_indices_cordex.py"\nTOUT="rcp45,rcp85,evaluation,historical"\ngrep -q \'^VERSION = "1.4\' extraire_indices_cordex.py || { echo "ARRET : le script du dossier n\'est pas la version 1.4"; exit 1; }\n(\n    for essai in 1 2; do\n        $P --source esgf --attendre --modeles HIRHAM5,RACMO22T,RCA4 --exp $TOUT --vars va500,va850 --extraits va500,va850\n    done\n    echo "=== VENTS MERIDIENS ESGF TERMINES ==="\n) &\n(\n    for essai in 1 2; do\n        $P --attendre --exp $TOUT --vars va500,va850 --extraits va500,va850\n    done\n    echo "=== VENTS MERIDIENS CANRCM4 TERMINES ==="\n) &\nwait\n$P --aew\necho "=== VENTS MERIDIENS ET INDICE AEW TERMINES ==="\n$P --bilan\n',
}
PERIODES_FUTUR = [(2036, 2065), (2071, 2100)]
PERIODES_PASSE = [(1989, 2005)]

MODELES = {"CCCma-CanRCM4": "CANRCM4", "DMI-HIRHAM5": "HIRHAM5",
           "KNMI-RACMO22T": "RACMO22T", "SMHI-RCA4": "RCA4"}

BASE_CANRCM4 = "https://climate-modelling.canada.ca/climatemodeldata/canrcm/CanRCM4/"
DOSSIERS_CANRCM4 = {
    "rcp45": "AFR-44_CCCma-CanESM2_rcp45",
    "rcp85": "AFR-44_CCCma-CanESM2_rcp85",
    "historical": "AFR-44_CCCma-CanESM2_historical",
    "evaluation": "AFR-44_ECMWF-ERAINT_evaluation",
}
# ESGF : noeuds d'index essayes dans l'ordre, et simulations de l'article
INDEX_ESGF = ["esgf-node.ipsl.upmc.fr", "esgf-data.dkrz.de", "esg-dn1.nsc.liu.se", "esgf.ceda.ac.uk"]
SIMULATIONS = {
    "HIRHAM5": {"rcm_name": "HIRHAM5", "gcm": "ICHEC-EC-EARTH", "ens": "r3i1p1", "version": "v2"},
    "RACMO22T": {"rcm_name": "RACMO22T", "gcm": "ICHEC-EC-EARTH", "ens": "r1i1p1", "version": "v1"},
    "RCA4": {"rcm_name": "RCA4", "gcm": "CNRM-CERFACS-CNRM-CM5", "ens": "r1i1p1", "version": "v1"},
    "CANRCM4": {"rcm_name": "CanRCM4", "gcm": "CCCma-CanESM2", "ens": "r1i1p1", "version": "r2"},
}
NOM = re.compile(r"^(?P<var>[A-Za-z0-9]+)_AFR-44_(?P<gcm>[^_]+)_(?P<exp>[^_]+)_(?P<ens>r\d+i\d+p\d+)_"
                 r"(?P<rcm>[^_]+)_(?P<ver>[^_]+)_day_(?P<d0>\d{8})-(?P<d1>\d{8})(?P<copie>_\d+)?\.nc$")
AGENT = {"User-Agent": "Mozilla/5.0 (extraire_indices_cordex; recherche universitaire)"}


def dire(*a):
    print(time.strftime("%H:%M:%S"), *a)
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Telechargement
# ---------------------------------------------------------------------------
CONTEXTE_SSL = None      # remplace par un contexte sans verification avec --ssl-souple


def ouvrir(url, depuis=0, delai=90):
    entetes = dict(AGENT)
    if depuis:
        entetes["Range"] = "bytes=%d-" % depuis
    requete = urllib.request.Request(url, headers=entetes)
    if CONTEXTE_SSL is not None and url.lower().startswith("https"):
        return urllib.request.urlopen(requete, timeout=delai, context=CONTEXTE_SSL)
    return urllib.request.urlopen(requete, timeout=delai)


def empreinte(chemin, algo):
    h = hashlib.new(algo.lower().replace("-", ""))
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 22), b""):
            h.update(bloc)
    return h.hexdigest()


def chercher_esgf(noeuds, modele, exp, var):
    """Interroge l'index ESGF (sans connexion). Renvoie {nom: [repliques]}."""
    sim = SIMULATIONS[modele]
    base = {"type": "File", "project": "CORDEX", "domain": "AFR-44", "time_frequency": "day", "variable": var,
            "rcm_name": sim["rcm_name"], "experiment": exp, "latest": "true", "limit": "1000",
            "format": "application/solr+json",
            "driving_model": "ECMWF-ERAINT" if exp == "evaluation" else sim["gcm"]}
    membre = "r1i1p1" if exp == "evaluation" else sim["ens"]
    for noeud in noeuds:
        racine = (noeud if noeud.startswith("http") else "https://" + noeud).rstrip("/")
        for variante in ({"ensemble": membre, "distrib": "true"}, {"ensemble": membre, "distrib": "false"},
                         {"distrib": "true"}):
            q = dict(base)
            q.update(variante)
            adresse = racine + "/esg-search/search?" + urllib.parse.urlencode(q)
            try:
                with ouvrir(adresse, delai=120) as r:
                    docs = json.loads(r.read().decode("utf-8", "replace")).get("response", {}).get("docs", [])
            except Exception as e:
                dire("   index %s : pas de reponse (%s)" % (noeud, e))
                break                                   # noeud suivant
            fichiers = {}
            for d in docs:
                titre = str(d.get("title", ""))
                m = NOM.match(titre)
                if not m or m.group("var") != var or m.group("ens") != membre:
                    continue
                for u in d.get("url", []):
                    morceaux = str(u).split("|")
                    if morceaux[-1] == "HTTPServer":
                        somme = d.get("checksum") or [""]
                        genre = d.get("checksum_type") or [""]
                        fichiers.setdefault(titre, []).append({
                            "url": morceaux[0], "taille": int(d.get("size") or 0), "noeud": str(d.get("data_node", "?")),
                            "somme": str(somme[0] if isinstance(somme, list) else somme).lower(),
                            "type": str(genre[0] if isinstance(genre, list) else genre)})
            if fichiers:
                versions = sorted(set(NOM.match(t).group("ver") for t in fichiers))
                if len(versions) > 1:
                    garde = sim["version"] if sim["version"] in versions else versions[-1]
                    dire("   plusieurs versions %s : on garde %s" % (versions, garde))
                    fichiers = {t: r for t, r in fichiers.items() if NOM.match(t).group("ver") == garde}
                return noeud, fichiers
    return None, {}


def lister(url_index):
    """Liens .nc de la page d'index -> {nom du fichier: adresse complete}."""
    with ouvrir(url_index) as r:
        page = r.read().decode("utf-8", "replace")
    liens = {}
    for h in re.findall(r"""href\s*=\s*["']([^"']+\.nc)["']""", page, flags=re.I):
        adresse = urllib.parse.urljoin(url_index, h)
        liens[os.path.basename(urllib.parse.urlparse(adresse).path)] = adresse
    if not liens:  # la page donne les noms sans lien exploitable : meme dossier
        for nom in set(re.findall(r"[A-Za-z0-9]+_AFR-44_[A-Za-z0-9_.-]+?_day_\d{8}-\d{8}\.nc", page)):
            liens[nom] = urllib.parse.urljoin(url_index, nom)
    return liens


def telecharger(url, destination, essais=40):
    """Telecharge avec reprise. Renvoie True si le fichier est complet."""
    partiel = destination + ".part"
    for essai in range(1, essais + 1):
        deja = os.path.getsize(partiel) if os.path.exists(partiel) else 0
        try:
            r = ouvrir(url, deja)
        except urllib.error.HTTPError as e:
            if e.code == 416 and deja:      # plus rien a lire : fichier complet
                os.replace(partiel, destination)
                return True
            dire("   erreur HTTP %s (essai %d)" % (e.code, essai))
            if e.code in (403, 404):
                return False
            time.sleep(min(60, 5 * essai))
            continue
        except (urllib.error.URLError, socket.timeout, ConnectionError, OSError) as e:
            dire("   connexion impossible (%s), essai %d" % (e, essai))
            time.sleep(min(60, 5 * essai))
            continue
        try:
            reprise = deja and getattr(r, "status", 200) == 206
            if deja and not reprise:
                deja = 0                    # le serveur renvoie tout depuis le debut
            longueur = r.headers.get("Content-Length")
            total = deja + int(longueur) if longueur else None
            t0, recu, dernier = time.time(), 0, time.time()
            with open(partiel, "ab" if reprise else "wb") as f:
                while True:
                    bloc = r.read(1 << 20)
                    if not bloc:
                        break
                    f.write(bloc)
                    recu += len(bloc)
                    if time.time() - dernier > 30:
                        dernier = time.time()
                        fait = deja + recu
                        dire("   %.0f Mo%s  (%.0f ko/s)" % (fait / 1e6, " / %.0f Mo" % (total / 1e6) if total else "",
                                                           recu / 1e3 / max(1e-6, time.time() - t0)))
            r.close()
        except (urllib.error.URLError, socket.timeout, ConnectionError, OSError) as e:
            dire("   coupure pendant le telechargement (%s) : reprise" % e)
            time.sleep(min(60, 5 * essai))
            continue
        if not os.path.exists(partiel):
            dire("   le fichier partiel a disparu (un autre lancement tourne-t-il ?) : nouvel essai")
            continue
        taille = os.path.getsize(partiel)
        if total is not None and taille < total:
            dire("   fichier incomplet (%.0f / %.0f Mo) : reprise" % (taille / 1e6, total / 1e6))
            continue
        os.replace(partiel, destination)
        return True
    return False


# ---------------------------------------------------------------------------
# Lecture et calcul
# ---------------------------------------------------------------------------
def jours_attendus(d0, d1, calendrier):
    import cftime
    cal = calendrier or "standard"
    a = cftime.datetime(int(d0[:4]), int(d0[4:6]), int(d0[6:]), calendar=cal)
    b = cftime.datetime(int(d1[:4]), int(d1[4:6]), int(d1[6:]), calendar=cal)
    return (b - a).days + 1


def coordonnees(d, var):
    """Latitudes et longitudes 2D des centres de maille."""
    v = d.variables[var]
    dy, dx = v.dimensions[-2], v.dimensions[-1]
    lat = lon = None
    if "lat" in d.variables and "lon" in d.variables and d.variables["lat"].ndim == 2:
        lat = np.array(d.variables["lat"][:], dtype="f8")
        lon = np.array(d.variables["lon"][:], dtype="f8")
    else:
        y = np.array(d.variables[dy][:], dtype="f8")
        x = np.array(d.variables[dx][:], dtype="f8")
        if "rotated_pole" in d.variables:
            pole = float(getattr(d.variables["rotated_pole"], "grid_north_pole_latitude", 90.0))
            if abs(pole - 90.0) > 1e-6:
                raise RuntimeError("grille reellement tournee et pas de lat/lon 2D")
        lon, lat = np.meshgrid(x, y)
    lon = (lon + 180.0) % 360.0 - 180.0
    return lat, lon


def traiter(chemin, sortie, extraits=(), nom_ref=None):
    """Calcule les moyennes de boite d'un fichier. Renvoie un dict de compte rendu."""
    base = nom_ref or os.path.basename(chemin)
    m = NOM.match(base)
    if not m:
        return {"fichier": base, "etat": "NOM_INATTENDU"}
    var = m.group("var")
    d = nc.Dataset(chemin)
    try:
        if var not in d.variables:
            return {"fichier": base, "etat": "VARIABLE_ABSENTE"}
        v = d.variables[var]
        t = d.variables["time"]
        cal = getattr(t, "calendar", "standard")
        tt = nc.num2date(t[:], t.units, cal)
        dates = ["%04d-%02d-%02d" % (x.year, x.month, x.day) for x in tt]
        n = len(dates)
        brut = np.array(t[:], dtype="f8")
        pas = np.diff(brut) * (1.0 if t.units.lower().startswith("day") else
                               1.0 / 24.0 if t.units.lower().startswith("hour") else np.nan)
        attendu = jours_attendus(m.group("d0"), m.group("d1"), cal)
        defauts = []
        if len(set(dates)) != n:
            defauts.append("DOUBLONS")
        if n > 1 and not np.allclose(pas, 1.0, atol=1e-3):
            defauts.append("JOURS_NON_CONSECUTIFS")
        if dates[0].replace("-", "") != m.group("d0") or dates[-1].replace("-", "") != m.group("d1"):
            defauts.append("DATES_DIFFERENTES_DU_NOM")
        if n != attendu:
            defauts.append("NOMBRE_DE_JOURS_%d_AU_LIEU_DE_%d" % (n, attendu))

        lat, lon = coordonnees(d, var)
        s, no, o, e = DOMAINE
        dans = (lat >= s - 0.5) & (lat <= no + 0.5) & (lon >= o - 0.5) & (lon <= e + 0.5)
        lignes = np.where(dans.any(axis=1))[0]
        cols = np.where(dans.any(axis=0))[0]
        y0, y1, x0, x1 = lignes[0], lignes[-1] + 1, cols[0], cols[-1] + 1
        champ = v[:, y0:y1, x0:x1] if v.ndim == 3 else v[:, 0, y0:y1, x0:x1]
        champ = np.ma.filled(np.ma.masked_greater(np.ma.array(champ, dtype="f8"), 1e19), np.nan)
        la, lo = lat[y0:y1, x0:x1], lon[y0:y1, x0:x1]
        domaine = (la >= s - EPS) & (la <= no + EPS) & (lo >= o - EPS) & (lo <= e + EPS)

        colonnes, mailles, manquants = {}, {}, 0
        for nom, (a0, a1, o0, o1) in BOITES.items():
            masque = domaine & (la >= a0 - EPS) & (la <= a1 + EPS) & (lo >= o0 - EPS) & (lo <= o1 + EPS)
            x = champ[:, masque]
            manquants += int(np.isnan(x).sum())
            mailles[nom] = int(masque.sum())
            with np.errstate(invalid="ignore"):
                colonnes[nom] = np.nanmean(x, axis=1) if x.shape[1] else np.full(n, np.nan)

        attr = {a: str(d.getncattr(a)) for a in ("model_id", "driving_model_id", "driving_model_ensemble_member",
                                                  "experiment_id", "rcm_version_id") if a in d.ncattrs()}
        modele = MODELES.get(attr.get("model_id", m.group("rcm")), m.group("rcm"))
        exp = attr.get("experiment_id", m.group("exp"))
        dossier = os.path.join(sortie, modele, exp, var)
        os.makedirs(dossier, exist_ok=True)
        propre = re.sub(r"_\d+\.nc$", ".nc", base)
        cible = os.path.join(dossier, propre[:-3] + ".csv")
        with open(cible + ".tmp", "w", newline="") as f:
            f.write("# script %s\n# fichier %s\n# variable %s unites %s\n# calendrier %s\n" %
                    (VERSION, base, var, getattr(v, "units", "?"), cal))
            f.write("# attributs %s\n# defauts %s\n# mailles %s\n" % (attr, ";".join(defauts) or "aucun", mailles))
            w = csv.writer(f)
            w.writerow(["date"] + list(BOITES))
            for i in range(n):
                w.writerow([dates[i]] + ["%.8f" % colonnes[k][i] for k in BOITES])
        os.replace(cible + ".tmp", cible)

        if var in extraits:  # champ regional complet, garde sur le disque pour l'indice AEW
            cible_x = chemin_extrait(modele, exp, var, propre)
            os.makedirs(os.path.dirname(cible_x), exist_ok=True)
            prov = cible_x[:-4] + ".tmp.npz"
            np.savez_compressed(prov,
                                data=champ[:, domaine.any(axis=1)][:, :, domaine.any(axis=0)].astype("f4"),
                                lat=la[domaine.any(axis=1)][:, domaine.any(axis=0)].astype("f4"),
                                lon=lo[domaine.any(axis=1)][:, domaine.any(axis=0)].astype("f4"),
                                date=np.array(dates), calendrier=cal, source=base, defauts=";".join(defauts))
            os.replace(prov, cible_x)
        return {"fichier": base, "etat": "OK" if not defauts else "DEFAUT:" + ";".join(defauts), "modele": modele,
                "exp": exp, "var": var, "jours": n, "debut": dates[0], "fin": dates[-1], "calendrier": cal,
                "manquants": manquants, "csv": cible}
    finally:
        d.close()


def chemin_extrait(modele, exp, var, propre):
    return os.path.join(DOSSIER_EXTRAITS, modele, exp, var, propre[:-3] + "_extrait.npz")


def verrou(sortie, source, attendre=False):
    """Empeche deux lancements simultanes de la meme source dans le meme dossier."""
    chemin = os.path.join(sortie, "verrou_%s.pid" % source)
    annonce = 0.0
    while True:
        try:
            fd = os.open(chemin, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            pass
        try:
            autre = int(open(chemin).read().strip())
        except (ValueError, OSError):
            autre = None
        if autre is None:                   # verrou en cours d'ecriture par un autre lancement ?
            try:
                if time.time() - os.path.getmtime(chemin) < 5:
                    time.sleep(1)
                    continue
            except OSError:
                continue
        vivant = False
        if autre and autre != os.getpid():
            try:
                os.kill(autre, 0)
                vivant = True
            except OSError:
                vivant = False
            if vivant and os.path.isdir("/proc"):   # numero de processus reutilise par un autre programme ?
                try:
                    with open("/proc/%d/cmdline" % autre, "rb") as f:
                        vivant = b"extraire_indices_cordex" in f.read()
                except OSError:
                    vivant = False
        if not vivant:                      # verrou laisse par un lancement interrompu
            try:
                os.remove(chemin)
            except OSError:
                pass
            time.sleep(0.2 + (os.getpid() % 10) / 10.0)
            continue
        if not attendre:
            sys.exit("ARRET : un autre lancement (source %s, processus %d) est deja en cours dans %s.\n"
                     "Laissez-le finir, ou arretez-le avec :  kill %d" % (source, autre, sortie, autre))
        if time.time() - annonce > 1800:
            dire("un autre lancement (source %s, processus %d) tourne : j'attends qu'il ait fini" % (source, autre))
            annonce = time.time()
        time.sleep(60)

    def liberer():
        try:
            if int(open(chemin).read().strip()) == os.getpid():
                os.remove(chemin)
        except (ValueError, OSError):
            pass
    atexit.register(liberer)


def journal(sortie, ligne):
    chemin = os.path.join(sortie, "journal.csv")
    champs = ["heure", "fichier", "etat", "modele", "exp", "var", "jours", "debut", "fin", "calendrier",
              "manquants", "taille_Mo", "adresse"]
    nouveau = not os.path.exists(chemin)
    with open(chemin, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=champs, extrasaction="ignore")
        if nouveau:
            w.writeheader()
        ligne = dict(ligne)
        ligne["heure"] = time.strftime("%Y-%m-%d %H:%M:%S")
        w.writerow(ligne)


def deja_fait(sortie, nom, extraits=()):
    """Un fichier est fait si son tableau existe et, quand la variable est dans --extraits, son extrait aussi."""
    m = NOM.match(nom)
    if not m:
        return False
    propre = re.sub(r"_\d+\.nc$", ".nc", nom)[:-3]
    if not glob.glob(os.path.join(sortie, "*", "*", m.group("var"), propre + ".csv")):
        return False
    if m.group("var") in extraits:
        return bool(glob.glob(os.path.join(DOSSIER_EXTRAITS, "*", "*", m.group("var"), propre + "_extrait.npz")))
    return True


def assez_de_place(sortie, mini_go=4.0):
    """Arrete proprement avant que le disque soit plein."""
    libres = []
    for d in (sortie, DOSSIER_EXTRAITS):
        if d and os.path.isdir(d):
            s = os.statvfs(d)
            libres.append(s.f_bavail * s.f_frsize / 1e9)
    if libres and min(libres) < mini_go:
        sys.exit("ARRET : il reste %.1f Go libres sur le disque (minimum %.0f Go). Rien n'est perdu : "
                 "liberez de la place puis relancez la meme commande." % (min(libres), mini_go))


def chevauche(nom, periodes):
    m = NOM.match(nom)
    if not m:
        return False
    a, b = int(m.group("d0")[:4]), int(m.group("d1")[:4])
    return any(a <= p1 and b >= p0 for p0, p1 in periodes)


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
def mode_canrcm4(args, variables, extraits):
    tmp = os.path.join(args.sortie, "tmp")
    os.makedirs(tmp, exist_ok=True)
    faits = 0
    for exp in args.exp.split(","):
        exp = exp.strip()
        if exp not in DOSSIERS_CANRCM4:
            dire("experience inconnue :", exp)
            continue
        periodes = args.periodes or (PERIODES_FUTUR if exp.startswith("rcp") else PERIODES_PASSE)
        for var in variables:
            index = "%s%s/day/atmos/%s/index.shtml" % (args.base_url, DOSSIERS_CANRCM4[exp], var)
            try:
                liens = lister(index)
            except Exception as e:
                dire("impossible de lire", index, ":", e)
                journal(args.sortie, {"fichier": index, "etat": "INDEX_ILLISIBLE"})
                continue
            choisis = sorted(nom for nom in liens if NOM.match(nom) and chevauche(nom, periodes))
            dire("%s %s : %d fichiers a traiter sur %d listes" % (exp, var, len(choisis), len(liens)))
            if not choisis:
                journal(args.sortie, {"fichier": index, "etat": "AUCUN_FICHIER_TROUVE"})
            if args.lister:
                for nom in choisis:
                    print("     %s  %s" % (nom, liens[nom]))
                continue
            for nom in choisis:
                if deja_fait(args.sortie, nom, extraits):
                    dire("   deja fait :", nom)
                    continue
                assez_de_place(args.sortie)
                local = os.path.join(tmp, nom)
                dire("   telechargement :", nom)
                if not telecharger(liens[nom], local):
                    dire("   ECHEC du telechargement :", nom)
                    journal(args.sortie, {"fichier": nom, "etat": "ECHEC_TELECHARGEMENT", "adresse": liens[nom]})
                    continue
                taille = os.path.getsize(local) / 1e6
                try:
                    cr = traiter(local, args.sortie, extraits)
                except Exception as e:
                    cr = {"fichier": nom, "etat": "ERREUR_LECTURE: %s" % e}
                cr.update(taille_Mo="%.1f" % taille, adresse=liens[nom])
                journal(args.sortie, cr)
                dire("   %s  %s  %s jours  %s -> %s" % (cr["etat"], nom, cr.get("jours", "?"), cr.get("debut", "?"),
                                                      cr.get("fin", "?")))
                if not args.garder and (cr["etat"] == "OK" or cr["etat"].startswith("DEFAUT")):
                    os.remove(local)
                faits += 1
                if args.test:
                    dire("essai termine. Tableau ecrit :", cr.get("csv", "-"))
                    return
    dire("termine : %d fichiers traites pendant cette execution" % faits)


def mode_esgf(args, variables, extraits):
    tmp = os.path.join(args.sortie, "tmp")
    os.makedirs(tmp, exist_ok=True)
    noeuds = [n.strip() for n in args.index.split(",") if n.strip()]
    faits, volume = 0, 0.0
    for modele in [x.strip().upper() for x in args.modeles.split(",") if x.strip()]:
        if modele not in SIMULATIONS:
            dire("modele inconnu :", modele)
            continue
        for exp in [x.strip() for x in args.exp.split(",") if x.strip()]:
            periodes = args.periodes or (PERIODES_FUTUR if exp.startswith("rcp") else PERIODES_PASSE)
            for var in variables:
                noeud, fichiers = chercher_esgf(noeuds, modele, exp, var)
                choisis = sorted(n for n in fichiers if chevauche(n, periodes))
                dire("%s %s %s : %d fichiers a traiter (index %s)" % (modele, exp, var, len(choisis), noeud))
                if not choisis:
                    journal(args.sortie, {"fichier": "%s %s %s" % (modele, exp, var), "etat": "AUCUN_FICHIER_TROUVE"})
                    continue
                if args.lister:
                    for nom in choisis:
                        volume += fichiers[nom][0]["taille"] / 1e6
                        print("     %s  %.0f Mo  %s" % (nom, fichiers[nom][0]["taille"] / 1e6,
                                                        ",".join(sorted(set(r["noeud"] for r in fichiers[nom])))))
                    continue
                for nom in choisis:
                    if deja_fait(args.sortie, nom, extraits):
                        dire("   deja fait :", nom)
                        continue
                    assez_de_place(args.sortie)
                    local, bon, source = os.path.join(tmp, nom), False, None
                    for r in fichiers[nom]:
                        dire("   telechargement depuis %s : %s" % (r["noeud"], nom))
                        if not telecharger(r["url"], local, essais=8):
                            continue
                        if r["taille"] and os.path.getsize(local) != r["taille"]:
                            dire("   taille differente de celle de l'index : fichier rejete")
                            os.remove(local)
                            continue
                        if r["somme"] and r["type"]:
                            try:
                                if empreinte(local, r["type"]) != r["somme"]:
                                    dire("   empreinte differente de celle de l'index : fichier rejete")
                                    os.remove(local)
                                    continue
                            except ValueError:
                                pass
                        bon, source = True, r
                        break
                    if not bon:
                        dire("   ECHEC du telechargement :", nom)
                        journal(args.sortie, {"fichier": nom, "etat": "ECHEC_TELECHARGEMENT"})
                        continue
                    taille = os.path.getsize(local) / 1e6
                    try:
                        cr = traiter(local, args.sortie, extraits)
                    except Exception as e:
                        cr = {"fichier": nom, "etat": "ERREUR_LECTURE: %s" % e}
                    cr.update(taille_Mo="%.1f" % taille, adresse=source["url"])
                    journal(args.sortie, cr)
                    dire("   %s  %s  %s jours  %s -> %s" % (cr["etat"], nom, cr.get("jours", "?"), cr.get("debut", "?"),
                                                          cr.get("fin", "?")))
                    if not args.garder and (cr["etat"] == "OK" or cr["etat"].startswith("DEFAUT")):
                        os.remove(local)
                    faits += 1
                    if args.test:
                        dire("essai termine. Tableau ecrit :", cr.get("csv", "-"))
                        return
    if args.lister:
        dire("volume total a telecharger : %.1f Go" % (volume / 1e3))
    else:
        dire("termine : %d fichiers traites pendant cette execution" % faits)


def mode_local(args, variables, extraits):
    fichiers = sorted(glob.glob(os.path.join(args.dossier, "**", "*.nc"), recursive=True))
    dire("%d fichiers .nc trouves dans %s" % (len(fichiers), args.dossier))
    vus = {}
    for chemin in fichiers:
        nom = os.path.basename(chemin)
        m = NOM.match(nom)
        if not m or m.group("var") not in variables:
            continue
        if args.periodes and not chevauche(nom, args.periodes):
            continue
        propre = re.sub(r"_\d+\.nc$", ".nc", nom)
        if propre in vus:
            dire("   copie ignoree :", nom, "(meme fichier que", vus[propre] + ")")
            journal(args.sortie, {"fichier": nom, "etat": "COPIE_IGNOREE"})
            continue
        vus[propre] = nom
        if time.time() - os.path.getmtime(chemin) < 60 * args.attente:
            dire("   fichier encore en cours de telechargement, laisse pour le prochain passage :", nom)
            continue
        if deja_fait(args.sortie, nom, extraits):
            dire("   deja fait :", nom)
        else:
            try:
                cr = traiter(chemin, args.sortie, extraits)
            except Exception as e:
                cr = {"fichier": nom, "etat": "ERREUR_LECTURE: %s" % e}
            cr.update(taille_Mo="%.1f" % (os.path.getsize(chemin) / 1e6), adresse=chemin)
            journal(args.sortie, cr)
            dire("   %s  %s  %s jours" % (cr["etat"], nom, cr.get("jours", "?")))
            if cr["etat"] != "OK":
                dire("   fichier CONSERVE (etat %s) : a verifier" % cr["etat"])
                continue
        if args.supprimer:
            os.remove(chemin)
        if args.test:
            return


def mode_bilan(args):
    tableaux = sorted(glob.glob(os.path.join(args.sortie, "*", "*", "*", "*.csv")))
    compte = {}
    for c in tableaux:
        modele, exp, var = c.split(os.sep)[-4:-1]
        compte.setdefault((modele, exp), {}).setdefault(var, []).append(os.path.basename(c))
    print("Tableaux presents dans", args.sortie, ":", len(tableaux))
    for (modele, exp), parvar in sorted(compte.items()):
        print("  %-9s %-11s " % (modele, exp) + "  ".join("%s:%d" % (v, len(parvar.get(v, []))) for v in VARIABLES))
    ext = sorted(glob.glob(os.path.join(DOSSIER_EXTRAITS, "*", "*", "*", "*_extrait.npz")))
    if ext:
        cx = {}
        for c in ext:
            modele, exp, var = c.split(os.sep)[-4:-1]
            cx.setdefault((modele, exp), {}).setdefault(var, []).append(c)
        print("Extraits regionaux (vents meridiens) dans %s : %d, %.1f Go" %
              (DOSSIER_EXTRAITS, len(ext), sum(os.path.getsize(c) for c in ext) / 1e9))
        for (modele, exp), parvar in sorted(cx.items()):
            print("  %-9s %-11s " % (modele, exp) + "  ".join("%s:%d" % (v, len(parvar.get(v, []))) for v in ("va500", "va850")))
    aew = sorted(glob.glob(os.path.join(args.sortie, "aew", "*.csv")))
    if aew:
        print("Indices AEW calcules :", ", ".join(os.path.basename(a)[:-4] for a in aew))
    j = os.path.join(args.sortie, "journal.csv")
    if os.path.exists(j):
        with open(j) as f:
            lignes = [l for l in csv.DictReader(f)]
        pb = [l for l in lignes if l["etat"] != "OK" and l["etat"] != "COPIE_IGNOREE"]
        print("Lignes du journal a regarder :", len(pb))
        for l in pb[-30:]:
            print("   ", l["etat"], l["fichier"])


# ---------------------------------------------------------------------------
# Indice AEW a partir des extraits regionaux
# ---------------------------------------------------------------------------
def passe_bande_cdo(x, fmin, fmax, fdata=365.0):
    """Meme filtre que cdo bandpass,fmin,fmax (frequences en cycles par an, donnees journalieres sans 29 fevrier).
    x : tableau (temps, mailles). Controle contre cdo 2.4.0 : ecart < 1e-6."""
    n = x.shape[0]
    f = np.fft.rfft(x, axis=0)
    dimin, dimax = n * fmin / fdata, n * fmax / fdata
    imin = 0 if dimin < 0 else int(np.floor(dimin))
    imax = n // 2 if np.ceil(dimax) > n // 2 else int(np.ceil(dimax))
    garde = np.zeros(f.shape[0])
    garde[imin + 1:imax + 1] = 1.0
    garde[imin] = 1.0 if imin == 0 else 0.5          # cdo ne garde que la frequence positive a la borne basse
    return np.fft.irfft(f * garde[:, None], n=n, axis=0), imin, imax


def ecart_type_glissant(x, k=FENETRE):
    """Meme calcul que cdo runstd,k : ecart-type (diviseur k) sur une fenetre centree."""
    n = x.shape[0]
    x = x - x.mean(axis=0, keepdims=True)
    z = np.zeros((1, x.shape[1]))
    c1 = np.cumsum(np.vstack([z, x]), axis=0)
    c2 = np.cumsum(np.vstack([z, x * x]), axis=0)
    var = (c2[k:] - c2[:-k]) / k - ((c1[k:] - c1[:-k]) / k) ** 2
    var[var < 0] = 0.0
    out = np.full(x.shape, np.nan)
    out[k // 2:n - k // 2] = np.sqrt(var)
    return out


JOURS_MOIS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def jours_sans_29fev(a0, a1):
    return ["%04d-%02d-%02d" % (a, m + 1, j + 1) for a in range(a0, a1 + 1) for m in range(12) for j in range(JOURS_MOIS[m])]


def aew_une_simulation(modele, exp, sortie):
    periodes = PERIODES_FUTUR if exp.startswith("rcp") else PERIODES_PASSE
    fich = {v: sorted(glob.glob(os.path.join(DOSSIER_EXTRAITS, modele, exp, v, "*_extrait.npz"))) for v in ("va500", "va850")}
    if not fich["va500"] or not fich["va850"]:
        dire("%s %s : extraits va500 ou va850 absents" % (modele, exp))
        return False
    # inventaire des dates sans charger les champs
    ou = {v: {} for v in fich}
    grille, cal = None, None
    for v in fich:
        for c in fich[v]:
            with np.load(c, allow_pickle=False) as z:
                if grille is None:
                    grille, cal = (z["lat"].astype("f8"), z["lon"].astype("f8")), str(z["calendrier"])
                elif z["lat"].shape != grille[0].shape or not (np.allclose(z["lat"], grille[0], atol=1e-4)
                                                               and np.allclose(z["lon"], grille[1], atol=1e-4)):
                    dire("%s %s : grille differente dans %s : simulation laissee de cote" % (modele, exp, os.path.basename(c)))
                    return False
                for i, d in enumerate(z["date"]):
                    ou[v][str(d)] = (c, i)
    if cal == "360_day":
        dire("%s %s : calendrier de 360 jours non prevu" % (modele, exp))
        return False
    lat, lon = grille
    masques = {}
    for b in BOITES_AEW:
        a0, a1, o0, o1 = BOITES[b]
        masques[b] = ((lat >= a0 - EPS) & (lat <= a1 + EPS) & (lon >= o0 - EPS) & (lon <= o1 + EPS)).ravel()
    union = np.zeros(lat.size, bool)
    for b in BOITES_AEW:
        union |= masques[b]
    lignes, entete, faites = [], [], []
    for a0, a1 in periodes:
        jours = jours_sans_29fev(a0, a1)
        manque = [v for v in fich if any(d not in ou[v] for d in jours)]
        if manque:
            nb = sum(1 for d in jours if d not in ou[manque[0]])
            dire("%s %s %d-%d : incomplet (%s : %d jours absents), periode laissee pour plus tard" %
                 (modele, exp, a0, a1, manque[0], nb))
            continue
        n = len(jours)
        champs = {}
        for v in fich:
            a = np.empty((n, int(union.sum())), dtype="f4")
            pos = {d: i for i, d in enumerate(jours)}
            for c in fich[v]:
                with np.load(c, allow_pickle=False) as z:
                    dz = [str(d) for d in z["date"]]
                    ici = [(pos[d], i) for i, d in enumerate(dz) if d in pos and ou[v][d][0] == c]
                    if not ici:
                        continue
                    data = z["data"].reshape(len(dz), -1)[:, union]
                    a[[p for p, _ in ici]] = data[[i for _, i in ici]]
            champs[v] = a
        valide = ~(np.isnan(champs["va500"]).any(axis=0) | np.isnan(champs["va850"]).any(axis=0))
        sj = {b: np.zeros(n) for b in BOITES_AEW}
        sa = {b: np.zeros(n) for b in BOITES_AEW}
        mb = {b: masques[b][union] for b in BOITES_AEW}
        bornes = {}
        for k0 in range(0, champs["va500"].shape[1], 500):
            sl = slice(k0, k0 + 500)
            ok = valide[sl]
            if not ok.any():
                continue
            v700 = POIDS_500 * champs["va500"][:, sl][:, ok].astype("f8") + (1.0 - POIDS_500) * champs["va850"][:, sl][:, ok].astype("f8")
            fj, i0, i1 = passe_bande_cdo(v700, *BANDE_JOURS)
            bornes["jours"] = (i0, i1)
            ej = ecart_type_glissant(fj)
            fa, i0, i1 = passe_bande_cdo(v700, *BANDE_ANS)
            bornes["ans"] = (i0, i1)
            ea = ecart_type_glissant(fa)
            for b in BOITES_AEW:
                m = mb[b][sl][ok]
                if m.any():
                    sj[b] += ej[:, m].sum(axis=1)
                    sa[b] += ea[:, m].sum(axis=1)
        nbm = {b: int((mb[b] & valide).sum()) for b in BOITES_AEW}
        exclues = {b: int((mb[b] & ~valide).sum()) for b in BOITES_AEW}
        entete.append("# periode %d-%d : %d jours, bande jours = indices FFT %d..%d, bande ans = indices FFT %d..%d" %
                      (a0, a1, n, bornes["jours"][0], bornes["jours"][1], bornes["ans"][0], bornes["ans"][1]))
        entete.append("# periode %d-%d mailles %s" % (a0, a1, nbm))
        entete.append("# periode %d-%d mailles_exclues_valeurs_manquantes %s" % (a0, a1, exclues))
        for i, d in enumerate(jours):
            lignes.append([d] + ["%.6f" % (sj[b][i] / nbm[b]) if nbm[b] else "nan" for b in BOITES_AEW] +
                          ["%.8f" % (sa[b][i] / nbm[b]) if nbm[b] else "nan" for b in BOITES_AEW])
        faites.append((a0, a1))
        del champs
    if not faites:
        return False
    dossier = os.path.join(sortie, "aew")
    os.makedirs(dossier, exist_ok=True)
    cible = os.path.join(dossier, "%s_%s.csv" % (modele, exp))
    with open(cible + ".tmp", "w", newline="") as f:
        f.write("# script %s\n# indice AEW : v700 = %.6f*va500 + %.6f*va850 par maille, 29 fevrier retire, passe-bande, "
                "ecart-type glissant %d jours par maille, moyenne simple des mailles de la boite\n" %
                (VERSION, POIDS_500, 1.0 - POIDS_500, FENETRE))
        f.write("# colonnes j_ : bande %s cycles/an (2-10 jours) ; colonnes a_ : bande %s cycles/an (2-10 ans, colonnes de controle)\n" %
                (BANDE_JOURS, BANDE_ANS))
        f.write("# simulation %s %s calendrier %s extraits va500:%d va850:%d\n" % (modele, exp, cal, len(fich["va500"]), len(fich["va850"])))
        for e in entete:
            f.write(e + "\n")
        w = csv.writer(f)
        w.writerow(["date"] + ["j_" + b for b in BOITES_AEW] + ["a_" + b for b in BOITES_AEW])
        w.writerows(lignes)
    os.replace(cible + ".tmp", cible)
    dire("%s %s : indice AEW ecrit pour %s -> %s" % (modele, exp, ", ".join("%d-%d" % p for p in faites), cible))
    return True


def mode_aew(args):
    sims = sorted(set(tuple(c.split(os.sep)[-4:-2]) for c in
                      glob.glob(os.path.join(DOSSIER_EXTRAITS, "*", "*", "va500", "*_extrait.npz"))))
    if not sims:
        dire("aucun extrait dans", DOSSIER_EXTRAITS)
        return
    n = 0
    for modele, exp in sims:
        try:
            n += bool(aew_une_simulation(modele, exp, args.sortie))
        except MemoryError:
            dire("%s %s : memoire insuffisante" % (modele, exp))
    dire("indice AEW : %d simulations ecrites dans %s" % (n, os.path.join(args.sortie, "aew")))


def mode_installer(args):
    """Copie ce script sous son nom habituel et ecrit les deux fichiers de lancement, dans le dossier parent de --sortie."""
    dossier = os.path.dirname(os.path.abspath(args.sortie))
    moi = os.path.abspath(__file__)
    cible = os.path.join(dossier, "extraire_indices_cordex.py")
    if moi != cible:
        with open(moi, "rb") as f:
            contenu = f.read()
        with open(cible, "wb") as f:
            f.write(contenu)
    for nom, texte in LANCEURS.items():
        with open(os.path.join(dossier, nom), "w", newline="\n") as f:
            f.write(texte)
    print("Installation terminee dans %s :" % dossier)
    print("   extraire_indices_cordex.py  (version %s)" % VERSION)
    for nom in LANCEURS:
        print("   " + nom)
    print("Pour lancer :")
    print("   cd %s" % dossier)
    print("   nohup bash lancer_suite.sh > suivi_suite.log 2>&1 &")


def main():
    p = argparse.ArgumentParser(description="Moyennes de boite journalieres des fichiers CORDEX, un fichier a la fois.")
    p.add_argument("--source", choices=["canrcm4", "esgf", "local"], default="canrcm4")
    p.add_argument("--exp", default="rcp45,rcp85", help="rcp45,rcp85,historical,evaluation")
    p.add_argument("--modeles", default="HIRHAM5,RACMO22T,RCA4", help="source esgf : HIRHAM5,RACMO22T,RCA4")
    p.add_argument("--index", default=",".join(INDEX_ESGF), help="source esgf : noeuds d'index, dans l'ordre")
    p.add_argument("--lister", action="store_true", help="afficher les fichiers qui seraient telecharges, sans rien faire")
    p.add_argument("--ssl-souple", action="store_true",
                   help="ne pas verifier les certificats HTTPS (si un noeud a un certificat invalide)")
    p.add_argument("--vars", default=",".join(VARIABLES))
    p.add_argument("--periodes", default="", help='ex. "2036-2065,2071-2100" ; vide = periodes de l\'article')
    p.add_argument("--sortie", default="/mnt/disque2/indices_cordex")
    p.add_argument("--dossier", default=".", help="dossier des .nc (source local)")
    p.add_argument("--base-url", default=BASE_CANRCM4)
    p.add_argument("--extraits", default="", help="variables dont on garde aussi le champ regional, ex. va500,va850")
    p.add_argument("--dossier-extraits", default="", help="ou garder les extraits (defaut : extraits_cordex a cote de --sortie)")
    p.add_argument("--aew", action="store_true", help="calculer l'indice AEW a partir des extraits deja sur le disque")
    p.add_argument("--installer", action="store_true",
                   help="copier ce script et ses deux fichiers de lancement dans le dossier parent de --sortie")
    p.add_argument("--attendre", action="store_true",
                   help="si un autre lancement de la meme source tourne, attendre sa fin au lieu de s'arreter")
    p.add_argument("--garder", action="store_true", help="ne pas supprimer les .nc telecharges")
    p.add_argument("--supprimer", action="store_true", help="source local : supprimer chaque .nc une fois traite")
    p.add_argument("--attente", type=float, default=10.0,
                   help="source local : ignorer les fichiers modifies depuis moins de N minutes (defaut 10)")
    p.add_argument("--test", action="store_true", help="s'arreter apres le premier fichier")
    p.add_argument("--bilan", action="store_true", help="afficher l'etat d'avancement et sortir")
    args = p.parse_args()
    args.periodes = [tuple(int(x) for x in q.split("-")) for q in args.periodes.split(",") if q.strip()]
    if not args.base_url.endswith("/"):
        args.base_url += "/"
    variables = [v.strip() for v in args.vars.split(",") if v.strip()]
    extraits = set(v.strip() for v in args.extraits.split(",") if v.strip())
    os.makedirs(args.sortie, exist_ok=True)
    if args.installer:
        return mode_installer(args)
    global DOSSIER_EXTRAITS
    DOSSIER_EXTRAITS = args.dossier_extraits or os.path.join(os.path.dirname(os.path.abspath(args.sortie)), "extraits_cordex")
    if args.bilan:
        return mode_bilan(args)
    if args.aew:
        return mode_aew(args)
    libre = os.statvfs(args.sortie)
    dire("script %s | sortie %s | espace libre %.0f Go" % (VERSION, args.sortie, libre.f_bavail * libre.f_frsize / 1e9))
    if args.ssl_souple:
        global CONTEXTE_SSL
        CONTEXTE_SSL = ssl._create_unverified_context()
    if not args.lister:
        verrou(args.sortie, args.source, args.attendre)
    if args.source == "canrcm4":
        mode_canrcm4(args, variables, extraits)
    elif args.source == "esgf":
        mode_esgf(args, variables, extraits)
    else:
        mode_local(args, variables, extraits)
    if not args.lister:
        mode_bilan(args)


if __name__ == "__main__":
    main()
