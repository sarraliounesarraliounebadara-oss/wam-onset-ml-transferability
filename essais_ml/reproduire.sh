#!/usr/bin/env bash
# International Journal of Climatology, manuscript 5405087. See README.md at the root of the repository.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
workers="${WORKERS:-2}"
sortie="${1:-nouveau_calcul}"
mkdir -p "$sortie"
# Le script de validation écrit les 4 fichiers fits_* et les contrôles complémentaires
# dans un répertoire distinct, sans remplacer ceux de donnees/.
if [ "${DAILY_REFIT:-0}" = "1" ]; then
    python3 validation.py --out "$sortie/journalier" --workers "$workers"
    python3 - "$sortie/journalier" <<'PY'
from pathlib import Path
import pandas as pd,numpy as np,sys
for p in Path(sys.argv[1]).glob('fits_*.csv'):
    def y(path):
        return pd.read_csv(path).set_index(['model','heldout','seed']).sort_index()
    old=y(Path('donnees')/p.name)
    new=y(p)
    assert new.index.equals(old.index) and len(old)==340
    print(p.name,'max absolute deviation in held-out prediction',abs(new.heldout_prediction-old.heldout_prediction).max())
PY
fi
python3 controle_pluie.py --out "$sortie"
python3 alternatives.py --out "$sortie"
python3 physique.py --out "$sortie"
python3 controle_transfert.py --out "$sortie"
if [ "${USE_CHECKPOINTS:-0}" = "1" ]; then
    mkdir -p "$sortie/lots"
    cp -n resultats/lots/*.npz "$sortie/lots/"
fi
if [ "${ENGINE:-reference}" = "fast" ]; then
    python3 accelere.py --workers "$workers" --out "$sortie"
else
    python3 imbrique.py --workers "$workers" --out "$sortie"
fi
# bilan.py stops if a refitted network differs from its stored batch by more than 1e-8 day. Such differences occur
# with some linear-algebra kernels (see README). TOLERANT=1 reports them and goes on.
if [ "${TOLERANT:-0}" = "1" ]; then
    python3 bilan_tol.py --out "$sortie"
else
    python3 bilan.py --out "$sortie"
fi
python3 robustesse.py --out "$sortie"
python3 transfert_simple.py --out "$sortie"
python3 transfert_interne.py --out "$sortie"
python3 figures.py --out "$sortie"
python3 schema.py --out "$sortie/figures"
python3 carte.py --out "$sortie/figures"
python3 controle_final.py --out "$sortie"
