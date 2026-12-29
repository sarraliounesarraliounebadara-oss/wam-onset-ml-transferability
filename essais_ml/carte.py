#!/usr/bin/env python3
"""Figure 2 du manuscrit : zone d'étude, relief et les deux bandes de pluie de l'indice d'onset.
Lit donnees/carte_relief.csv (topographie à 0,5° intégrée à CDO, « cdo -f nc topo ») et donnees/carte_traits.csv
(côtes et frontières Natural Earth 1:50m, domaine public). Exécution : python3 carte.py [--out resultats/figures]
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle

# Même police que figures.py et schema.py.
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'ps.fonttype': 42})
ICI = Path(__file__).resolve().parent
W, E, S, N = -35., 35., -15., 35.          # cadre de la carte
OUEST, EST = -10., 10.                      # longitudes des deux bandes
BANDES = [(7.5, 20., '#0b5d1e', 'Northern band', 16.3), (0., 7.5, '#1f3fd1', 'Southern band', 2.2)]
MASSIFS = [(-7.9, 31.1, 'Atlas', 0, -0.85, 'center', 'top'), (5.6, 23.3, 'Hoggar', 0, 0.75, 'center', 'bottom'), (17.5, 21.0, 'Tibesti', 0, 0.75, 'center', 'bottom'),
           (-12.3, 11.2, 'Fouta Djalon', -0.9, 0.85, 'right', 'bottom'), (8.9, 9.7, 'Jos Plateau', -0.9, 0.0, 'right', 'center'),
           (9.2, 4.2, 'Cameroon highlands', 2.0, -0.5, 'left', 'center')]

def tracer():
    r = pd.read_csv(ICI / 'donnees' / 'carte_relief.csv').pivot(index='lat', columns='lon', values='elevation_m')
    lon, lat, z = r.columns.values, r.index.values, r.values.astype(float)
    niveaux = np.arange(200, 1801, 200)
    cmap = ListedColormap([str(g) for g in np.linspace(0.85, 0.12, len(niveaux) - 1)]); cmap.set_under('white'); cmap.set_over('black')
    fig = plt.figure(figsize=(7.4, 6.3))
    ax = fig.add_axes([0.1, 0.225, 0.885, 0.76])
    cf = ax.contourf(lon, lat, z, levels=niveaux, cmap=cmap, norm=BoundaryNorm(niveaux, cmap.N), extend='both', zorder=1)
    t = pd.read_csv(ICI / 'donnees' / 'carte_traits.csv')
    for (typ, _), g in t.groupby(['type', 'segment'], sort=False):
        ax.plot(g.lon.values, g.lat.values, color='black', lw=1.0 if typ == 'coast' else 0.75, zorder=3, solid_joinstyle='round')
    ax.set_xlim(W, E); ax.set_ylim(S, N); ax.set_aspect('equal')
    xt, yt = np.arange(-25, 26, 10), np.arange(-10, 31, 5)
    ax.set_xticks(xt); ax.set_yticks(yt)
    ax.set_xticklabels(['%d°%s' % (abs(v), 'W' if v < 0 else 'E') for v in xt])
    ax.set_yticklabels(['0°' if v == 0 else '%d°%s' % (abs(v), 'S' if v < 0 else 'N') for v in yt])
    ax.tick_params(labelsize=12, length=3)
    ax.grid(True, ls='--', lw=0.5, color='0.8', zorder=2)
    for y0, y1, c, nom, ty in BANDES:
        ax.add_patch(Rectangle((OUEST, y0), EST - OUEST, y1 - y0, fill=False, ec=c, lw=2.6, zorder=5, joinstyle='miter'))
        ax.text(0, ty, nom, color=c, fontsize=12.5, fontweight='bold', ha='center', va='center', zorder=7,
                bbox=dict(fc='white', ec='none', alpha=0.78, pad=1.6))
    for x, y, nom, dx, dy, ha, va in MASSIFS:
        ax.plot(x, y, marker='^', color='red', ms=8.5, mec='none', zorder=8)
        ax.text(x + dx, y + dy, nom, fontsize=11, fontweight='bold', ha=ha, va=va, zorder=8,
                bbox=dict(fc='white', ec='none', alpha=0.78, pad=1.0))
    cb = fig.colorbar(cf, cax=fig.add_axes([0.23, 0.095, 0.62, 0.035]), orientation='horizontal', ticks=niveaux)
    cb.set_label('Elevation (m)', fontsize=12, fontweight='bold'); cb.ax.tick_params(labelsize=11.5)
    return fig

if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out', type=Path, default=ICI / 'resultats' / 'figures')
    out = a.parse_args().out; out.mkdir(parents=True, exist_ok=True)
    fig = tracer()
    for ext in ['pdf', 'png']: fig.savefig(out / f'Carte.{ext}', dpi=390)
    print(out / 'Carte.png')
