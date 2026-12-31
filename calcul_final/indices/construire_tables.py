#!/usr/bin/env python3
"""Daily circulation indices, rainfall contrast and onset dates of the four regional models, from daily box means.

Input    calcul_final/moyennes_zones: one CSV per regional model and experiment. Each row is a day and each column
         the unweighted mean, for one variable, of the grid cells whose centres lie in a box (see README.md).
Steps    1. remove 29 February and apply a centred five-day running mean (not applied to AEW);
         2. compute the seven circulation indices and keep 1 April to 30 June;
         3. standardise the rainfall of each band over 1 May-30 September 1989-2005, then subtract the southern
            band from the northern band (EVAL and HIST: own parameters; future periods: parameters of HIST);
         4. find the onset date of each season: first day from 1 May with a positive contrast and a positive mean
            over this day and the next three.
Check    all values are compared with the files read by the learning chain (essais_ml). The script fails if an index
         differs by more than 1e-4, the rainfall contrast by more than 1e-3, or if an onset date differs.

Usage    python3 construire_tables.py                          compute and compare
         python3 construire_tables.py --out FOLDER             also write the results as CSV files
         python3 construire_tables.py --rassembler FOLDER      write the 16 input files from the box means of the
                                                               data disk (indices_cordex, see chemins.py)
"""
import argparse
import datetime
import io
import os
import sys
import zipfile
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chemins as C
from charger import run5
from indices import NOMS, brut, formules

MODELS = ['CANRCM4', 'HIRHAM5', 'RACMO22T', 'RCA4']
PERIODS = {'evaluation': {'eval': (1989, 2005)},
           'historical': {'hist': (1989, 2005)},
           'rcp45': {'rcp45_2050': (2036, 2065), 'rcp45_2100': (2071, 2100)},
           'rcp85': {'rcp85_2050': (2036, 2065), 'rcp85_2100': (2071, 2100)}}
BOXES = {'ua200': ['tej', 'sahel', 'guinee'], 'ua500': ['aej'], 'ua850': ['aej', 'sahel', 'guinee'],
         'va850': ['sahel', 'guinee'], 'ta850': ['sahara', 'guinee'], 'tas': ['sahara', 'guinee'],
         'pr': ['sahel', 'guinee']}
INDICES = ['AEJ', 'TEJ', 'AEW', 'WAM_u', 'WAM_v', 'Shear', 'GradT']
AEW_COLUMN = 'j_c05_15_10W10E'            # 2-10-day band, box 5-15N, 10W-10E
TOL_INDEX, TOL_RAIN = 1e-4, 1e-3


def months(q, first, last):
    """True for the days of months first to last."""
    m = q.date.str[5:7].astype(int)
    return ((m >= first) & (m <= last)).to_numpy()


def day_of_year(dates, model):
    """Native day of year: 365-day calendar for CanRCM4, Gregorian calendar for the other models."""
    d = [(int(s[:4]), int(s[5:7]), int(s[8:])) for s in dates]
    return np.array([datetime.date(2001 if model == 'CANRCM4' else y, m, j).timetuple().tm_yday for y, m, j in d])


def read_period(model, experiment, first, last):
    """Daily box means of one period, without 29 February."""
    q = pd.read_csv(C.MOYENNES / ('%s_%s.csv' % (model, experiment)))
    year = q.date.str[:4].astype(int)
    q = q[(year >= first) & (year <= last) & ~q.date.str.endswith('-02-29')].reset_index(drop=True)
    if len(q) != 365 * (last - first + 1) or not (q.date.is_monotonic_increasing and q.date.is_unique):
        sys.exit('Missing, repeated or unordered days in %s_%s.csv' % (model, experiment))
    return q


def circulation(q):
    """The seven daily indices, from 1 April to 30 June."""
    means = {v: {b: q['%s_%s' % (v, b)].to_numpy() for b in boxes} for v, boxes in BOXES.items()}
    r = {NOMS[k]: run5(x) for k, x in formules(means).items()}
    r['AEW'] = q['AEW'].to_numpy()
    t = pd.DataFrame(r)[INDICES]
    t.insert(0, 'date', q.date)
    return t[months(q, 4, 6)].reset_index(drop=True)


def rainfall(q, parameters=None):
    """Standardised rainfall contrast from 1 May to 30 September, and the parameters of the two bands.
    Band-mean rainfall is averaged with a five-day running mean before standardisation."""
    season = months(q, 5, 9)
    band = {b: run5(q['pr_' + b].to_numpy()) for b in ('sahel', 'guinee')}
    if parameters is None:
        parameters = {b: (x[season].mean(), x[season].std()) for b, x in band.items()}
    z = {b: (band[b] - parameters[b][0]) / parameters[b][1] for b in band}
    return pd.DataFrame({'date': q.date, 'pr_index': z['sahel'] - z['guinee']})[season].reset_index(drop=True), parameters


def onset(contrast, model):
    """Onset date of each season (day of year): the first day, starting from 1 May, on which the contrast is positive and
    remains positive on average over four consecutive running pentads (the contrast on that day and on the next three)."""
    doy, year = day_of_year(contrast.date, model), contrast.date.str[:4].astype(int).to_numpy()
    dates = {}
    for y in np.unique(year):
        v, d = contrast.pr_index.to_numpy()[year == y], doy[year == y]
        w = np.lib.stride_tricks.sliding_window_view(v, 4)
        ok = (w[:, 0] > 0) & (w.mean(axis=1) > 0)
        dates[int(y)] = float(d[np.argmax(ok)]) if ok.any() else np.nan
    return pd.Series(dates)


def published(archive, name, variables):
    """Variables of a NetCDF file stored in an archive of essais_ml/donnees, indexed by date."""
    with zipfile.ZipFile(C.ESSAIS / 'donnees' / archive) as z, nc.Dataset('memory', memory=z.read(name)) as d:
        t = d['time']
        days = ['%04d-%02d-%02d' % (x.year, x.month, x.day) for x in nc.num2date(t[:], t.units, t.calendar)]
        return pd.DataFrame({k: np.ma.filled(d[k][:].astype('f8'), np.nan).ravel() for k in variables}, index=days)


def gather(folder):
    """Write the 16 input files from the box means of the data disk."""
    folder.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        for experiment, periods in PERIODS.items():
            dates, _, means = brut(model, experiment)
            q = pd.DataFrame({'date': dates})
            for v, boxes in BOXES.items():
                for b in boxes:
                    q['%s_%s' % (v, b)] = means[v][b]
            name = Path('indices_cordex') / 'aew' / ('%s_%s.csv' % (model, experiment))
            source = next(r / name for r in C.RACINES_INDICES if (r / name).exists())
            q['AEW'] = q.date.map(pd.read_csv(source, comment='#').set_index('date')[AEW_COLUMN])
            year = q.date.str[:4].astype(int)
            q = q[np.any([(year >= a) & (year <= b) for a, b in periods.values()], axis=0)]
            q.to_csv(folder / ('%s_%s.csv' % (model, experiment)), index=False, float_format='%.8g')
            print(model, experiment, len(q), 'days', flush=True)


def main(out):
    annual = pd.read_csv(C.ESSAIS / 'annual_predictors_AMJ.csv')
    rows, dates, worst = [], [], {'index': 0., 'rain': 0., 'mean': 0.}
    for model in MODELS:
        historical = None
        for experiment, periods in PERIODS.items():
            for period, (first, last) in periods.items():
                q = read_period(model, experiment, first, last)
                index = circulation(q)
                contrast, parameters = rainfall(q, historical if experiment.startswith('rcp') else None)
                if period == 'hist':
                    historical = parameters
                day = onset(contrast, model)
                # comparison with the files read by the learning chain
                ref = published('tables.zip', 'tables/%s/indices_%s_%s.nc' % (model, model, period), INDICES)
                assert list(ref.index) == list(index.date)
                e_index = np.abs(index[INDICES].to_numpy() - ref.to_numpy()).max()
                ref = published('indices_finals.zip', 'indices_finals/%s_%s_indices.nc' % (model, period), ['pr_index'])
                e_rain = np.abs(contrast.pr_index.to_numpy() - ref.pr_index.loc[contrast.date].to_numpy()).max()
                with zipfile.ZipFile(C.ESSAIS / 'donnees' / 'onset_brut.zip') as z:
                    text = z.read('onset_brut/%s/onset_brut_%s.txt' % (model, period))
                ref = pd.read_csv(io.BytesIO(text), sep=r'\s+', index_col=0).iloc[:, 0]
                same = int((day == ref.loc[day.index]).sum())
                if period == 'eval':
                    mean = index.groupby(index.date.str[:4].astype(int))[INDICES].mean()
                    ref = annual[annual.Dataset == model].set_index('Year')[INDICES]
                    worst['mean'] = max(worst['mean'], np.abs(mean - ref.loc[mean.index]).to_numpy().max())
                worst['index'], worst['rain'] = max(worst['index'], e_index), max(worst['rain'], e_rain)
                rows.append((model, period, len(day), '%.1e' % e_index, '%.1e' % e_rain, same))
                dates += [(model, period, y, d) for y, d in day.items()]
                if out:
                    out.mkdir(parents=True, exist_ok=True)
                    index.to_csv(out / ('indices_%s_%s.csv' % (model, period)), index=False, float_format='%.6f')
                    contrast.to_csv(out / ('rainfall_contrast_%s_%s.csv' % (model, period)), index=False, float_format='%.6f')
    rows = pd.DataFrame(rows, columns=['model', 'period', 'seasons', 'max_diff_indices', 'max_diff_rainfall', 'same_onset_dates'])
    print(rows.to_string(index=False))
    print('Largest differences: indices %.1e, April-June means %.1e, rainfall contrast %.1e' % (worst['index'], worst['mean'], worst['rain']))
    print('Onset dates found again: %d of %d' % (rows.same_onset_dates.sum(), rows.seasons.sum()))
    if out:
        pd.DataFrame(dates, columns=['model', 'period', 'year', 'onset_doy']).to_csv(out / 'onset_dates.csv', index=False)
        print('Results written in', out)
    if worst['index'] > TOL_INDEX or worst['mean'] > TOL_INDEX or worst['rain'] > TOL_RAIN or (rows.same_onset_dates != rows.seasons).any():
        sys.exit('The results differ from the files read by the learning chain.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, help='folder for the results (CSV)')
    p.add_argument('--rassembler', type=Path, help='write the 16 input files in this folder, from the data disk')
    a = p.parse_args()
    gather(a.rassembler) if a.rassembler else main(a.out)
