# Circulation biases and the transferability of machine learning for West African monsoon onset projections

Code and data for the article:

Sarr, A. B., Kebe, I., Sultan, B., & Camara, M. *Circulation biases and the transferability of machine learning for West African monsoon onset projections*. Submitted to the International Journal of Climatology.

The study asks whether a statistical relationship between April–June circulation and the regional onset of the West African monsoon, learned in reanalysis-driven regional simulations, can be transferred to simulations driven by global climate models. Rainfall-based and circulation-based estimates of onset are compared within the same four CORDEX-Africa configurations (CanRCM4, HIRHAM5, RACMO22T and RCA4), for 1989–2005, 2036–2065 and 2071–2100 under RCP4.5 and RCP8.5.

## Contents

| Folder | Content |
|---|---|
| `essais_ml/` | Learning and transfer chain: scripts, inputs (`donnees/`) and results (`resultats/`) |
| `essais_ml/resultats/` | All result tables of the article and of its Supporting Information (CSV), and the figures as drawn by the chain |
| `calcul_final/indices/` | Scripts that compute the daily circulation indices from CORDEX-Africa output and from ERA5 |
| `calcul_final/tableaux_et_tests/` | Scripts of Tables S6b, S12, S13 and S14 |
| `calcul_final/era5/` | ERA5 indices (CSV) |
| `calcul_final/chemins.py` | The only file that contains paths |
| `figures/` | Figures numbered as in the article |

Folder and script names are in French. `essais_ml` means learning experiments, `calcul_final` final calculation, `donnees` data, `resultats` results, `chemins` paths and `tableaux_et_tests` tables and tests.

## Data

Included:

- the result tables, in CSV format (`essais_ml/resultats/`);
- the daily indices of the four regional models for the six experiments (`essais_ml/donnees/tables.zip`) and the April–June means of the indices (`essais_ml/annual_predictors_AMJ.csv`);
- the standardised rainfall contrast of CHIRPS, ERA5 and the four regional models (`essais_ml/donnees/indices_finals.zip`), the rainfall-based onset dates of the models (`essais_ml/donnees/onset_brut.zip`) and the reference dates (`essais_ml/donnees/dates_reference.csv`);
- the ERA5 indices (`calcul_final/era5/`).

Not included, because they belong to their providers:

| Data | Source |
|---|---|
| CORDEX-Africa daily output (AFR-44) of CanRCM4, HIRHAM5, RACMO22T and RCA4 | Earth System Grid Federation |
| ERA5 monthly means and six-hourly meridional wind on pressure levels, 2-m temperature | Copernicus Climate Data Store, https://cds.climate.copernicus.eu |
| CHIRPS version 2.0 daily rainfall | Climate Hazards Center, https://www.chc.ucsb.edu/data/chirps |

## Paths

The scripts of `essais_ml` use paths relative to their own folder. They need no configuration.

The scripts of `calcul_final` read every path from `calcul_final/chemins.py`. Files of the repository are located automatically. The raw data are read from the data disk used for the article, `/mnt/disque2`:

| Variable of `chemins.py` | Default | Content |
|---|---|---|
| `RACINES_INDICES` | `/mnt/disque2` | Folder that contains `indices_cordex/`, the daily box means written by `extraire_indices_cordex.py` |
| `ERA5_UV_MENSUEL` | `/mnt/disque2/era5_mensuel_u_v_200_850.nc` | ERA5 monthly u and v at 200 and 850 hPa |
| `ERA5_U_MENSUEL` | `/mnt/disque2/era5/ERA5_wind_u.nc` | ERA5 monthly u at 500, 600 and 850 hPa |
| `ERA5_T_MENSUEL` | `/mnt/disque2/era5/868e893d5ec1c683bdbc32fa30c6ca3e.nc` | ERA5 monthly temperature at 850 and 925 hPa |
| `ERA5_T2M_MENSUEL` | `/mnt/disque2/era5/era5_t2m.nc` | ERA5 monthly 2-m temperature |
| `ERA5_V_6H` | `/mnt/disque2/era5_v6h`, `/mnt/disque2/era5_mars_juillet` | ERA5 meridional wind at 500 and 850 hPa every six hours, March to July |

To use another disk, set the environment variable `WAM_ONSET_DISQUE`, or edit `chemins.py`:

```bash
export WAM_ONSET_DISQUE=/path/to/data
```

## Installation

Python 3.13 and the packages of `requirements.txt`:

```bash
python3 -m pip install -r requirements.txt
```

## Running the learning chain

From `essais_ml/`:

```bash
# Uses the 400 stored batches of nested fits and repeats every other step.
USE_CHECKPOINTS=1 WORKERS=2 bash reproduire.sh reprise

# Refits every network with scikit-learn. This takes several hours.
WORKERS=2 bash reproduire.sh recalcul
```

The results are written in the folder given as argument. The chain starts from the daily index tables of `donnees/tables.zip`. It does not read the CORDEX-Africa output.

`ridge_penalite.py --out <folder>` writes Table S15.

Numerical reproducibility. On the test machine, the chain started from a copy of this repository returned 47 of its 54 CSV files byte for byte. The other seven differ in a few values (at most 0.34 day), all from network fits that are poorly conditioned and depend on the linear-algebra library. On such a machine `bilan.py` and `controle_final.py` stop at their check at 1e-8 day. `TOLERANT=1` reports the differences and continues:

```bash
TOLERANT=1 USE_CHECKPOINTS=1 WORKERS=2 bash reproduire.sh reprise
```

## Scripts of `calcul_final`

| Script | Role | Needs |
|---|---|---|
| `indices/extraire_indices_cordex.py` | Daily box means of each CORDEX-Africa file, one file at a time | CORDEX-Africa output |
| `indices/charger.py`, `indices/indices.py` | Daily indices from the box means (TEJ, U, V, S, AEJ, Gₜ), five-day running mean | Box means |
| `indices/era5_comparable.py` | ERA5 indices with the levels, weights, grid and boxes used for the models | ERA5 monthly means |
| `indices/aew_era5.py` | ERA5 wave-activity index | ERA5 six-hourly meridional wind |
| `tableaux_et_tests/moyenne_S6b.py` | Last column of Table S6b | Repository only |
| `tableaux_et_tests/tableau_S12.py` | Table S12 | Repository only |
| `tableaux_et_tests/s13_definitif.py`, `aew_niveaux.py` | Table S13 | ERA5 fields |
| `tableaux_et_tests/perm500.py`, `perm500_bilan.py` | Table S14 | Repository only |

Scripts that need only the repository can be run directly, for example `python3 calcul_final/tableaux_et_tests/tableau_S12.py`. They write their table in the current folder.

## Reading the result tables

- `Target=NN` is the CHIRPS reference series of onset dates (the rule of the article). `BRUT` is a second series that differs by one day in 1998 and in 1999. Both are in `donnees/dates_reference.csv`. `controle_pluie.py` recomputes the dates from the rainfall contrast and checks that they match.
- `MLP_previous` is the estimator called Initial MLP in the article.
- `Model` is one of the four regional models or `ENSEMBLE`, the arithmetic mean of the four.
- Periods `eval` and `hist` cover 1989–2005. The codes `2050` and `2100` stand for 2036–2065 and 2071–2100.
- In the tables, `WAM_u`, `WAM_v`, `Shear` and `GradT` are the indices called U, V, S and Gₜ in the article.
- A change is the mean of the future period minus the mean of the historical run of the same simulation and method. A positive value is a later onset.

| File | Use in the article |
|---|---|
| `metrics.csv`, `predictions.csv` | Scores and annual series of the withheld years (Table 3, Figure 5, Tables S3–S5) |
| `historical.csv`, `changes.csv`, `omit_model.csv`, `omit_year.csv` | Historical statistics, future changes and their sensitivity (Figure 7, Tables S8a, S8b, S9a and S9b) |
| `criteria.csv`, `rules_pooled.csv`, `start_summary.csv`, `start_date.csv` | Other onset criteria and search starting in June (Table S1) |
| `agreement.csv`, `matrix.csv`, `onset_corr.csv`, `internal_associations.csv` | Figures 2 and 3, Figure S1 and Table S6 |
| `exposure_summary.csv`, `circulation.csv` | Indices outside the training range and circulation shifts (Tables S7 and S8c) |
| `shap.csv`, `shap_audit.csv`, `trees_shap.csv`, `ridge_terms.csv` | Contributions (Figures 6 and 8, Figures S3 and S4, Table S10) |
| `offset_transfer.csv` | Transfer of the mean correction (Table S9c) |
| `internal_test.csv`, `internal_fit.csv` | Test on each model's own rainfall dates (Table S11) |
| `tableau_S12.csv` to `tableau_S15.csv`, `tableau_S6b_moyenne.csv` | Tables S12 to S15 and last column of Table S6b |

## Licence

Scripts: MIT (`LICENSE`). Data files produced by the authors: CC BY 4.0 (`LICENSE-DATA.md`).

## Contact

Alioune Badara Sarr, sarr.aliounesarr.aliounebadara@gmail.com
