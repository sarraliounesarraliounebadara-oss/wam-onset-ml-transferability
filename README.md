# Circulation biases and the transferability of machine learning for West African monsoon onset projections

Code and data for the article:

Sarr, A. B., Kebe, I., Sultan, B., & Camara, M. *Circulation biases and the transferability of machine learning for West African monsoon onset projections*. Submitted to the International Journal of Climatology.

The study asks whether a statistical relationship between April–June circulation and the regional onset of the West African monsoon, learned in reanalysis-driven regional simulations, can be transferred to simulations driven by global climate models. Rainfall-based and circulation-based estimates of onset are compared within the same four CORDEX-Africa configurations (CanRCM4, HIRHAM5, RACMO22T and RCA4), for 1989–2005, 2036–2065 and 2071–2100 under RCP4.5 and RCP8.5.

## Contents

| Folder | Content |
|---|---|
| `essais_ml/` | Learning and transfer chain: scripts, inputs (`donnees/`) and results (`resultats/`) |
| `essais_ml/resultats/` | All result tables of the article and of its Supporting Information (CSV), and the figures as drawn by the chain |
| `calcul_final/indices/` | Scripts that compute the daily circulation indices, the rainfall contrast and the onset dates from CORDEX-Africa output, and the ERA5 indices |
| `calcul_final/moyennes_zones/` | Daily box means of the four regional models, 16 CSV files |
| `calcul_final/tableaux_et_tests/` | Scripts of Tables S6b, S12 and S14 and of Section S13 |
| `calcul_final/era5/` | ERA5 indices (CSV) |
| `calcul_final/chemins.py` | The only file that contains paths |
| `figures/` | Figures numbered as in the article |

Folder and script names are in French. `essais_ml` means learning experiments, `calcul_final` final calculation, `moyennes_zones` box means, `donnees` data, `resultats` results, `chemins` paths and `tableaux_et_tests` tables and tests.

## Data

Included:

- the result tables, in CSV format (`essais_ml/resultats/`);
- the daily box means from which the indices, the rainfall contrast and the onset dates of the four regional models are computed (`calcul_final/moyennes_zones/`);
- the daily indices of the four regional models for the six experiments (`essais_ml/donnees/tables.zip`) and the April–June means of the indices (`essais_ml/annual_predictors_AMJ.csv`);
- the standardised rainfall contrast of CHIRPS, ERA5 and the four regional models (`essais_ml/donnees/indices_finals.zip`), the rainfall-based onset dates of the models (`essais_ml/donnees/onset_brut.zip`) and the reference dates (`essais_ml/donnees/dates_reference.csv`);
- the ERA5 indices (`calcul_final/era5/`);
- the elevation and the coastlines and borders of the study-area map (`essais_ml/donnees/carte_relief.csv`, from the half-degree topography distributed with CDO, and `essais_ml/donnees/carte_traits.csv`, from Natural Earth 1:50m). `essais_ml/carte.py` draws Figure 2 from them.

Not included, because they belong to their providers:

| Data | Source |
|---|---|
| CORDEX-Africa daily output (AFR-44) of CanRCM4, HIRHAM5, RACMO22T and RCA4, on the model grid | Earth System Grid Federation |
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

## From the daily box means to the onset dates

```bash
python3 calcul_final/indices/construire_tables.py
```

This script starts from the 16 files of `calcul_final/moyennes_zones/`. It computes the seven daily indices, the standardised rainfall contrast and the onset dates of the four regional models, and compares them with the files read by the learning chain. The indices agree to 0.00002, the rainfall contrast to 0.0004, and the 616 onset dates are identical. With `--out <folder>`, it also writes the results in CSV format. It takes a few seconds and needs no other data.

Each file covers one regional model and one experiment: `evaluation` and `historical` for 1989–2005, `rcp45` and `rcp85` for 2036–2065 and 2071–2100. Each row is a day. A column is named after a variable and a box, and gives the unweighted mean of the grid cells whose centres lie in the box:

| Box | Limits | Variables |
|---|---|---|
| `sahel` | 10°W–10°E, 7.5°–20°N | `ua200`, `ua850`, `va850`, `pr` |
| `guinee` | 10°W–10°E, 0°–7.5°N | `ua200`, `ua850`, `va850`, `ta850`, `tas`, `pr` |
| `sahara` | 10°W–10°E, 20°–25°N | `ta850`, `tas` |
| `tej` | 10°W–20°E, 5°–12°N | `ua200` |
| `aej` | 20°W–20°E, 8°–15°N | `ua500`, `ua850` |

Winds are in m s⁻¹, temperatures in K and precipitation (`pr`) in kg m⁻² s⁻¹. The last column, `AEW`, is the wave-activity index in m s⁻¹. It is computed at each grid cell before averaging over 5°–15°N, 10°W–10°E, and is empty on 29 February and at the ends of each period. The files were extracted from the CORDEX-Africa output with `extraire_indices_cordex.py`, then gathered with `construire_tables.py --rassembler <folder>`.

The rainfall contrast of CHIRPS was computed with CDO. The commands are recorded in the `history` attribute of `chirps_std.nc` (`essais_ml/donnees/indices_finals.zip`).

## Running the learning chain

From `essais_ml/`:

```bash
# Uses the 400 stored batches of nested fits and repeats every other step.
USE_CHECKPOINTS=1 WORKERS=2 bash reproduire.sh reprise

# Refits every network with scikit-learn. This takes several hours.
WORKERS=2 bash reproduire.sh recalcul
```

The results are written in the folder given as argument. The chain starts from the daily index tables of `donnees/tables.zip`. It does not read the CORDEX-Africa output or the box means.

`ridge_penalite.py --out <folder>` writes Table S15. `ridge_sensibilite.py --out <folder>` writes the two ridge rows in the last block of Table S9. `sensibilite.py --out <folder>` runs the two sensitivity tests of Section S12 and writes their predictions in `<folder>/sensibilite/`. It needs `source_dates.csv` and the batches of the chain (`lots/`) in the same folder, and it reuses the batches stored in `sensibilite/lots/`. `poids_reseaux.py --out <folder>` refits the four transfer networks and writes `poids_reseaux.csv`. It needs `full.csv` and `historical.csv` in the same folder.

Numerical reproducibility. On the test machine, the chain started from a copy of this repository returned 60 of its 67 CSV files byte for byte. The other seven, like the block-validation estimates of `sensibilite.py`, differ in a few values (at most 0.34 day), all from network fits that are poorly conditioned and depend on the linear-algebra library. On such a machine `bilan.py` and `controle_final.py` stop at their check at 1e-8 day. `TOLERANT=1` reports the differences and continues:

```bash
TOLERANT=1 USE_CHECKPOINTS=1 WORKERS=2 bash reproduire.sh reprise
```

## Scripts of `calcul_final`

| Script | Role | Needs |
|---|---|---|
| `indices/extraire_indices_cordex.py` | Daily box means of each CORDEX-Africa file, one file at a time | CORDEX-Africa output |
| `indices/construire_tables.py` | Daily indices, rainfall contrast and onset dates of the four regional models, compared with the inputs of the learning chain | Repository only |
| `indices/charger.py`, `indices/indices.py` | Functions used by `construire_tables.py`: reading of the box means, formulas of the indices, five-day running mean | |
| `indices/era5_comparable.py` | ERA5 indices with the levels, weights, grid and boxes used for the models | ERA5 monthly means |
| `indices/aew_era5.py` | ERA5 wave-activity index | ERA5 six-hourly meridional wind |
| `tableaux_et_tests/moyenne_S6b.py` | Last column of Table S6b | Repository only |
| `tableaux_et_tests/tableau_S12.py` | Table S12 | Repository only |
| `tableaux_et_tests/s13_definitif.py`, `aew_niveaux.py` | Section S13 | ERA5 fields |
| `tableaux_et_tests/perm500.py`, `perm500_bilan.py` | Table S14 | Repository only |

Scripts that need only the repository can be run directly, for example `python3 calcul_final/tableaux_et_tests/tableau_S12.py`, which writes its table in the current folder. Two of them take arguments. `moyenne_S6b.py` needs the path of `essais_ml` and writes `tableau_S6b_moyenne.csv` in its `resultats/` folder. `perm500.py` needs a seed, a number of permutations and the name of the output file:

```bash
python3 calcul_final/tableaux_et_tests/moyenne_S6b.py essais_ml
python3 calcul_final/tableaux_et_tests/perm500.py 101 250 permutations_500_serie_a.csv
python3 calcul_final/tableaux_et_tests/perm500.py 202 250 permutations_500_serie_b.csv
```

## Onset index and onset date

The onset index (`pr_index`, the rainfall contrast of the article) is the difference between the standardised rainfall indices of the Sahelian band (7.5°–20°N) and the Guinean band (0°–7.5°N), between 10°W and 10°E (Sijikumar et al., 2006; Fontaine and Louvet, 2006; Diallo et al., 2014). Band-mean rainfall is averaged with a five-day running mean before standardisation, so each daily value of the index is a pentad mean. The mean and standard deviation of each band are taken over 1 May–30 September 1989–2005. The future periods use the values of the historical run.

The regional onset is defined as the first day, starting from 1 May, on which the difference between the standardised Sahelian and Guinean rainfall indices is positive and remains positive on average over four consecutive running pentads, I(t) to I(t + 3). In `source_dates.csv` it is the column `day_mean4`. It is also the series `NN` of `donnees/dates_reference.csv` for CHIRPS and the method `RAW` for the regional models.

`source_dates.csv` also gives `first_available`, the day of year of 1 May, and `positive_at_start`, which flags a positive index on 1 May. In `criteria.csv` and `rules_pooled.csv`, `mean4` is the definition of the article and `calendar` the same dates with 1 May counted as day 121 in every year.

## Reading the result tables

- `Target=NN` is the CHIRPS series of onset dates used in the article. `BRUT` is another copy of this series, with a one-day difference in 1998 and in 1999. The chain still reads it, and the article does not use it. Both are in `donnees/dates_reference.csv`. `controle_pluie.py` recomputes the dates from the rainfall contrast and checks that they match.
- `MLP_previous` is the estimator called Initial MLP in the article.
- `Model` is one of the four regional models or `ENSEMBLE`, the arithmetic mean of the four.
- Periods `eval` and `hist` cover 1989–2005. The codes `2050` and `2100` stand for 2036–2065 and 2071–2100.
- In the tables, `WAM_u`, `WAM_v`, `Shear` and `GradT` are the indices called U, V, S and Gₜ in the article.
- A change is the mean of the future period minus the mean of the historical run of the same simulation and method. A positive value is a later onset.

| File | Use in the article |
|---|---|
| `metrics.csv`, `predictions.csv` | Scores and annual series of the withheld years (Table 3, Figures 5 and 6, Tables S4a–S4c and S8e) |
| `convergence.csv`, `full.csv` | Convergence warnings (Section S3) and networks selected for transfer (Table S2) |
| `historical.csv`, `changes.csv`, `omit_model.csv`, `omit_year.csv` | Historical statistics, future changes and their sensitivity (Figure 8, Tables 4, S8a, S8b and S9) |
| `source_dates.csv` | Onset date of every season (Figure 5, Tables S1, S4c, S8d and S8e) |
| `criteria.csv`, `rules_pooled.csv` | Number of dated seasons and mean dates (Table S1) |
| `agreement.csv`, `matrix.csv`, `onset_corr.csv`, `internal_associations.csv` | Figures 3 and 4, Figure S1 and Tables S6a–S6c |
| `exposure_summary.csv`, `circulation.csv` | Indices outside the training range and circulation shifts (Tables 4, S7a, S7b and S8c) |
| `shap.csv`, `shap_audit.csv`, `trees_shap.csv`, `ridge_terms.csv` | Contributions (Table 4, Figures 7 and 9, Figures S3 and S4, Table S10) |
| `offset_transfer.csv` | Transfer of the mean correction (Table S8a) |
| `poids_reseaux.csv` | Largest weight of each refitted network, and input and output of the tanh unit of RACMO22T (Section 3.4) |
| `internal_test.csv`, `internal_fit.csv` | Test on each model's own rainfall dates (Table S11) |
| `sensibilite/` | Predictions and scores of the two sensitivity tests (Section S12) |
| `tableau_S12.csv` to `tableau_S15.csv`, `tableau_S15b.csv`, `tableau_S6b_moyenne.csv` | Tables S12, S14 and S15, Section S13, ridge rows in the last block of Table S9 and last column of Table S6b |

## Licence

Scripts: MIT (`LICENSE`). Data files produced by the authors: CC BY 4.0 (`LICENSE-DATA.md`).

## Contact

Alioune Badara Sarr, sarr.aliounesarr.aliounebadara@gmail.com
