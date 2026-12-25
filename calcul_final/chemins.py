"""Paths used by the scripts of calcul_final. This is the only file to edit.

Files of the repository are located from the position of this file.
The raw data (CORDEX-Africa output, ERA5 fields) are not redistributed. The scripts
read them from DISQUE, the data disk used for the article (/mnt/disque2).
To use another folder, set the environment variable WAM_ONSET_DISQUE.
"""
import os
from pathlib import Path

# ---- inside the repository
DEPOT = Path(__file__).resolve().parents[1]
ESSAIS = DEPOT / 'essais_ml'                       # learning chain, its inputs and its results
RESULTATS = ESSAIS / 'resultats'                   # result tables (CSV) and figures
ERA5_CSV = DEPOT / 'calcul_final' / 'era5'         # ERA5 indices (CSV)
INDICES = DEPOT / 'calcul_final' / 'indices'
MOYENNES = DEPOT / 'calcul_final' / 'moyennes_zones'   # daily box means of the four regional models (16 CSV)

# ---- raw data, outside the repository
DISQUE = Path(os.environ.get('WAM_ONSET_DISQUE', '/mnt/disque2'))

# Daily box means written by indices/extraire_indices_cordex.py :
#   <root>/indices_cordex/<RCM>/<experiment>/<variable>/*.csv  and  <root>/indices_cordex/aew/<RCM>_<experiment>.csv
# Several roots can be given in WAM_ONSET_INDICES, separated by the path separator of the system.
RACINES_INDICES = [Path(p) for p in os.environ.get('WAM_ONSET_INDICES', str(DISQUE)).split(os.pathsep)]

# ERA5, monthly means on pressure levels and at 2 m (Copernicus Climate Data Store)
ERA5_UV_MENSUEL = DISQUE / 'era5_mensuel_u_v_200_850.nc'              # u and v at 200 and 850 hPa
ERA5_U_MENSUEL = DISQUE / 'era5' / 'ERA5_wind_u.nc'                   # u at 500, 600 and 850 hPa
ERA5_T_MENSUEL = DISQUE / 'era5' / '868e893d5ec1c683bdbc32fa30c6ca3e.nc'   # t at 850 and 925 hPa
ERA5_T2M_MENSUEL = DISQUE / 'era5' / 'era5_t2m.nc'                    # 2-m temperature

# ERA5, meridional wind at 500 and 850 hPa every six hours, March to July
ERA5_V_6H = [DISQUE / 'era5_v6h', DISQUE / 'era5_mars_juillet']
