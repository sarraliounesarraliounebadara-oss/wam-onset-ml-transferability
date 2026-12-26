#!/usr/bin/env python3
"""Onset dates of the standardised rainfall contrast: rule of the article and alternative criteria.
Use Python stdlib plus numpy and libnetcdf, no interpolation or date imputation.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
from netcdf_indices import read_nc
import numpy as np
from calendar import isleap
from datetime import datetime,timedelta
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from io import BytesIO
import csv,math,re,argparse
ROOT=Path(__file__).resolve().parent
models=['CANRCM4','HIRHAM5','RACMO22T','RCA4']
periods=['eval','hist','rcp45_2050','rcp85_2050','rcp45_2100','rcp85_2100']
def series(z,f):
    arr=np.loadtxt(BytesIO(z.read(f)),skiprows=1)
    return {int(y):v for y,v in arr}
def yds(x,a):
    k='time' if 'time' in x else 'valid_time'
    u,epoch=a[k]['units'].split(' since ')
    cal=a[k].get('calendar','standard')
    days=x[k]/{'days':1,'hours':24,'seconds':86400}[u]
    d=datetime.fromisoformat(epoch)
    if cal in ['365_day','noleap']:
        base=365*d.year+datetime(2001,d.month,d.day).timetuple().tm_yday-1
        t=np.floor(days+base).astype(int)
        return t//365,t%365+1,cal
    assert cal in ['standard','gregorian','proleptic_gregorian']
    dates=[d+timedelta(days=float(q)) for q in days]
    return np.array([s.year for s in dates]),np.array([s.timetuple().tm_yday for s in dates]),cal
def from_may(x,year,doy,cal,yr):
    """Days of one season, from 1 May, and the contrast on these days."""
    first=121+int(cal not in ['365_day','noleap'] and isleap(int(yr)))
    use=(year==yr)&(doy>=first)
    return doy[use],x['pr_index'][use]
def save(out,name,rows):
    with (out/(name+'.csv')).open('w',newline='',encoding='utf-8') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def first(d,mask):
    return int(d[np.argmax(mask)]) if np.any(mask) else np.nan
def rules(d,v):
    win=np.lib.stride_tricks.sliding_window_view
    assert np.isfinite(v).all() and (np.diff(d)==1).all()
    z=win(v,4);pos=(z[:,0]>0)&(z.mean(1)>0)
    run=win(v,20)
    crit=(run>0).all(1)
    first20=first(d,crit)
    a=first(d,pos)
    return dict(first_pos=first(d,v>0),day_mean4=a,day_all4=first(d,(z>0).all(1)),day_all20=first20,
        day_fourpentads=first(d,(run.reshape(-1,4,5).mean(-1)>0).all(1)),
        days_diff=first20-a,first_available=int(d[0]),positive_at_start=int(v[0]>0))
def file_data(arc,filename,folder):
    f=folder/'weather.nc'
    blob=arc.read(filename);f.write_bytes(blob)
    return read_nc(f)
def main(out):
    out.mkdir(exist_ok=True,parents=True)
    src=ROOT/'donnees'
    dates=[]
    ref0=np.genfromtxt(src/'dates_reference.csv',delimiter=',',skip_header=1)
    obs={k:{int(r[0]):r[j] for r in ref0 if np.isfinite(r[j])} for j,k in [(1,'NN'),(2,'BRUT'),(3,'ERA5')]}
    with TemporaryDirectory() as tmp,ZipFile(src/'onset_brut.zip') as raw,ZipFile(src/'indices_finals.zip') as z:
        for m,p in [('CHIRPS','eval'),('ERA5','eval')]+[(m,p) for m in models for p in periods]:
            path='indices_finals/'+(m.lower()+'_std.nc' if m not in models else m+'_'+p+'_indices.nc')
            x,a,g=file_data(z,path,Path(tmp))
            year,doy,cal=yds(x,a)
            ref=obs['BRUT'] if m=='CHIRPS' else obs['ERA5'] if m=='ERA5' else series(raw,'onset_brut/'+m+'/onset_brut_'+p+'.txt')
            assert set(ref)<=set(year)
            n=0
            for yr,ar in sorted(ref.items()):
                d,q=from_may(x,year,doy,cal,yr)
                # One value per day from 1 May to 30 September (ERA5: 29 or 30 September).
                assert len(q) in ([152,153] if m=='ERA5' else [153]) and d[0] in [121,122] and d[-1]==d[0]+len(q)-1,(m,p,yr,d)
                w=rules(d,q)
                # The dates read by the learning chain are those of the rule of the article.
                if m in models+['ERA5']:assert w['day_mean4']==ar,(m,p,yr)
                if m=='CHIRPS':assert w['day_mean4']==obs['NN'][yr],yr
                dates.append(dict(model=m,period=p,year=yr,**w));n+=1
            print(m,p,n,flush=True)
    save(out,'source_dates',dates)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,default=ROOT/'nouveau_calcul')
    main(a.parse_args().out)
