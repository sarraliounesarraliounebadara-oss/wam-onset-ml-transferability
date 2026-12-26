#!/usr/bin/env python3
"""Tableau S15b : sensibilite de la regression ridge annuelle (alpha = 1) a la date CHIRPS de 1990.
Start = June : dates obtenues quand la recherche commence le 1er juin (meme regle, meme contraste de pluie).
Pour CHIRPS, seule la date de 1990 change. Omitted : depart au 1er mai, une annee EVAL retiree a la fois,
la meme dans les quatre modeles. RAW : dates de pluie de chaque simulation pour les deux departs.
MAE : annees EVAL retirees une a une, contre les dates CHIRPS du meme depart. MAE_training_mean : meme score
pour la moyenne des 16 autres dates. Les changements sont en jours, periode future moins HIST.
N'ecrit que tableau_S15b.csv. Aucun autre resultat n'est touche.
Usage : python3 ridge_sensibilite.py --out resultats"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from alternatives import load_all,season,MODELS,P,ROOT,years_for
from controle_pluie import file_data,yds,rules
F=['rcp45_2050','rcp45_2100','rcp85_2050','rcp85_2100']
def fit(X,y,Q):
    m,s=X.mean(0),X.std(0);r=Ridge(alpha=1.).fit((X-m)/s,y-y.mean());return y.mean()+r.predict((Q-m)/s)
def dates(ar,tmp,m,p):
    path='indices_finals/'+('chirps_std.nc' if m=='CHIRPS' else m+'_'+p+'_indices.nc')
    x,aa,g=file_data(ar,path,Path(tmp));year,doy,cal=yds(x,aa);d={'May':[],'June':[]}
    for yr in years_for(p):
        j=doy[year==yr];v=x['pr_index'][year==yr]
        d['May'].append(rules(j,v)['day_mean4']);d['June'].append(rules(j[31:],v[31:])['day_mean4'])
    return {k:np.asarray(v,float) for k,v in d.items()}
def main(out):
    r=load_all(ROOT/'donnees');obs=[x for x in r if isinstance(x,dict) and 'NN' in x][0]
    inp=[x for x in r if isinstance(x,dict) and (MODELS[0],'eval') in x and np.ndim(x[MODELS[0],'eval'])>=2][0]
    X={m:{p:np.asarray(season(inp[m,p])).reshape(-1,7) for p in P} for m in MODELS};lig=[]
    with TemporaryDirectory() as tmp,ZipFile(ROOT/'donnees'/'indices_finals.zip') as ar:
        y=dates(ar,tmp,'CHIRPS','eval');raw={(m,p):dates(ar,tmp,m,p) for m in MODELS for p in ['hist']+F}
    assert np.array_equal(y['May'],np.asarray(obs['NN'],float))
    def rows(method,start,omitted,ch,mae=None,ref=np.nan):
        ch['ENSEMBLE']={p:np.mean([ch[m][p] for m in MODELS]) for p in F}
        for m in MODELS+['ENSEMBLE']:
            lig.append(dict(Method=method,Start=start,Omitted=omitted,Model=m,MAE=np.nan if mae is None else mae[m],MAE_training_mean=ref,**ch[m]))
    def changes(A,b):
        c={}
        for m in MODELS:
            h=fit(A(m),b,X[m]['hist']).mean();c[m]={p:fit(A(m),b,X[m][p]).mean()-h for p in F}
        return c
    for s in ['May','June']:
        rows('RAW',s,'',{m:{p:raw[m,p][s].mean()-raw[m,'hist'][s].mean() for p in F} for m in MODELS})
    for s in ['May','June']:
        t=y[s];ev={m:np.array([fit(np.delete(X[m]['eval'],i,0),np.delete(t,i),X[m]['eval'][i:i+1])[0] for i in range(17)]) for m in MODELS}
        ev['ENSEMBLE']=np.mean([ev[m] for m in MODELS],0);ref=np.mean([abs(np.delete(t,i).mean()-t[i]) for i in range(17)])
        rows('Ridge',s,'',changes(lambda m:X[m]['eval'],t),{m:abs(ev[m]-t).mean() for m in ev},ref)
    for i in range(17):
        rows('Ridge','May',str(1989+i),changes(lambda m:np.delete(X[m]['eval'],i,0),np.delete(y['May'],i)))
    pd.DataFrame(lig).to_csv(out/'tableau_S15b.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'resultats');main(p.parse_args().out)
