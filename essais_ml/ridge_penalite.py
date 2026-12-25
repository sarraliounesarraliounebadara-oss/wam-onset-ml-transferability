#!/usr/bin/env python3
"""Tableau S15 : regression ridge annuelle selon le choix de la penalite.
fixed : alpha = 1 (reglage de l'article). mlp_grid : alpha choisi par validation imbriquee parmi les valeurs du reseau.
wide_grid : meme choix, grille etendue. L'erreur interne est la MAE des 15 autres annees ; les egalites suivent l'ordre de la grille.
N'ecrit que tableau_S15.csv et tableau_S15_choix.csv. Aucun autre resultat n'est touche.
Usage : python3 ridge_penalite.py --out resultats"""
import argparse,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from alternatives import load_all,season,MODELS,P,ROOT
G={'fixed':[1.],'mlp_grid':[.1,.5,1.,5.,10.],'wide_grid':[.1,.5,1.,5.,10.,50.,100.,500.,1000.]}
F=['rcp45_2050','rcp45_2100','rcp85_2050','rcp85_2100']
def fit(X,y,a,Q):
    m,s=X.mean(0),X.std(0);r=Ridge(alpha=a).fit((X-m)/s,y-y.mean());return y.mean()+r.predict((Q-m)/s)
def choix(X,y,g):
    if len(g)==1:return g[0]
    e=[np.mean([abs(fit(np.delete(X,i,0),np.delete(y,i),a,X[i:i+1])[0]-y[i]) for i in range(len(y))]) for a in g];return g[int(np.argmin(np.round(e,10)))]
def main(out):
    r=load_all(ROOT/'donnees');obs=[x for x in r if isinstance(x,dict) and 'NN' in x][0]
    inp=[x for x in r if isinstance(x,dict) and (MODELS[0],'eval') in x and np.ndim(x[MODELS[0],'eval'])>=2][0];y=np.asarray(obs['NN'],float)
    lig=[];ch=[]
    for k,g in G.items():
        ev={};me={}
        for m in MODELS:
            X={p:np.asarray(season(inp[m,p])).reshape(-1,7) for p in P};q=[]
            for i in range(17):
                A,b=np.delete(X['eval'],i,0),np.delete(y,i);a=choix(A,b,g);ch.append(dict(Setting=k,Model=m,Split=1989+i,alpha=a));q.append(fit(A,b,a,X['eval'][i:i+1])[0])
            a=choix(X['eval'],y,g);ch.append(dict(Setting=k,Model=m,Split='full',alpha=a));ev[m]=np.array(q);me[m]={p:fit(X['eval'],y,a,X[p]).mean() for p in ['hist']+F}
        ev['ENSEMBLE']=np.mean([ev[m] for m in MODELS],0);me['ENSEMBLE']={p:np.mean([me[m][p] for m in MODELS]) for p in ['hist']+F}
        for m in MODELS+['ENSEMBLE']:
            e=ev[m];lig.append(dict(Setting=k,Model=m,MAE=abs(e-y).mean(),SD_ratio=e.std()/y.std(),hist_bias=me[m]['hist']-y.mean(),**{p:me[m][p]-me[m]['hist'] for p in F}))
    pd.DataFrame(lig).to_csv(out/'tableau_S15.csv',index=False);pd.DataFrame(ch).to_csv(out/'tableau_S15_choix.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'resultats');main(p.parse_args().out)
