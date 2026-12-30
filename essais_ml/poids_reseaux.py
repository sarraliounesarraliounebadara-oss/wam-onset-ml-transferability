#!/usr/bin/env python3
"""Poids des reseaux finaux et saturation du neurone tanh de RACMO22T (article, section 3.4).
Reajuste le MLP imbrique sur les 17 saisons EVAL, avec la configuration retenue dans full.csv, les deux graines et la
normalisation de bilan.py, puis l'applique a EVAL, a HIST et aux quatre cas futurs. Une ligne par modele, graine et periode.
MaxAbsWeight : plus grand poids en valeur absolue, toutes couches confondues, pour des entrees et des dates normalisees.
Estimate : date moyenne de la periode pour cette graine. Les dates de l'article sont la moyenne des deux graines.
MinAbsInput et MaxAbsInput : entree du neurone cache en valeur absolue, pour les reseaux a un seul neurone.
MinAbsTanh : plus petite sortie en valeur absolue si l'activation est tanh. Une valeur de 1 indique la saturation.
N'ecrit que poids_reseaux.csv. Aucun autre resultat n'est touche.
Usage : python3 poids_reseaux.py --out resultats"""
import argparse,warnings
from pathlib import Path
from test_mlp_nested import GRID,SEEDS
from validation import load_all,MODELS,P,ROOT
import numpy as np,pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

def main(out):
    obs,inputs,*_=load_all(ROOT/'donnees');y=obs['NN'];mu,sd=y.mean(),y.std();lig=[]
    full=pd.read_csv(out/'full.csv');full=full[(full.Target=='NN')&(full.Limit==2000)].set_index('Model')
    hist=pd.read_csv(out/'historical.csv');hist=hist[(hist.Target=='NN')&(hist.Mode=='annual')&(hist.Method=='Nested_MLP')].set_index('Model').HIST_mean
    for m in MODELS:
        arch,alpha,act=GRID[int(full.loc[m,'Config'])];X={p:inputs[m,p].mean(axis=1) for p in P};s=StandardScaler().fit(X['eval'])
        for seed in SEEDS:
            net=MLPRegressor(hidden_layer_sizes=arch,alpha=alpha,activation=act,solver='lbfgs',tol=.001,max_iter=2000,random_state=seed)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',ConvergenceWarning);net.fit(s.transform(X['eval']),(y-mu)/sd)
            w=max(float(np.abs(c).max()) for c in net.coefs_)
            for p in P:
                q=s.transform(X[p]);u=np.abs(q@net.coefs_[0][:,0]+net.intercepts_[0][0]) if arch==(1,) else None
                lig.append(dict(Model=m,Architecture=str(arch),Alpha=alpha,Activation=act,Seed=seed,MaxAbsWeight=w,Period=p,
                    Estimate=net.predict(q).mean()*sd+mu,MinAbsInput=np.nan if u is None else u.min(),MaxAbsInput=np.nan if u is None else u.max(),
                    MinAbsTanh=np.tanh(u).min() if u is not None and act=='tanh' else np.nan))
    d=pd.DataFrame(lig);d.to_csv(out/'poids_reseaux.csv',index=False)
    e=d[d.Period=='hist'].groupby('Model').Estimate.mean()
    print('Largest difference with the HIST means of historical.csv: %.1e day'%max(abs(e[m]-hist[m]) for m in MODELS))
    print(d[d.Period=='hist'].drop(columns='Period').to_string(index=False,float_format=lambda v:'%.4f'%v))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'resultats');main(p.parse_args().out)
