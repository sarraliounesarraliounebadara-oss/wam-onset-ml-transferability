# Tableau S12 : les deux tests de sensibilite fixes avant le calcul final (resultats de robustesse_cibles.py, lance une seule fois).
# Lit les predictions enregistrees, sans aucun nouvel ajustement, et calcule pour chaque case : l'erreur absolue moyenne (MAE),
# le gain sur la climatologie d'entrainement (MAE climatologie - MAE estimateur, positif = meilleur), son intervalle a 95 %
# (10 000 reechantillonnages des 17 annees, memes annees pour les deux erreurs) et la correlation avec CHIRPS.
# Ecrit tableau_S12.csv dans le dossier courant (meme contenu que essais_ml/resultats/tableau_S12.csv).
import numpy as np, pandas as pd
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import chemins as C
D = sys.argv[1] if len(sys.argv) > 1 else str(C.RESULTATS / 'robustesse_cibles') + '/'
p = pd.concat([pd.read_csv(D + 'cases_predictions.csv'), pd.read_csv(D + 'blocs_predictions.csv').assign(Case='BLOCS_M4_AMJ')], ignore_index=True)
e = p.groupby(['Case', 'Year', 'Method'], as_index=False).agg(Observed=('Observed', 'first'), Prediction=('Prediction', 'mean'), n=('Model', 'nunique')).assign(Model='ENSEMBLE')
assert (e.n == 4).all(); p = pd.concat([p, e.drop(columns='n')], ignore_index=True)
rng = np.random.default_rng(5405087); take = rng.integers(0, 17, size=(10000, 17)); L = []
for (c, m), q in p.groupby(['Case', 'Model']):
    w = q.pivot(index='Year', columns='Method', values='Prediction'); y = q.drop_duplicates('Year').set_index('Year').Observed.loc[w.index].to_numpy(); assert len(w) == 17
    ec = np.abs(w['Climatology'].to_numpy() - y)
    for k in ['Climatology', 'Nested_MLP', 'Ridge', 'ExtraTrees', 'RandomForest']:
        v = w[k].to_numpy(); ee = np.abs(v - y); g = (ec - ee)[take].mean(1)
        L.append(dict(Case=c, Model=m, Method=k, MAE=ee.mean(), Gain=ec.mean() - ee.mean(), Gain_p025=np.percentile(g, 2.5), Gain_p975=np.percentile(g, 97.5), r=np.corrcoef(v, y)[0, 1], Better=int((ee < ec).sum())))
t = pd.DataFrame(L); t.to_csv('tableau_S12.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200); pd.set_option('display.float_format', lambda v: '%.2f' % v)
print(t[t.Model == 'ENSEMBLE'].to_string())
s = pd.concat([pd.read_csv(D + 'cases_scores.csv'), pd.read_csv(D + 'blocs_scores.csv')]).merge(t, on=['Case', 'Model', 'Method'], suffixes=('_ref', ''))
print('controle avec les scores enregistres : lignes', len(s), 'ecart max MAE %.2e' % np.abs(s.MAE - s.MAE_ref).max(), 'ecart max r %.2e' % np.abs(s.r - s.r_ref).max())
x = t[(t.Method != 'Climatology')]; print('gains positifs :'); print(x[x.Gain > 0].to_string())
