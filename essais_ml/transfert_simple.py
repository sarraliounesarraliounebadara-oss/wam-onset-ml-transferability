#!/usr/bin/env python3
"""Transfer check with no circulation-based predictor.
The constant calibration is estimated from complete EVAL after the 17 held-out
evaluations. It never uses HIST to estimate the transferred offset. A different
HIST-centred offset, present in the legacy sensitivity, is labelled explicitly.
"""
from pathlib import Path
import argparse,csv,math,statistics as st
MODELS=['CANRCM4','HIRHAM5','RACMO22T','RCA4']
PERIODS=['rcp45_2050','rcp45_2100','rcp85_2050','rcp85_2100']
def close(a,b):
    if not math.isclose(a,b,abs_tol=1.e-9,rel_tol=0.):raise AssertionError((a,b))
def main(path):
    def read(name):
        with (path/(name+'.csv')).open() as f:return list(csv.DictReader(f))
    def save(name,cols,rows):
        with (path/(name+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(cols.split());w.writerows(rows)
    dates=read('source_dates')
    y=[float(r['day_mean4'])for r in dates if r['model']=='CHIRPS']
    assert len(y)==17
    rain={}
    for m in MODELS:
        for p in ['eval','hist']+PERIODS:
            a=sorted((int(r['year']),float(r['day_mean4']))for r in dates if r['model']==m and r['period']==p)
            start,n=(1989,17) if p in ['eval','hist'] else (2036 if p.endswith('2050')else 2071,30)
            assert [r[0]for r in a]==list(range(start,start+n))
            rain[m,p]=[v for year,v in a]
    change=read('changes');proj={(r['Method'],r['Model'],r['Period']):float(r['delta'])for r in change if r['Target']=='NN' and r['Mode']=='annual'}
    idx=read('circulation');rows=[];details=[];diffs=[];coupling=[]
    for m in MODELS+['ENSEMBLE']:
        models=[m]if m in MODELS else MODELS
        def series(k):return [st.mean(i)for i in zip(*(rain[model,k]for model in models),strict=True)]
        ev=series('eval');hi=series('hist');a=st.mean(y)-st.mean(ev)
        mapped=[z+a for z in hi];bias=st.mean(mapped)-st.mean(y);close(bias,st.mean(hi)-st.mean(ev))
        close(st.stdev(mapped),st.stdev(hi))
        loo=[q+(sum(y)-y[i]-sum(ev)+q)/16 for i,q in enumerate(ev)]
        scores=read('metrics')
        ref=next(r for r in scores if r['Target']=='NN' and r['Mode']=='annual' and r['Model']==m and r['Method']=='Offset')
        close(float(ref['MAE']),st.mean([abs(v-z)for v,z in zip(loo,y)]))
        rows.append((m,st.mean(ev),st.mean(hi),a,st.mean(mapped),bias,st.stdev(mapped),st.mean(y)-st.mean(hi)))
        for p in ['hist']+PERIODS:
            start=1989 if p=='hist' else 2036 if p.endswith('2050') else 2071
            q=series(p)
            details.extend((m,p,start+i,v,a,v+a) for i,v in enumerate(q))
            if p=='hist':continue
            base=st.mean(q)-st.mean(hi)
            v=st.mean([z+a for z in q])-st.mean(mapped)
            close(base,proj['RAW',m,p]);close(v,base)
            close(proj['Offset',m,p],base)
            if not (base>0 and proj['Ridge',m,p]<0 and abs(proj['Nested_MLP',m,p])<.001): print('CONTROLE NON VERIFIE',m,p,'RAW %.2f Ridge %.2f MLP %.4f'%(base,proj['Ridge',m,p],proj['Nested_MLP',m,p]))
            diffs.append((m,p,base,v,proj['Ridge',m,p],proj['Nested_MLP',m,p],proj['ExtraTrees',m,p],base-proj['Ridge',m,p]))
        if m=='ENSEMBLE':continue
        for feat in ['AEJ','TEJ','AEW','WAM_u','WAM_v','Shear','GradT']:
            def r(p):
                return next(z for z in idx if z['Model']==m and z['Period']==p and z['Predictor']==feat)
            coupling.append([m,feat,r('eval')['r_CHIRPS'],r('eval')['r_RAW'],r('hist')['r_RAW']])
    # The onset rule is applied symmetrically in both experiments and CHIRPS.
    # This sensitivity recomputes only the fixed offset, without neural refitting.
    date_tests=read('start_date')
    checkrows=[]
    for rule in ['May','June']:
        target=[float(z[rule]) for z in date_tests if z['Model']=='CHIRPS' and z['Period']=='eval']
        assert len(target)==17 and all(map(math.isfinite,target))
        for m in MODELS+['ENSEMBLE']:
            group=[m] if m!='ENSEMBLE' else MODELS
            def values(p):
                v=[float(z[rule]) for z in date_tests if z['Model'] in group and z['Period']==p]
                assert len(v)==len(group)*17 and all(map(math.isfinite,v))
                return v
            te=values('eval');th=values('hist')
            c=st.mean(target)-st.mean(te)
            h=st.mean([v+c for v in th])
            residual=h-st.mean(target)
            close(residual,st.mean(th)-st.mean(te))
            if rule=='May':close(residual,next(z[5] for z in rows if z[0]==m))
            if m=='ENSEMBLE':
                d=next(z for z in read('start_summary') if z['Period']=='eval')
                close(residual,-float(d['delta_'+rule]))
            checkrows.append((m,rule,st.mean(target),st.mean(te),st.mean(th),c,h,residual))
    save('offset_window','Model Start CHIRPS RawEval RawHist EvalOffset AdjustedHist BiasHist',checkrows)
    save('offset_transfer','Model RawEval RawHist EvalOffset AdjustedHist BiasHist SDHist HistCentredOffset',rows)
    save('offset_transfer_series','Model Period Year RAW EvalOffset Adjusted',details)
    save('paired_methods','Model Period RAW TransferredOffset Ridge MLP ExtraTrees RAW_minus_Ridge',diffs)
    save('internal_associations','Model Predictor EVAL_CHIRPS EVAL_RAW HIST_RAW',coupling)
    print('HIST after applying a constant EVAL offset')
    for r in rows:print(r[0],' '.join('%+.4f'%z for z in r[1:]))
    print('Ensemble contrasts',[(r[1],round(r[-1],5)) for r in diffs if r[0]=='ENSEMBLE'])
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'nouveau_calcul')
    main(a.parse_args().out)

