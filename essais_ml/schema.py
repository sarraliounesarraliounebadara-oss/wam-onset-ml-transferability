#!/usr/bin/env python3
"""Figure 1 du manuscrit : cadre conceptuel de l'étude, tracé en matplotlib.
Aucune donnée n'est lue. Exécution : python3 schema.py [--out resultats/figures]
"""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path as Trace

# Même police et mêmes couleurs que figures.py.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'ps.fonttype':42,
                     'savefig.dpi':390,'text.color':'#122636'})
ink='#112d42';blue='#007394';rust='#b84e22';purple='#765296';teal='#05836c';grey='#6d7b86'
fill={'phys':'#e6f2f5','eval':'#e4f1ee','rain':'#f7e9e2','circ':'#efe9f4','q':'#ffffff','miss':'#f4f5f6'}
edge={'phys':blue,'eval':teal,'rain':rust,'circ':purple,'q':ink,'miss':grey}

W,H=6.6,6.95
fig=plt.figure(figsize=(W,H))
ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,W);ax.set_ylim(0,H);ax.axis('off')

def box(x,y,w,h,title,body='',kind='phys',ec=None,ls='-',tfs=7.9,bfs=7.2,tc=None):
    """Boîte arrondie : titre en gras puis texte courant, centrés horizontalement."""
    e=ec or edge[kind]
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.06',
                 fc=fill[kind],ec=e,lw=0.9,ls=ls,zorder=2))
    if body:
        nb=body.count('\n')+1
        th=tfs/72*1.25;bh=nb*bfs/72*1.2;gap=0.045
        top=y+h/2+(th+gap+bh)/2
        ax.text(x+w/2,top,title,ha='center',va='top',fontsize=tfs,fontweight='bold',color=tc or e,zorder=3)
        ax.text(x+w/2,top-th-gap,body,ha='center',va='top',fontsize=bfs,linespacing=1.2,color='#1d2d38',zorder=3)
    else:
        ax.text(x+w/2,y+h/2,title,ha='center',va='center',fontsize=tfs,fontweight='bold',color=tc or e,zorder=3)
    return dict(x=x,y=y,w=w,h=h)
def L(b,f=.5):return (b['x'],b['y']+b['h']*f)
def R(b,f=.5):return (b['x']+b['w'],b['y']+b['h']*f)
def T(b):return (b['x']+b['w']/2,b['y']+b['h'])
def B(b):return (b['x']+b['w']/2,b['y'])
def arrow(p,q,color=ink,ls='-',lw=0.9,cs='arc3'):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=8.5,lw=lw,color=color,ls=ls,
                 connectionstyle=cs,shrinkA=1,shrinkB=1,zorder=1.5))
def route(pts,color=ink,lw=0.9):
    """Liaison à angles droits qui passe par les points donnés et se termine par une flèche."""
    ax.add_patch(FancyArrowPatch(path=Trace(pts,[Trace.MOVETO]+[Trace.LINETO]*(len(pts)-1)),arrowstyle='-|>',mutation_scale=8.5,
                 lw=lw,color=color,fc=color,joinstyle='miter',capstyle='butt',zorder=1.5))
def band(y,h,letter,title,sub=None):
    ax.add_patch(FancyBboxPatch((0.06,y),W-0.12,h,boxstyle='round,pad=0,rounding_size=0.08',
                 fc='none',ec='#c5d0d6',lw=0.8,zorder=0))
    ax.text(0.17,y+h-0.09,'('+letter+')  '+title,ha='left',va='top',fontsize=8.9,fontweight='medium',color='#0a2e47')
    if sub:ax.text(0.17,y+h-0.31,sub,ha='left',va='top',fontsize=7.2,color=grey)

# (a) Contrôles physiques de l'onset régional et indices retenus.
band(4.83,2.06,'a','Physical controls on the regional onset')
ax.add_patch(FancyBboxPatch((0.2,4.96),4.0,1.58,boxstyle='round,pad=0,rounding_size=0.07',
             fc='#f6fafb',ec='#b9cdd5',lw=0.7,zorder=1))
bw,bh=1.86,0.56
c1=box(0.29,5.88,bw,bh,'Continental heating','Sahara–Guinea thermal\ncontrast $G_t$')
c2=box(2.25,5.88,bw,bh,'Low-level inflow','850-hPa wind\ncontrasts $U$ and $V$')
c3=box(0.29,5.24,bw,bh,'Jets and shear','AEJ (600 hPa), TEJ (200 hPa)\nshear contrast $S$')
c4=box(2.25,5.24,bw,bh,'Synoptic disturbances','African easterly wave\nproxy (700 hPa)')
ax.text(2.2,5.08,'sampled by seven April–June indices (Table 2)',ha='center',va='center',fontsize=7.0,style='italic',color=grey)
tg=box(4.5,5.3,1.94,0.9,'Regional onset','northward shift of the\nrain belt from the Guinea\ncoast to the Sahel',kind='rain')
arrow((4.2,5.75),L(tg,.5),lw=1.3)

# (b) Évaluation sous forçage de réanalyse.
band(2.67,2.06,'b','Evaluation under reanalysis forcing (EVAL, 1989–2005)')
y0=3.74;hh=0.64;y1=3.01;hb1=0.52
e1=box(0.22,y0,1.0,hh,'ERA-Interim','drives the\nfour RCMs',kind='eval')
e2=box(1.39,y0,1.16,hh,'Seven indices','April–June\nmeans',kind='eval')
e3=box(2.72,y0,1.36,hh,'Estimators','nested MLP, ridge,\nExtra Trees',kind='eval')
e4=box(4.25,y0,1.16,hh,'Estimated onset','for the withheld\nyear (Fig. 6),\nwith SHAP (Fig. 7)',kind='eval',tfs=7.5,bfs=6.7)
q1=box(5.58,y0,0.86,hh,'Q1','Lower MAE than\nclimatology?\n(Table 3)',kind='q',bfs=6.7)
for a,b in [(e1,e2),(e2,e3),(e3,e4),(e4,q1)]:arrow(R(a),L(b))
er=box(1.39,y1,1.16,hb1,'ERA5 indices','biases and links\n(Figs 3–4, S1)',kind='phys',tfs=7.5,bfs=6.8)
ob=box(2.72,y1,1.36,hb1,'CHIRPS onset','training target\nand verification',kind='rain',tfs=7.5,bfs=6.8)
cl=box(4.25,y1,1.16,hb1,'Climatology','mean CHIRPS date\nof 16 training years',kind='rain',tfs=7.5,bfs=6.8)
arrow(T(er),B(e2),color=blue)
arrow(T(ob),B(e3),color=rust)
arrow(R(ob),L(cl),color=rust)
# Q1 reçoit la climatologie et, pour la vérification, la date CHIRPS de l'année exclue.
bout=y0-0.014
route([R(cl),(5.84,R(cl)[1]),(5.84,bout)],color=rust)
route([B(ob),(B(ob)[0],2.84),(6.18,2.84),(6.18,bout)],color=rust)
ax.text((B(ob)[0]+6.18)/2,2.84,'CHIRPS date of the withheld year',ha='center',va='center',fontsize=6.8,color='#1d2d38',
        bbox=dict(fc='white',ec='none',pad=1.8),zorder=3)

# (c) Transfert sous forçage GCM, sans recalibrage.
band(0.06,2.5,'c','Transfer under GCM forcing without recalibration',
     'HIST 1989–2005, RCP4.5 and RCP8.5 in 2036–2065 and 2071–2100')
yr,yk,hb=1.56,0.82,0.5
g=box(0.22,yk,0.92,yr+hb-yk,'GCM','drives the\nsame RCMs',kind='eval',ec=ink,tc=ink)
r1=box(1.32,yr,1.42,hb,'Simulated rainfall','Sahel–Guinea contrast',kind='rain',tfs=7.5,bfs=6.9)
r2=box(2.92,yr,1.52,hb,'Rainfall-based date','RAW (Fig. 5) and constant\nEVAL offset (Table S9c)',kind='rain',tfs=7.5,bfs=6.7)
k1=box(1.32,yk,1.42,hb,'Seven indices','April–June means',kind='circ',tfs=7.5,bfs=6.9)
k2=box(2.92,yk,1.52,hb,'Fitted estimators','circulation-based date',kind='circ',tfs=7.5,bfs=6.9)
dd=box(4.62,yk,0.88,yr+hb-yk,'ΔDOY','future minus\nown HIST\nmean\n(Fig. 8)',kind='q',bfs=6.9)
q3=box(5.64,1.09,0.8,0.7,'Q3','Same sign and\nsimilar\nmagnitude?',kind='q',bfs=6.8)
q2=box(1.32,0.16,1.42,0.5,'Q2','Within EVAL ranges?\n(Table S7a)',kind='q',bfs=6.8)
sh=box(2.92,0.16,1.52,0.5,'SHAP','contributions\n(Fig. 9)',kind='circ',ls=(0,(3,2)),tfs=7.5,bfs=6.8)
ry=yr+hb/2;ky=yk+hb/2
arrow((g['x']+g['w'],ry),(r1['x'],ry),color=rust);arrow((g['x']+g['w'],ky),(k1['x'],ky),color=purple)
arrow(R(r1),L(r2),color=rust);arrow(R(k1),L(k2),color=purple)
arrow((r2['x']+r2['w'],ry),(dd['x'],ry),color=rust);arrow((k2['x']+k2['w'],ky),(dd['x'],ky),color=purple)
arrow(R(dd),L(q3))
arrow(B(k1),T(q2),color=purple,lw=0.75);arrow(B(k2),T(sh),color=purple,lw=0.75)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'resultats'/'figures')
    out=a.parse_args().out;out.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','png']:fig.savefig(out/f'Concept.{ext}',bbox_inches='tight',pad_inches=.05)
    print(out/'Concept.png')
