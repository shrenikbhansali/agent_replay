"""Paired admission effects and prefix curves. Promoted reports only."""
from pathlib import Path
import os,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rank2.expansion_check import validate,read,OUT,DIR,PRIMARY,ALL

def plot(target):
    assert validate()==read(OUT)
    d=read(DIR/'expansion_assessment.json')
    p=d['panels'];w=d['summary']['five']['statistics']
    def path(policy,field='value'):
        return 100*np.mean([p[k]['profiles'][policy][field] for k in PRIMARY],axis=0)
    obs,corrected,best=path('Pair'),path('PairOffset'),path('Pair','oracle')
    for y,key in [(obs,''),(corrected,'PairOffset/'),(best,'Oracle/')]:
        assert np.allclose(y[[0,3,-1]],[w[key+k]['estimate'] for k in 'HSA'])
    plt.rcParams.update({'font.size':8.25,'font.family':'DejaVu Sans','pdf.fonttype':42,
                         'axes.linewidth':.6,'xtick.labelsize':7.5,'ytick.labelsize':7.5})
    ink='#132b3b';muted='#496575';red='#ad3819';green='#08766d';grid='#dbe3e5'
    f=plt.figure(figsize=(7.05,2.87),facecolor='white')
    a=f.add_axes([.064,.174,.375,.658]);b=f.add_axes([.689,.174,.285,.658])
    for x in [a,b]:
        x.tick_params(axis='both',length=0,colors=muted,pad=3)
        for spine in x.spines.values():spine.set_visible(False)
    for x,y,title in [(.012,.932,'a    Answers accepted across five tasks'),
                      (.525,.932,'b    What changes from four to twenty?')]:
        f.text(x,y,title,weight='bold',color=ink,fontsize=8.7)
    a.set_xlim(.6,20.45);a.set_ylim(61,96)
    a.set_xticks([1,4,8,12,16,20]);a.set_yticks([65,75,85,95])
    a.set_yticklabels(['65%','75%','85%','95%'])
    a.grid(axis='y',color=grid,lw=.5)
    a.axvline(4,color='#9aadb4',lw=.8,dashes=(1.8,2.5))
    a.set_xlabel('Candidates in historical order',color=ink,labelpad=5)
    for v,color,name,dash,marker,dy in [
        (best,green,'Any accepted answer','-','^',-2.8),
        (corrected,ink,'Judge + system offsets','--','s',2.5),
        (obs,red,'Raw judge','-','o',-2.3)]:
        a.plot(np.arange(1,21),v,ls=dash,color=color,lw=1.45,solid_capstyle='round')
        a.plot([4,20],v[[3,-1]],color=color,ls='none',marker=marker,ms=4.7,mew=.7,mec='white')
        a.text(19.8,v[-1]+dy,name,va='center',ha='right',color=color,fontsize=7.7)
        a.text(20.85,v[-1],f'{v[-1]:.1f}',color=color,ha='left',va='center',fontsize=7.45,weight='bold')
    b.set_xlim(-30,10);b.set_ylim(-.6,8.72)
    b.set_xticks([-30,-20,-10,0,10]);b.set_xticklabels(['−30','−20','−10','0','+10'])
    b.set_yticks([])
    b.grid(axis='x',color=grid,lw=.5)
    b.axvline(0,color=ink,lw=.8)
    b.set_xlabel('Change in acceptance (points)',color=ink,labelpad=5)
    labels=['Five tasks','BBH','KOR-Bench','FinQA','MedQA','Knights & Knaves','HumanEval','MBPP']
    rows=[8.03,6.72,5.64,4.56,3.48,2.4,.98,-.10]
    for j,(k,r,label) in enumerate(zip(['five']+ALL,rows,labels)):
        z=w['S-A'] if j==0 else p[k]['statistics']['S-A']
        v=-z['estimate'];lo,hi=-np.array(z['ci'])[::-1]
        color=ink if j==0 else red if j<=5 else muted
        b.plot([lo,hi],[r]*2,color=color,lw=1.16)
        b.plot([v],[r],color=color,marker='D' if j==0 else 'o',ms=5 if j==0 else 4.1,
               mec=color,mew=.85,mfc=color if j<=5 else 'white')
        b.text(-31.7,r,label,ha='right',va='center',color=ink if j<=5 else muted,
               fontsize=7.5,weight='bold' if not j else 'normal')
        if j==0:b.text(v-2.8,r,f'{v:.2f}'.replace('-','−'),va='center',ha='right',fontsize=7.5,
                       weight='bold',color=ink)
    for r in (7.39,1.65):b.plot([-52,10],[r]*2,color='#aebfc7',lw=.54,clip_on=False)
    target.mkdir(exist_ok=True,parents=True)
    f.savefig(target/'expansion.pdf',metadata={'CreationDate':None,'ModDate':None})
    f.savefig(target/'expansion.png',dpi=184)
    plt.close(f)
    print('PASS',len(ALL),len(best))
if __name__=='__main__':plot(Path(os.environ.get('RANK_PRIVATE','rank2/figures')))
