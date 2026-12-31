"""Finite example with 4 judges. Directly draw each literal position and outcome."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle
from rank2.sharp_game import FOUR,verify,layout,orders,parse

def draw(target):
    verify(FOUR,True)
    ink='#132b3b';muted='#496575';rust='#ad3819';green='#08766d';grid='#dfebec'
    plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','pdf.fonttype':42})
    names='ABCD'
    f=plt.figure(figsize=(7.02,2.06))
    a=f.add_axes([0,0,1,1])
    a.axis('off');a.set_xlim(0,702);a.set_ylim(0,206)
    def label(x,y,name,**opts):
        attr=dict(va='center',ha='center',color=ink)
        a.text(x,y,name,**(attr|opts))
    def block(x,y,w,h,c):
        a.add_patch(Rectangle((x-w/2,y-h/2),w,h,fc=c,ec='none'))
    for x,t in [(10,'a   Assign names to slots'),(250,'b   Judge A’s picks'),(461,'c   Successes in 20 groups')]:
        label(x,190,t,ha='left',weight='bold',fontsize=8.65)
    for x in [237,445]:a.plot([x,x],[16,168],color='#b6c8cc',lw=.6)
    def wins(s,ranking):
        return np.array([int(min(g,key=ranking.index)<12) for g in layout(s)]).reshape(5,4)
    rank=next(orders(FOUR[0],True))
    for t,s in enumerate(FOUR[:2]):
        base=66+110*t
        label(base,160,'Layout '+names[t],weight='bold')
        for i,row in enumerate(parse(s)):
            for j,v in enumerate(row):
                x,y=base+(j-1.5)*23,135-23*i
                color=rust if v>=12 else (green if v<4 else grid)
                block(x,y,21.5,21.5,color)
                label(x,y,format(v,'x'),color=ink if color==grid else 'white',fontsize=7.8)
        y=137-65*t
        z=wins(s,rank)
        label(264,y-8,names[t],weight='bold')
        for i,r in enumerate(z):
            for j,v in enumerate(r):
                x=286+i*25+j%2*10
                a.add_patch(Circle((x,y-j//2*11),4,fc=green if v else 'white',ec=green if v else rust,lw=.75))
        label(428,y-7,str(z.sum()),weight='bold',fontsize=9.2)
    for i in range(5):label(291+25*i,160,str(i+1),fontsize=7.4,color=muted)
    label(428,160,'Σ',color=muted)
    label(122,37,'Judge A ranks 0–3 first, then',fontsize=7.45)
    label(122,17,'the failures c–f, then 4–b.',fontsize=7.45)
    label(341,31,'4 groups × 5 rounds',fontsize=7.35)
    for x,txt,c in [(275,'accepted',green),(351,'rejected',rust)]:
        a.add_patch(Circle((x,102),4,fc=green if c==green else 'white',ec=c,lw=.75))
        label(x+9,102,txt,ha='left',fontsize=7.2)
    for j,s in enumerate(FOUR):
        x=554+j*40
        label(x,147,names[j],weight='bold')
        for i,d in enumerate(FOUR):
            y=122-i*25
            v=int(wins(d,next(orders(s,True))).sum())
            if j==0:label(518,y,names[i],weight='bold')
            block(x,y,38,23,green if v==19 else grid)
            label(x,y,str(v),weight='bold' if v==19 else 'normal',color='white' if v==19 else ink)
    label(612,167,'Judge',color=muted,fontsize=7.5)
    label(480,85,'Layout',rotation=90,color=muted,fontsize=7.5)
    label(585,16,'Every pair meets once.',fontsize=7.6)
    for suffix in ('pdf','png'):
        f.savefig(Path(target)/('groups.'+suffix),dpi=210,**({'metadata':{'CreationDate':None}} if suffix=='pdf' else {}))
    plt.close(f)
if __name__=='__main__':draw(sys.argv[1])
