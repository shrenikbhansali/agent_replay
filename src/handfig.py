"""Vector figures for the agent manuscript, from verified aggregate tables only."""
from skills_fig import ROOT,P,D,F,plt,save,Line2D,Rectangle,read,take,panel,floating,T,R,B,INK,SEAM,SLATE
import numpy as np,sys,os
from pathlib import Path
os.environ['SOURCE_DATE_EPOCH']='1797465600'
cells=[(s,d)for d in 'hm'for s in '17']
names=['1B  HF','7B  HF','1B  MM','7B  MM']
def grab(name):return read('graphs',name)
def ind(data,k='contrast'):return {r[k]:r for r in data}
def txt(ax,x,y,s,color=INK,size=7,bold=False,align='left',**kw):
    ax.text(x,y,s,ha=align,va='center',fontsize=size,fontweight='bold'if bold else'normal',color=color,**kw)
def iv(ax,row,y,c,kind='',r=4.6,offset=1.):
    val,low,high=[100*float(row[k])for k in ('mean',kind+'low',kind+'high')]
    ax.plot([low,high],[y,y],lw=1.3,color=c,solid_capstyle='round',zorder=4)
    ax.plot([val],[y],marker='o',ms=r,mfc=c,mec='white',mew=.52,zorder=5)
    return val
def archive():
    # i) 7B HF original stream. ii) Both training and evaluation samples vary.
    stem='gift338_7_7_h_v1'
    raw=grab(stem+'_raw');table=ind(grab(stem+'_summary'),'rule')
    a,b=[int(take(raw,rule='all',source=z)['n'])for z in 'PB']
    common=int(take(raw,rule='both',source='P')['n'])
    equal={int(r['n'])for r in raw if r['rule']=='exclusive'}
    assert equal=={a}and (a,b,common)==(601,667,516)
    f=plt.figure(figsize=(6.68,1.61))
    lhs=f.add_axes([0,0,.561,1])
    lhs.set_xlim(0,3.74);lhs.set_ylim(0,1.61);lhs.axis('off')
    txt(lhs,0,1.52,'a   Which demonstrations reach the next agent?',size=8.35,bold=True)
    txt(lhs,0,1.316,'7B on HF    ·    one try on each of 1,970 requests',SLATE,7.2)
    for x,name in ((0,'Collector'),(.97,'Verified workflows'),(2.91,'Successor')):
        txt(lhs,x,1.034,name,SLATE,7,True)
    scale=1.675/b
    for j,(label,n,c) in enumerate([('Approvals',a,B),('Both outcomes',b,T)]):
        y=.777-.371*j
        txt(lhs,0,y,label,c,6.95,True)
        lhs.add_patch(Rectangle((.97,y-.122),common*scale,.244,facecolor='#e2e9ef',lw=0))
        lhs.add_patch(Rectangle((.97+common*scale,y-.122),(a-common)*scale,.244,facecolor=c,lw=0))
        if n>a:
            lhs.add_patch(Rectangle((.97+a*scale,y-.119),(n-a)*scale,.238,facecolor='white',edgecolor=c,lw=.65,hatch='///'))
        txt(lhs,.97+.5*common*scale,y,str(common)+' shared',INK,6.9,False,'center')
        txt(lhs,.97+.5*(common+a)*scale,y,str(a-common),'white',6.65,True,'center')
        lhs.annotate('',(2.865,y),(2.68,y),arrowprops={'arrowstyle':'-|>','color':SLATE,'lw':.85,'shrinkA':0,'shrinkB':0})
        val=100*float(table['exclusive']['PB'[j]])
        txt(lhs,2.958,y,f'{val:.2f}%',c,8.55,True)
    txt(lhs,0,.064,'Each successor learns only from 601 approvals. Hatching marks 66 held out.',SLATE,6.44)
    f.add_artist(Line2D([.565,.565],[.023,.973],color=SEAM,transform=f.transFigure,lw=.85))
    rhs=f.add_axes([.665,.18,.286,.58]);floating(rhs)
    rhs.axvline(0,lw=.8,color=SLATE,ls=(0,(2,2)));rhs.grid(axis='x',color=SEAM,lw=.42)
    rhs.set_ylim(-.55,3.55);rhs.set_xlim(-2,8)
    rhs.set_yticks(range(4),labels=names[::-1])
    rhs.set_xticks([-2,0,2,4,6,8])
    for j,(s,d) in enumerate(cells):
        r=ind(grab(f'orders344_{s}_{d}_8_groups'))['length']
        c=T if d=='h'else B
        v=iv(rhs,r,3-j,c,'both_')
        txt(rhs,8.35,3-j,f'{v:+.1f}',c,6.85,True)
    f.text(.584,.915,'b   Does it transfer across streams?',fontsize=8.3,weight='bold')
    f.text(.584,.793,'Gain in points, matched count and length',color=SLATE,fontsize=7.05)
    save(f,'hand-archive')
def reach():
    f,(a,b)=plt.subplots(1,2,figsize=(6.11,1.57),gridspec_kw=dict(wspace=.26,width_ratios=[1.08,1]))
    for ax in (a,b):floating(ax);ax.grid(axis='x',color=SEAM,lw=.48);ax.set_ylim(-.54,3.54)
    a.set_yticks(range(4),names[::-1]);b.set_yticks([])
    a.set_xlim(0,44);a.set_xticks([0,10,20,30,40])
    b.set_xlim(-3.5,3.5);b.set_xticks(range(-3,4,1));b.axvline(0,lw=.8,color=SLATE,ls=(0,(2,2)))
    panel(a,'a   A closer match is possible','Squared error / squared target norm (%)')
    panel(b,'b   Does a closer match help?','Separate minus common practice, in points')
    for j,(s,d) in enumerate(cells):
        stem=f'proj356_{s}_{d}';rows=ind(grab(stem+'_summary'),'key')
        ax=rows['B_joint'];bx=rows['B_separate']
        high,low=[100*float(r[k])/float(r['norm2'])for r,k in [(ax,'lower'),(bx,'distance2')]]
        assert high>low
        y=3-j
        a.plot([low,high],[y,y],color='#92aab8',lw=1.9)
        for x,c,mark,delta,align in [(low,B,'s',-.85,'right'),(high,T,'o',.85,'left')]:
            a.plot([x],[y],marker=mark,ms=4.7,mfc=c,mec='white',mew=.45)
            txt(a,x+delta,y,f'{x:.1f}',c,6.65,True,align)
        t=ind(grab(stem+'_groups'))['B_separate_vs_B_joint']
        iv(b,t,y,R if float(t['mean'])<0 else B)
    a.legend([Line2D([],[],ls='',marker=m,color=c,ms=4.7)for m,c in [('s',B),('o',T)]],
        ['Separate upper bound','Common lower bound'],loc='upper center',bbox_to_anchor=(.5,-.101),ncol=2,handletextpad=.18,columnspacing=.7,fontsize=6.7)
    save(f,'hand-reach')
def sql():
    f,ax=plt.subplots(figsize=(3.08,1.57));floating(ax)
    ax.set_xlim(0,60);ax.set_xticks([0,15,30,45,60]);ax.set_ylim(-.55,3.82);ax.grid(axis='x',color=SEAM,lw=.55)
    ax.set_yticks([.62,2.73],labels=['7B','1B'])
    for i,m in enumerate('17'):
        x=ind(read('spider/learn348/teach354',f'run354_7_4_{m}_3541/groups'))
        for j,(k,c) in enumerate([('base','#758899'),('old_best',B),('Ball',T)]):
            v=100*float(x[k]['mean']);y=3.35-2.1*i-.61*j
            ax.barh(y,v,height=.49,color=c);txt(ax,v+1.05,y,f'{v:.1f}',c,6.85,True)
    ax.legend([Rectangle((0,0),1,1,color=c)for c in ('#758899',B,T)],
        ['Initial','Any of four','After training'],loc='upper center',bbox_to_anchor=(.5,1.207),ncol=3,handlelength=1,handletextpad=.37,columnspacing=.94,fontsize=6.9)
    ax.set_xlabel('Questions solved by execution (%)',fontsize=7.2)
    save(f,'hand-sql')
def choice():
    f,(a,b)=plt.subplots(1,2,figsize=(5.95,1.69),gridspec_kw=dict(wspace=.3))
    for ax in [a,b]:
        floating(ax);ax.axvline(0,color=INK,ls=(0,(2,2)),lw=.7)
        ax.set_ylim(-.5,3.5);ax.grid(axis='x',color=SEAM,lw=.5)
    panel(a,'a   The same lessons, two learners','Joint list minus request sampling, in points')
    panel(b,'b   Which skill changes?','Contributions to the overall difference')
    a.set_yticks(range(4),names[::-1]);b.set_yticks([])
    a.set_xlim(-14,11);b.set_xlim(-19,11)
    a.set_xticks([-10,-5,0,5,10]);b.set_xticks([-15,-10,-5,0,5,10])
    for j,(s,d)in enumerate(cells):
        rows=grab(f'roles361_{d}_diff')
        def get(metric='joint',seed='avg'):
            return take(rows,learner=s,metric=metric,left='B_common',right='request',seed=str(seed))
        c=B if s=='1'else T;y=3-j
        iv(a,get(),y,c)
        for seed,mark in zip(range(3581,3584),('1','2','3')):
            a.scatter([100*float(get(seed=seed)['mean'])],[y-.235],s=13,marker='|',color=c,lw=.85)
        for k,off,co in [('by_nodes',.12,T),('by_path',-.12,R)]:
            iv(b,get(k),y+off,co,r=4)
    b.legend([Line2D([],[],marker='o',lw=1.1,color=c,ms=3.5)for c in [T,R]],['Tool selection','Connecting tools'],loc='upper center',
        bbox_to_anchor=(.5,-.12),ncol=2,fontsize=6.8,handlelength=1.2,handletextpad=.55,columnspacing=1.)
    save(f,'hand-choice')
if __name__=='__main__':
    for k in sys.argv[1:]or ['archive','reach','sql','choice']:globals()[k]()
