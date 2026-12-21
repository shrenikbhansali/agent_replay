"""Paired changes on the same six partitions. Build on a Slurm CPU node."""
from cl_memory_fig import *
def frame(axis):
    axis.grid(axis='y',color=GRID,linewidth=.52,zorder=-10)
    axis.set_axisbelow(True)
    for name,v in axis.spines.items():v.set_visible(name=='bottom')
    axis.tick_params(axis='y',length=0,pad=2)
    axis.tick_params(axis='x',length=0,pad=4)
def textbar(ax,n,title,note):
    ax.text(0,1.23,n+'   '+title,weight='bold',fontsize=8,ha='left',va='bottom',transform=ax.transAxes)
    ax.text(0,1.08,note,color=SUB,fontsize=6.8,ha='left',va='bottom',transform=ax.transAxes)
def visual(m='olmo7',label=''):
    fig,axes=plt.subplots(1,3,figsize=(6.74,1.48),gridspec_kw={'width_ratios':[1,1,1.43]})
    fig.subplots_adjust(left=.052,right=.992,bottom=.19,top=.905,wspace=.39)
    rows=read('calls_'+m+'/calls_split')
    r=[v for v in rows if v['team']=='primary'and v['tool']=='all'and v['kind']=='implicit']
    cost=read('visits/'+m+'/total_splits')
    def get(table,field,method=None):
        def group(k):
            g={int(v['seed']):float(v[field])for v in table if v['stage']==k and (not method or v['method']==method)}
            assert len(g)==6
            return [g[s]for s in sorted(g)]
        return np.array([group('shuffle'),group('familiar')])
    data=[100*get(r,'correct'),get(cost,'mistakes','matching')]
    for j,(ax,values) in enumerate(zip(axes[:2],data)):
        frame(ax)
        textbar(ax,('A','B')[j],('Direct generation','Revised matching')[j],('Correct calls (%)   ↑','Corrections per visit   ↓')[j])
        color=(TEAL,RUST)[j]
        for pair in values.T:
            ax.plot([0,1],pair,'o-',color=SUB,alpha=.55,lw=.75,ms=2.6,clip_on=False)
        av=values.mean(axis=1)
        ax.plot([0,1],av,'o-',lw=2.1,ms=4,color=color,markeredgecolor='white',markeredgewidth=.45)
        for t,y in enumerate(av):
            gap=(.03 if j else 5)
            ax.text(t+(.085 if t else -.085),y,format(y,'.3f'if j else '.1f'),va='center',
                    ha='left' if t else 'right',color=color,weight='bold',fontsize=7.35)
        ax.set_xlim(-.60,1.60);ax.set_xticks([0,1],['Before','After'])
        ax.set_ylim((-.006,.367)if j else(0,65))
        ax.set_yticks([0,.1,.2,.3]if j else[0,20,40,60])
    ax=axes[-1];textbar(ax,'C','What counts as evidence?','Corrections per visit before practice   ↓')
    a=read('visits/responses_'+m+'/scores_mean')
    anon=read('visits/prior/prior')
    lev=np.mean([float(v['optimum'])for v in anon])
    def pick(k):return float(next(v['mistakes']for v in a if v['stage']=='shuffle'and v['source']==k))
    bars=[lev,pick('hard'),pick('override'),pick('log')]
    for i,(label0,val,c)in enumerate(zip(['No link signal','Greedy votes','More probes','Full scores'],bars,[SUB,INDIGO,INDIGO,TEAL])):
        y=3-i
        ax.barh(y,val,height=.52,color=c,linewidth=0)
        ax.text(val+.045,y,format(val,'.3f'),ha='left',va='center',color=c,fontsize=7.05,weight='bold')
        ax.text(-.045,y,label0,ha='right',va='center',fontsize=6.8)
    ax.set_xlim(-1.53,2.39);ax.set_ylim(-.5,3.65)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_position(('data',0))
    for name in ('right','top'):ax.spines[name].set_visible(False)
    ax.set_xticks([]);ax.set_yticks([])
    write(fig,'visitors'+label)
def drift():
    fig,axes=plt.subplots(1,2,figsize=(6.68,1.48))
    fig.subplots_adjust(left=.09,right=.97,bottom=.19,top=.91,wspace=.31)
    for j,m in enumerate(('olmo7','olmo1')):
        ax=axes[j]
        frame(ax)
        textbar(ax,'AB'[j],['OLMo 2 7B','OLMo 2 1B'][j],'Corrections saved by revising other assignments')
        rows=read('visits/revisions/'+m+'/split')
        for h,mark,c in [(20,'o',TEAL),(15,'s',INDIGO)]:
            xs=[0,5,20,50]
            def sample(rate):
                return sorted(float(v['vs_local'])for v in rows if v['method']=='joint'and int(v['held'])==h and float(v['rate'])==rate/100)
            samples=np.array([sample(x)for x in xs])
            assert samples.shape==(4,6)
            ax.plot(xs,samples.mean(1),'-'+mark,color=c,ms=3.75,lw=1.25,label=str(h)+' copies')
            for x,values in zip(xs,samples):
                ax.scatter(np.full(6,x)+(.9 if h==15 else -.9),values,s=3.5,c=c,alpha=.5,linewidth=0)
        ax.axhline(0,lw=.75,c=INK)
        ax.set_xticks(xs,['0','5','20','50%'])
        ax.set_xlim(-2,52);ax.set_ylim(-.27,.49);ax.set_yticks([-.2,0,.2,.4])
        ax.set_xlabel('Probability that each setting changes',fontsize=7)
        ax.legend(loc='upper right',fontsize=6.6,frameon=False,ncol=1,handlelength=1.5,borderaxespad=0)
    write(fig,'visitors_changes')
if __name__=='__main__':
    visual()
    drift()

