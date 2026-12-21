"""Measured correction frequency and order, no parametric fits or prompt-level uncertainty bands."""
from cl_figure import *
from matplotlib.patches import Rectangle
def layout(ax,title,xlab=None,low=0,high=102,steps=(0,25,50,75,100)):
    ax.set_title(title,loc='left',pad=7,fontsize=8.8)
    ax.grid(axis='y',color='#d9e0e3',linewidth=.45);ax.set_axisbelow(True)
    ax.spines['bottom'].set_color('#a6b1b5')
    ax.set_ylim(low,high);ax.set_yticks(steps)
    ax.tick_params(axis='both',labelsize=7)
    ax.tick_params(axis='x',length=2.6,pad=2.8,color='#a6b1b5')
    if xlab:ax.set_xlabel(xlab,labelpad=4,fontsize=7.3)

def panel(ax,x,mu,c,marker,ls='-',lw=1.6):
    ax.plot(x,mu,linestyle=ls,marker=marker,markersize=4.1 if ls=='-'else 3.4,linewidth=lw,
            color=c,markeredgewidth=.6,markerfacecolor='white'if ls!='-'else c,zorder=3)
def timeline():
    freq=records('sparse_olmo1/means',cohort='new',scope='all')
    time=records('calendar_olmo1/means',weight='request')
    fig,ax=plt.subplots(1,3,figsize=(6.75,2.23),gridspec_kw=dict(width_ratios=[1.39,1.,1.]))
    fig.subplots_adjust(left=.077,right=.99,top=.746,bottom=.225,wspace=.282)
    layout(ax[0],'a    Supervised changes','Changes in 12,288 requests')
    layout(ax[1],'b    Unrelated lists','Phases since changes')
    layout(ax[2],'c    Empty background','Phases since changes')
    ax[0].set_ylabel('Paired correction (%)',labelpad=3)
    doses=[0,4,16,64,256,1024,2304];xd=np.arange(len(doses))
    marks=['o','s']
    ax[0].set_xticks(xd,['0','4','16','64','256','1,024','2,304'])
    ax[0].tick_params(axis='x',labelsize=6.45)
    ax[0].set_xlim(-.31,6.47)
    for axis in ax[1:]:
        axis.set_xticks(range(4));axis.set_xlim(-.23,3.26)
    for ds,c,marker,i in zip(DSETS,COL,marks,[-1,1]):
        q=[get(freq,ds=ds,dose=n)for n in doses]
        a=np.array([[val(row,k)for row in q]for k in ('F_min','F','F_max')])
        ax[0].vlines(xd+i*.048,a[0],a[2],color=c,lw=1,alpha=.5)
        panel(ax[0],xd+i*.048,a[1],c,marker)
        for axis,background in zip(ax[1:],['other','silent']):
            m=[get(time,ds=ds,back=background,term='age'+str(t))for t in range(4)]
            a=np.array([[val(row,k)for row in m]for k in ('F_min','F','F_max')])
            xx=np.arange(4)+i*.048
            axis.vlines(xx,a[0],a[2],color=c,lw=1,alpha=.56)
            panel(axis,xx,a[1],c,marker)
            level=val(get(time,ds=ds,back=background,term='spread'),'F')
            axis.axhline(level,ls=(0,(3,2.2)),lw=1.,color=c,zorder=2)
    handles=[Line2D([0],[0],marker=x,color=c,lw=1.4,markersize=4.4,label=y)for x,c,y in zip(marks,COL,['CLINC150','BANKING77'])]
    handles.extend([Line2D([0],[0],marker='|',markersize=8,lw=0,markeredgewidth=1.2,color=GR,label='Range across splits'),
              Line2D([0],[0],ls=(0,(3,2)),color=GR,lw=1.,label='Interleaved (b, c)')])
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.515,1.018),ncol=len(handles),columnspacing=1.6,handletextpad=.48)
    savefig(fig,'cl_timing')

def chronograph():
    vals=records('calendar_olmo1/means',weight='request')
    fig,axes=plt.subplots(2,2,figsize=(6.75,3.55))
    fig.subplots_adjust(left=.234,right=.964,top=.876,bottom=.12,wspace=.14,hspace=.34)
    for i,d in enumerate(DSETS):
        for j,b in enumerate(['other','silent']):
            ax=axes[i,j]
            data=np.array([[val(get(vals,ds=d,back=b,term='slot%d_time%d'%(row,t)),'F')for t in range(5)]for row in range(1,5)])
            ax.imshow(data,cmap='Blues',vmin=10,vmax=100,aspect='auto')
            for u,v in np.ndindex(data.shape):
                ax.text(v,u,'%.1f'%data[u,v],ha='center',va='center',fontsize=7.8,color='white'if data[u,v]>60 else INK)
            for u in range(4):
                ax.add_patch(Rectangle((u+.54,u-.46),.92,.92,lw=1.6,fc='none',ec='#f5b139'))
            if i==0:ax.set_title(['Unrelated lists','Empty background'][j])
            ax.set_yticks(range(4),['Phase 1','Phase 2','Phase 3','Phase 4']if j==0 else ['']*4)
            ax.set_xticks(range(5),['Initial','1','2','3','4'])
            if j==0:
                ax.set_ylabel(('CLINC150','BANKING77')[i],labelpad=8,fontweight='bold')
            for sp in ax.spines.values():sp.set_visible(False)
    fig.text(.605,.015,'End of training phase',ha='center',fontsize=8)
    savefig(fig,'cl_calendar')

if __name__=='__main__':timeline();chronograph()
