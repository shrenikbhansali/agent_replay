"""Reproduce household paired-update and tool support studies. Check points against the design identities."""
from pathlib import Path
import hashlib,json
from support import fmt
HERE=Path(__file__).resolve().parent
def build(plt,pal,rows,item,save):
    cold,warm,ink,muted,line=pal
    def read(tag,key):
        src=HERE.parents[1]/'results/program'/tag
        b=json.loads((src/'checked.json').read_bytes())
        fn=src/(key+'.csv')
        assert hashlib.sha256(fn.read_bytes()).hexdigest()==b['files'if 'files'in b else'results'][key]
        return rows(tag+'/'+key+'.csv')
    def emit(key,data):
        (HERE/'tables'/(key+'.tex')).write_text('\n'.join(' & '.join(r)+r'\\'for r in data)+'\n')
    home=[];budget=[];access=[]
    fig,axes=plt.subplots(1,2,figsize=(6.62,2.48),sharey=True)
    fig.subplots_adjust(left=.081,right=.98,bottom=.205,top=.728,wspace=.10)
    for ai,b in enumerate('71'):
        def fetch(n,k='means'):return read(f'{n}/olmo{b}'+('/123'if n==805 else''),k)
        e=fetch(805,'effects')
        for g,c,label in [('incoming','A-M','A vs. M'),('incoming','V-U','V vs. U'),('earlier','A-M','Earlier A vs. M')]:
            v=[item(e,contrast=c,group=g,metric='win',view=h)for h in ['D','R','R-D']]
            assert abs(float(v[1]['value'])-float(v[0]['value'])-float(v[2]['value']))<1.e-9
            home.append([b+'B',label]+[fmt(x['value'])for x in v]+['['+', '.join(fmt(v[2][s])for s in ('lo','hi'))+']'])
        c=fetch(831);axis=axes[ai]
        axis.set(xlim=(0,100),ylim=(-1,63),xticks=[0,25,50,75,100],yticks=[0,15,30,45,60])
        axis.spines['left'].set_visible(False)
        axis.tick_params(length=0,pad=3,labelsize=7.7)
        axis.text(0.,1.035,'OLMo 2  '+b+'B',color=ink,weight='bold',size=8.2,transform=axis.transAxes)
        axis.grid(axis='y',color=line,linewidth=.65)
        axis.axvline(50,lw=.75,c=line,zorder=0)
        if not ai:axis.set_ylabel('Exact calls (%)',size=8)
        axis.set_xlabel('Read budget (% of requests)',size=8)
        for name,fit,timing,color,ls in [('E5 specialist','RE','random',warm,'-'),
                 ('Mixed, random','BE','random',cold,'--'),('Mixed, early reads','BE','early',cold,'-'),
                 ('Direct only','D','direct',muted,':')]:
            if timing=='direct':
                y=[100*float(item(c,group='all',priority='random',p='0.0',fit=fit)['joint'])]*21
            else:y=[100*float(item(c,group='all',priority=timing,p=str(i/20),fit=fit)['joint'])for i in range(21)]
            axis.plot(range(0,101,5),y,ls,c=color,lw=1.65,label=name)
            if fit=='BE':axis.scatter(50,y[10],s=19,facecolor=color if ls=='-'else'white',edgecolor=color,zorder=5)
        if ai==0:fig.legend(*axis.get_legend_handles_labels(),ncol=4,loc='upper center',bbox_to_anchor=(.5,1.02),
                     columnspacing=1.65,handletextpad=.45,handlelength=2.1,fontsize=8,frameon=False)
        for label,fit in [('Specialist','RE'),('Mixed','BE')]:
            y=[item(c,group='all',priority=v,p='0.5',fit=fit)for v in ('early','random','late')]
            assert max(float(x['inputs'])for x in y)-min(float(x['inputs'])for x in y)<1.e-8
            budget.append([b+'B',label,*[fmt(x['joint'],2)for x in y],
                fmt(item(c,group='all',priority='random',p='1.0',fit=fit)['joint'],2)])
        levels=fetch(814)
        for g,label in [('all','All'),('paired_supported','Kept'),('paired_unsupported','Omitted'),('novel','New calls')]:
            a,r=[item(levels,group=g,system=u+'.GE')for u in ('aligned','reverse')]
            diff=item(fetch(814,'effects'),group=g,contrast='alignment.GE',metric='joint')
            assert abs(float(a['joint'])-float(r['joint'])-float(diff['value']))<1.e-8
            access.append([b+'B',label,fmt(a['joint']),fmt(r['joint']),fmt(diff['value']),
                '['+', '.join(fmt(diff[v])for v in ('lo','hi'))+']'])
    emit('synchronous',home)
    emit('budget',budget)
    emit('planned',access)
    save(fig,'availability')

