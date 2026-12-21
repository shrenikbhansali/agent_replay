"""Rebuild the ALFWorld and numbered-menu comparisons from locked aggregate scores."""
from pathlib import Path
from support import fmt
import hashlib,json
HERE=Path(__file__).resolve().parent
def build(plt,pal,rows,item,save):
    cold,warm,ink,muted,line=pal
    def read(tag,table):
        src=HERE.parents[1]/'results/program'/tag
        data=table+'.csv'
        assert hashlib.sha256((src/data).read_bytes()).hexdigest()==json.loads((src/'checked.json').read_bytes())['files'][table]
        return rows(tag+'/'+data)
    def store(name,values):
        (HERE/'tables'/(name+'.tex')).write_text('\n'.join(' & '.join(v)+r'\\'for v in values)+'\n')
    def ci(s):return [fmt(s['value'],2),'['+', '.join(fmt(s[k],2)for k in ('lo','hi'))+']']
    fig=plt.figure(figsize=(3.22,2.24))
    axis=fig.add_axes([.25,.175,.72,.68])
    axis.set_xticks([40,50,60,70])
    axis.set_xlim(37,74)
    axis.set_ylim(-.53,6.65)
    axis.set_xlabel('Incoming game success (%)',labelpad=3,fontsize=8)
    axis.set_yticks([6,5,4,2,1,0],['7B    B','M','A','1B    B','M','A'])
    for lab in [axis.get_yticklabels()[i] for i in [0,3]]:lab.set_weight('bold')
    axis.tick_params(length=0,pad=3,labelsize=7.8)
    axis.grid(axis='x',color=line,lw=.63,zorder=0)
    axis.axhline(3,color=line,lw=.8,zorder=0)
    results=[];num=[]
    for i,b in enumerate(('7','1')):
        root='787/olmo'+b+'/123'
        means=read(root,'means')
        contrasts=read(root,'effects')
        for j,v in enumerate(('B','M','A')):
            x,y=[100*float(item(means,group='incoming',view=w,arm=v)['win'])for w in ('D','R')]
            h=6-4*i-j
            axis.plot([x,y],[h+.17,h-.17],lw=1.3,color=muted,zorder=2)
            for val,offset,shape,color,label in [(x,.17,'s',cold,'Direct'),(y,-.17,'o',warm,'With examples')]:
                axis.plot(val,h+offset,marker=shape,color=color,markeredgecolor='white',markeredgewidth=.45,
                     ms=5.7,ls='',zorder=4,label=label if i+j==0 else None)
        for label,c in [('A vs. M','A-M'),('V vs. U','V-U'),('Adjusted','role'),('F vs. P','F-P')]:
            y=item(contrasts,group='incoming',contrast=c,view='R-D',metric='win')
            results.append([b+'B'if c=='A-M'else'',label,*ci(y)])
        menu=read('797/olmo'+b+'/main','effects')
        z=item(menu,group='earlier',contrast='I-D.deploy',metric='win')
        num.append([b+'B',*ci(z)])
    axis.legend(ncol=2,bbox_to_anchor=(.36,1.01),loc='lower center',frameon=False,
                columnspacing=1.0,handletextpad=.1,borderaxespad=.05,fontsize=8)
    save(fig,'housecredit')
    store('housecredit',results);store('numbermenu',num)
    one=read('756/olmo1/123','effects')
    assert fmt(item(one,variant='VX',group='incoming',measure='substitution')['value'],2)=='17.70'
