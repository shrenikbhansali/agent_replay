"""Cross versions of W, H, M. The three-way response and the value of deploying each change are distinct."""
import sqlite3,os,sys,collections,itertools
import trend564 as analysis
from trend564 import ROOT,Path,hx,load,sha,put,np,DS,FIELDS,View
DOC=ROOT/'notes/565_pre.md'
OUT=ROOT/'results/program/565'
POINTS=('000','600','060','006','660','606','066','666')
def contrasts(states):
    assert set(states)==set(POINTS)
    def f(groups):
        k=''.join('6'if q in groups else'0'for q in 'WHM')
        return states[k]
    isolated={v:f(v)-f('')for v in 'WHM'}
    cond={v:f('WHM')-f('WHM'.replace(v,''))for v in 'WHM'}
    pair={i+j:f(i+j)-f(i)-f(j)+f('')for i,j in ('WH','WM','HM')}
    gain=f('WHM')-f('')
    deviation=gain-sum(isolated.values())
    triple=deviation-sum(pair.values())
    assert np.allclose(triple,f('WHM')-f('WH')-f('WM')+f('W')-pair['HM'])
    credit={v:np.zeros_like(gain,dtype=float)for v in 'WHM'}
    for order in itertools.permutations('WHM'):
        for j,v in enumerate(order):credit[v]+=(f(order[:j+1])-f(order[:j]))/6
    assert np.allclose(sum(credit.values()),gain)
    items=dict(total=gain,nonadditive=deviation,three=triple)
    for kind,table in [('single',isolated),('last',cond),('pair',pair),('shapley',credit)]:
        for name,x in table.items():items[kind+'_'+name]=x
    return items
def synthetic():
    values=np.arange(3*len(FIELDS),dtype=float).reshape(3,-1)/7
    z={k:values*(1+2*(k[0]=='6')+3*(k[1]=='6')+4*(k[2]=='6')+5*(k[:2]=='66')+6*(k=='666'))for k in POINTS}
    t=contrasts(z)
    for key,n in [('total',20),('nonadditive',11),('pair_WH',5),('pair_WM',0),('pair_HM',0),
                        ('single_W',2),('last_W',13),('three',6),('shapley_W',6.5),('shapley_H',7.5),('shapley_M',6)]:
        assert np.allclose(t[key],n*values),(key,n)
def read(m,order,extended=False):
    draw='1';ledger,pins=analysis.receipts(m,draw,order,'UG')
    view=View(m,draw,order)
    view.read('base','--D','000',baseline=True)
    for v in 'UG':
        earlier='600060006'if v=='U'else'600060'
        for points in (earlier,'660066606','444555666'):
            view.read(v,2*v+'D',points,True)
        ending='G'if v=='U'else'U'
        view.read(v+'other',v+ending+'D','666')
        if extended:
            for k in 'PZCQS':view.read(v+k,2*v+k,'666')
    return view,ledger,pins
def run(m,order,scope):
    synthetic();assert scope in ('cube','extended')
    view,ledger,pins=read(m,order,scope=='extended')
    arrays,keys,frames,seen=analysis.ordered(view.tables)
    attr,_=analysis.truth()
    domains={};effects={};groups=[];direct=[];within=[]
    for d in DS:
        features={};display={}
        contrast={'zero':np.zeros_like(arrays['base'][d])}
        for arm in 'UG':
            states={k:arrays['base'if k=='000'else'U006'if k=='006'else arm+k][d]for k in POINTS}
            for k,x in states.items():display[arm+k]=x
            terms=contrasts(states)
            for tag,y in terms.items():contrast[arm+'_'+tag]=y
            match=states['666'];other=arrays[arm+'other'][d]
            contrast[arm+'_fit']=match-other
            display[arm+'other']=other
            if scope=='extended':
                for k in 'PZCQS':
                    ref=arrays[arm+k][d]
                    display[arm+k]=ref
                    contrast[arm+'_vs_'+k]=match-ref
            for j,case in enumerate(keys[d]):
                within.append(dict(domain=d,arm=arm,case=case,**{n:float(v[j,0])for n,v in terms.items()}))
        contrast['match']=(contrast['U_fit']+contrast['G_fit'])/2
        contrast['G_vs_U']=display['G666']-display['U666']
        contrast['G_vs_U_warmhelper']=display['G600']-display['U600']
        for tag in ('three','nonadditive','shapley_W','shapley_H','shapley_M'):
            contrast['G_vs_U_'+tag]=contrast['G_'+tag]-contrast['U_'+tag]
        effects[d]=contrast;domains[d]=display
    comparisons=[(k,'zero')for k in effects['home']if k!='zero']
    for d in DS:assert set(effects['home'])==set(effects[d])
    for level in (False,True):
        intervals=analysis.differences(effects,comparisons,analysis.plans(attr,keys,level),'6','level'if level else'main')
        for row in intervals:
            row['contrast']=row['contrast'].removesuffix('-zero')
            if not level and row['metric']=='win'and row['domain']=='mean'and row['contrast']in (
                'U_total','G_total','match','G_vs_U','U_nonadditive','G_nonadditive','U_three','G_three'):
                print(row['contrast'],*(round(100*row[k],3)for k in ('estimate','lo','hi')))
        groups.extend(intervals)
    table=analysis.totals(domains,'6')
    target=OUT/m/order/scope
    analysis.store(target,dict(cells=table,contrasts=groups,individual=within),view,
                   dict(learning=ledger,locks=pins,frames=frames,definition=sha(DOC),script=sha(Path(__file__))))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':synthetic();print('verified')
    else:run(*sys.argv[1:])
