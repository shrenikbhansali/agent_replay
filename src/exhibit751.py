"""Install the current program library and memory before updating the model. No game scores."""
import sqlite3,sys,os,functools,collections,time
import held665 as prev
from held665 import ROOT,Path,hx,sha,put,load,cold,fit,lib,t,panel,data,cur,choose,gen,CAP
OUT=ROOT/'results/program/751'
DOC=ROOT/'notes/751_pre.md'
VIEWS=('D','R')
POLICIES=('VX','VM','VL')
def config(m,s,v='VX'):
    assert m in ('olmo1','olmo7')and v in POLICIES
    p,=list((fit.OUT/m/s/v).glob('*/checked.json'))
    return prev.conf(m,s,v+':'+p.parent.name)
def pins(a):
    sig=prev.pins(a)
    for p in (Path(__file__),Path(prev.__file__),DOC):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def path(a):return OUT/a.m/(a.order+'.json')
def entries(order,i):
    assert i in range(1,6)
    items=sum([prev.public(order,j)[32:]for j in range(i+1)],[])
    assert all(set(x)=={'obs','menu','q','case'}for x in items)
    assert len(items)==len({x['case']for x in items})==84*(i+1)
    return items
def label(x):return x['call'].split(' | ')[0]
def material(order,i):
    bank,mem,_=fit.state(order,i)
    users=entries(order,i)
    assert not {x['case']for x in users}&{x['key']for x in mem}
    assert len(set(label(x)for x in mem))==len(bank)==i+1
    assert all(label(x)in fit.state(order,x['at'])[0]and (not x['at']or label(x)not in fit.state(order,x['at']-1)[0]) for x in mem)
    pool=[dict(key=x['case'],q=x['q'],places=data.scene(x['obs']))for x in users]
    prompts={};routes={};near={};retained={x['key']for x in mem}
    norm=data.lessons.norm
    for x in mem+pool:
        u=x['key'];assert u not in routes
        candidates=mem if u not in retained else [y for y in mem if y['key']!=u and norm(y['q'])!=norm(x['q'])]
        hits=choose.rank(x,candidates,'L')
        assert len(hits)==3 and all(y['key']!=u for y in hits)
        assert u not in retained or all(norm(y['q'])!=norm(x['q'])for y in hits)
        routes[u]={};near[u]=[y['key']for y in hits]
        for v in VIEWS:
            msg=cold.message(x,bank,hits if v=='R'else [])
            k=hx(msg);assert prompts.setdefault(k,msg)==msg
            routes[u][v]=k
    assert len(routes)==len(mem)+len(users)
    index=dict(prompts=hx(prompts),routes=hx(routes),bank=hx(bank),memory=hx(mem),near=hx(near),cases=hx(users),
               n=len(users),checks=len(mem),distinct=len(prompts))
    return prompts,routes,bank,mem,near,index
def assess(tr,a):
    baseline,_,ref,used,_=prev.queries(a)
    ledgers=[];toks=[];cost={}
    for i in range(1,6):
        msgs,plan,reg,mem,near,index=material(a.order,i)
        engine=choose.Decoder(reg);engine.init(tr)
        for g in prev.cohort(a.order,i)[32:]:
            u=g['case']
            assert near[u]==used[str(i)]['live'][u]
            for v,name in zip(VIEWS,('plain','live'),strict=True):
                key=plan[u][v]
                assert key==ref[str(i)][name][u]and msgs[key]==baseline[str(i)][key]
        tokens={k:len(gen.prepare(tr,m))for k,m in msgs.items()}
        assert max(tokens.values())+CAP<=3950
        ledgers.append(index)
        toks.append(dict(total=sum(tokens.values()),length=max(tokens.values()),digest=hx(tokens)))
    for v in POLICIES:
        b=config(a.m,a.order,v);p=fit.dest(b)/b.fits[v]/'checked.json'
        r=load(p);assert r['job']==b.fits[v]and len(r['charges'])==6
        cost[v]=[x['budget']for x in r['charges']]
        if v!=POLICIES[0]:
            for x,y in zip(cost[v],cost[POLICIES[0]],strict=True):
                for label in ('old','sequence','identity','steps','slots','memory','inventory','outputs'):
                    assert x[label]==y[label],(v,label)
    return dict(ledger=ledgers,tokens=toks,bills=cost)
def main(m):
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    tr=panel.FixedSize(t.tokenizer(m))
    proofs=[]
    for s in '123':
        a=config(m,s);sig=pins(a);evidence=assess(tr,a)
        assert sig==pins(a)
        proofs.append((a,dict(job=job,model=m,order=s,pins=sig,**evidence)))
        print(m,s,sum(x['distinct']for x in evidence['ledger']),[x['checks']for x in evidence['ledger']],
            max(x['length']for x in evidence['tokens']),round(time.monotonic()-tic,2),flush=True)
    tr.check()
    for a,proof in proofs:
        assert not path(a).exists()
        print('checked',put(path(a),proof))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
