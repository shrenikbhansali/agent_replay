"""Conditional comparisons using earlier requests with documented availability and a new demonstration."""
import sqlite3,os,sys,math,collections,functools
from pathlib import Path
import route703 as prot
from route703 import ROOT,hx,put,sha,load,engine,release,DS,PLAN,get
from catalogue699 import write
OUT=ROOT/'results/program/714'
DOC=ROOT/'notes/714_pre.md'
STYLES='DRUVWJK'
VER=OUT/'verified.json'
def pins():
    assert load(release.LOCK)['pins']==release.pins()
    files=[DOC,Path(__file__),Path(prot.__file__),Path(engine.__file__),Path(release.__file__),release.LOCK,Path(write.__code__.co_filename)]
    return {str(p.resolve().relative_to(ROOT)):sha(p)for p in files}
@functools.lru_cache(None)
def support(d,f,s):
    menu=get(d,f,s,'menu');vocab={name:i for i,name in enumerate(menu)}
    assert len(vocab)==len(menu)
    doc={}
    for group in prot.steps(d,f,s,'C'):
        for j,x in enumerate(group):
            assert (x['stage']==s)==(j==0)
            k=x['key'];old=get(d,f,x['stage'],'menu')
            assert set(old)<=set(menu)
            origin=tuple(vocab[z]for z in old)
            pos=tuple(sorted(vocab[z]for z in x['target']))
            assert 0<len(pos)<len(origin)and set(pos)<=set(origin)
            assert doc.setdefault(k,(origin,pos))==(origin,pos)
    return doc
def witness(group,doc):
    if len(group)==1:return (),()
    q,p=group
    full,qt=doc[q];prev,pt=doc[p]
    assert len(full)>len(prev)
    a=tuple(sorted(set(pt)-set(qt)))
    b=tuple(sorted(set(qt)-set(prev)))
    assert b and set(b).isdisjoint(pt)
    return a,b
def build(d,f,s):
    plan=prot.steps(d,f,s,'C');doc=support(d,f,s)
    assert plan==prot.steps(d,f,s,'M')
    menus=get(d,f,s,'menu')
    src=[];counts=collections.Counter();sig=[]
    for j,g in enumerate(plan):
        keys=[x['key']for x in g]
        a,b=witness(keys,doc)
        assert len(keys)==len(set(keys))
        if len(keys)==2:
            q,p=g
            assert {menus[k]for k in a}==set(p['target'])-set(q['target'])
            assert {menus[k]for k in b}==set(q['target'])-set(get(d,f,p['stage'],'menu'))
            assert set(p['target']).issubset(get(d,f,p['stage'],'menu'))
            assert set(p['target']).isdisjoint(menus[k]for k in b)
            counts['paired']+=1
            counts['known_absent']+=len(b)
            counts['missing']+=len(menus)-len(doc[keys[1]][0])
        counts['steps']+=1
        counts['eligible']+=int(bool(a and b))
        counts['comparisons']+=len(a)*len(b)
        sig.append((keys,a,b))
        src.append(dict(domain=d,fold=f,stage=s,step=j,n=len(g),ids=hx(keys),origin=len(doc[keys[-1]][0]),
                 roster=len(menus),old_exclusive=len(a),current_exclusive=len(b),pairs=len(a)*len(b)))
    return src,counts,dict(keys=hx(doc),signature=hx(sig))
def extract(v,mat,group,doc):
    import torch
    assert v in STYLES and len(mat)==len(group)in (1,2)
    assert len(doc[group[0]][0])==mat.shape[-1] and mat.ndim==2
    a,b=witness(group,doc)
    scores=[]
    for i,k in enumerate(group):
        prev,y=doc[k]
        keep=tuple(range(mat.shape[-1]))if v=='K'else (prev+b if i and v=='W'else prev)
        m=mat[i,list(keep)]
        yes=torch.as_tensor([n in y for n in keep],device=mat.device,dtype=mat.dtype)
        num=len(y)
        w=.5*(yes/num+(1.-yes)/(len(keep)-num))
        scores.append((w*torch.nn.functional.binary_cross_entropy_with_logits(m,yes,reduction='none')).sum())
    base=sum(scores)/len(group)
    if not (a and b and v in 'DRUV'):return base,base,None
    aux=contrast(v,mat,a,b)
    return .75*base+.25*aux,base,aux
def contrast(v,mat,a,b):
    import torch
    assert v in 'DRUV'and a and b
    h=lambda x:torch.nn.functional.softplus(-x)
    cols_a=mat[:,list(a)];cols_b=mat[:,list(b)]
    # q is row 0, p row 1. Correct entries (p,a) and (q,b). Share each cross exactly once.
    qa,pa=cols_a[:, :,None].unbind(0)
    qb,pb=cols_b[:,None,:].unbind(0)
    if v=='D':cost=h(((pa-qa)+(qb-pb))*.5)
    if v=='R':cost=(h(pa-pb)+h(qb-qa))*.5
    if v=='U':cost=(h(pa-qa)+h(qb-pb))*.5
    if v=='V':cost=(h(pa)+h(-pb)+h(qb)+h(-qa))*.25
    return cost.mean()
def test():
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(40714)
    dt=torch.float64
    group=['q','p'];m=11
    doc={'q':(tuple(range(m)),(1,3,6,7,10)),'p':((3,2,4,0,1),(1,2,4))}
    a,b=witness(group,doc)
    assert a==(2,4)and b==(6,7,10)
    z=torch.randn((2,m),dtype=dt,requires_grad=True)
    row=torch.randn((2,1),dtype=dt);col=torch.randn((1,m),dtype=dt)
    l=contrast('D',z,a,b);u=contrast('D',z+row+col,a,b)
    g=torch.autograd.grad(l,z)[0];k=torch.autograd.grad(u,z)[0]
    assert max(float((g-k).abs().max()),float((l-u).detach().abs()))<1e-13
    assert g.sum(dim=0).abs().max()<1e-13 and g.sum(dim=1).abs().max()<1e-13
    assert g[1,list(a)].max()<0 and g[0,list(b)].max()<0
    assert g[0,list(a)].min()>0 and g[1,list(b)].min()>0
    assert sorted(g[0].nonzero().flatten().tolist())==sorted(a+b)
    assert not torch.isclose(contrast('R',z,a,b),contrast('R',z+col,a,b))
    assert not torch.isclose(contrast('U',z,a,b),contrast('U',z+row,a,b))
    assert l<contrast('R',z,a,b)and l<contrast('U',z,a,b)
    for v in STYLES:
        def f(x):return extract(v,x,group,doc)[0]
        assert torch.autograd.gradcheck(f,(z,),eps=1e-6,atol=1e-8,rtol=1e-5)
        loss,main,aux=extract(v,z,group,doc);grad=torch.autograd.grad(loss,z)[0]
        if v=='J':assert torch.count_nonzero(grad[1,5:])==0
        if v=='K':assert torch.all(grad[1,5:]>0)
        if v=='W':assert set((grad[1,5:]!=0).nonzero().flatten().add(5).tolist())==set(b)
        if v in 'DRUV':
            detailed=[]
            h=lambda x:math.log1p(math.exp(-float(x.detach())))
            for i in a:
                for j in b:
                    x=z[1,i];y=z[1,j];w=z[0,i];r=z[0,j]
                    detailed.append(dict(D=h((x+r-y-w)/2),R=(h(x-y)+h(r-w))/2,U=(h(x-w)+h(r-y))/2,V=(h(x)+h(-y)+h(-w)+h(r))/4)[v])
            assert abs(float(aux.detach())-sum(detailed)/len(detailed))<1e-12
        single=extract(v,z[:1],group[:1],doc);assert single[2]is None
        empty=extract(v,z,group,dict(doc,p=(doc['p'][0],(1,3))))
        assert empty[2]is None
    return dict(stages=len(STYLES),finite_difference=True,cancel=float((g-k).abs().max()))
def run():
    sig=pins();testing=test();totals=collections.Counter();rows=[];grid={}
    for d in DS:
        for f in (0,1):
            for s in range(1,len(PLAN[d][0])+1):
                r,c,h=build(d,f,s)
                rows+=r;totals.update(c)
                grid[f'{d}/{f}/{s}']=h
    assert totals['steps']==762 and totals['missing']==10640
    assert pins()==sig
    print('cost',totals,'checks',testing,flush=True)
    OUT.mkdir(exist_ok=False,parents=True)
    keys=write(OUT/'history.csv',rows)
    print('verified',put(VER,dict(job=os.environ['SLURM_JOB_ID'],counts=dict(totals),steps=keys,lookup=grid,pins=sig,tests=testing)))
if __name__=='__main__':os.umask(0o077);run()
