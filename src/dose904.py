"""Measure practice selection using only signed assignments, practice bits and locked bills."""
import sqlite3,os,sys,collections,csv,itertools
import numpy as np
import fit884 as prior
from fit884 import ROOT,Path,hx,load,sha,put,runs,start,inp,source,DESIGN,METHODS,VIEWS,FITS,write,weights
OUT=ROOT/'results/program/904'
def rule(y):
    # Actual 883 steps are reconstructed per history in the identical key order.
    chunks=[slice(i,i+4)for i in range(0,len(y),4)]
    w={r:np.zeros_like(y,dtype=float)for r in METHODS}
    for sl in chunks:
        for v,vals in weights.allocation(y[sl]).items():w[v][sl]=vals
    n=y.sum(1)
    det=y[:,0]*y[:,3]-y[:,1]*y[:,2]
    assert np.all(n>0)
    np.testing.assert_allclose(w['T']-w['I'],(det/n)[:,None]*weights.SIGNS,atol=1e-12)
    two=np.logical_and(n==2,det!=0);three=n==3
    np.testing.assert_allclose(.5*np.abs(w['I']-y).sum(1),two+(2/3)*three,atol=1e-12)
    return w,chunks
def delta(y,w):
    f=(w*(y==0)).sum(1)
    e=(np.maximum(w-y,0)*(y==1)).sum(1)
    move=np.abs(w-y).sum(1)/2
    np.testing.assert_allclose(move,f+e,atol=1e-12)
    return move,f,e
def tests():
    y=np.array([p for p in itertools.product((0,1),repeat=4)if any(p)])
    w,chunks=rule(y)
    for v,z in w.items():delta(y,z)
    assert abs(delta(y,w['I'])[0].sum()-(2+4*2/3))<1e-10
    assert len(chunks)==4
    # Extra degree of freedom assigned to an otherwise perfect record.
    x=np.array([[1,1,1,1],[1,0,0,1]])
    assert (rule(x)[0]['C'][0]!=x[0]).all()
    print('verified planted',sha(Path(__file__)))
def getmeta(cycle,m):
    assert cycle in ('one','two')
    p=source.OUT/(cycle+'_truth.json')
    assert sha(p)==load(source.LOCK)['files'][cycle+'_truth']
    labels={z['key']:hx(z['action'])for z in load(p)}
    assert len(labels)==368 and set(collections.Counter(labels.values()).values())=={8}
    eligible=set(load(inp.path(m))['paired'])
    assert len(eligible & set(labels.values()))==32
    return labels,eligible
def check(m):
    path=prior.OUT/m
    seal=load(path/'checked.json')
    assert len(seal['refs'])==51 and seal['m']==m
    assert seal['files']['fees']==sha(path/'fees.csv')
    with (path/'fees.csv').open()as f:
        costs={(int(z['cycle']),z['fit'],z['branch']):z for z in csv.DictReader(f)}
    assert len(costs)==88
    db=collections.defaultdict(list);opportunities=collections.defaultdict(list)
    for phase,cycle in enumerate(('one','two'),1):
        labels,eligible=getmeta(cycle,m)
        for u in FITS:
            mapping=DESIGN.assignments(u)if u!="B"else{}
            for branch in runs.arms(u):
                v=branch if branch!='N'else'T'
                home=runs.dest(m,u,branch)
                exp=start.dest(m,u)if phase==1 else home
                for p in [home,exp]:
                    assert sha(p/'checked.json')==seal['refs'][str((p/'checked.json').relative_to(ROOT))]
                code=load(exp/'checked.json')
                assert sha(exp/'experience.json')==code['feedback'if phase==1 else'experience']
                z=load(exp/'experience.json')
                log=z['accept'];fee=costs[phase,u,branch];assert set(log)==set(labels)
                seq=sorted((k for k in log if sum(log[k])),key=lambda k:hx(['reweight882',cycle,k]))
                y=np.array([log[k]for k in seq]);w,chunks=rule(y)
                audit=load(home/'checked.json');p=runs.folder(m,u,branch,audit['gpu'])/'sealed.json'
                assert sha(p)==audit['original']
                receipt=load(p)['bills'][phase-1];step=receipt['practice']
                assert receipt['experience']==hx(z)and receipt['counts']==z['ledger']
                assert step['credit']==hx([list(map(float,w[v][sl].ravel()))for sl in chunks])
                assert all(int(fee[k])==step[k]for k in ['n','inp','out','padded','steps'])
                assert int(fee['steps'])==len(chunks)and int(fee['n'])==len(seq)*4
                assert len(seq)==int(fee['covered'])and y.sum()==int(fee['accepted'])
                assert abs(delta(y,w[v])[0].sum()-float(fee['moved']))<1e-8
                assert sum(np.abs(y[sl]-w[v][sl]).sum()*.5>1e-9 for sl in chunks)==int(fee['changed_steps'])
                for j,t in enumerate(VIEWS):
                    assert abs(w[v][:,j].sum()-float(fee['credit_'+t]))<1e-9
                    assert abs(y[:,j].sum()-float(fee['observed_'+t]))<1e-9
                desc=dict(m=m,phase=phase,branch=branch,fit=u)
                for signed in [False,True]:
                    if u=='B'and signed:continue
                    ids=[k for k in labels if not signed or labels[k]in eligible]
                    keep=set(ids)
                    choose=np.array([k in keep for k in seq]);a=y[choose];n=a.sum(1)
                    h=w[v][choose];pi=w['I'][choose]
                    move,f,e=delta(a,h)
                    sign=(np.array([mapping[labels[k]]['sign']for k in seq if labels[k]in eligible])
                          if signed else np.ones(len(a))*0)
                    match=sign[:,None]*weights.SIGNS>0
                    row=dict(count=len(ids),covered=len(a),single=int((n==1).sum()),
                        two_opp=int(((n==2)&(np.abs(a@weights.SIGNS)==2)).sum()),triple=int((n==3).sum()),
                        perfect=int((n==4).sum()),credit=int(n.sum()),eligible_move=float(delta(a,pi)[0].sum()),
                        moved=float(move.sum()),to_failure=float(f.sum()),within=float(e.sum()),
                        observed=float(a[match].sum()),independent=float(pi[match].sum()),trained=float(h[match].sum()))
                    assert abs(row['eligible_move']-row['two_opp']-(2/3)*row['triple'])<1e-9
                    db['raw'].append(dict(**desc,signed=int(signed),**row))
                    groups=(['assigned','rep'+u[1]]if u!='B'else['B'])
                    for group in groups:opportunities[phase,branch,group,signed].append(row)
                    hist=collections.Counter(''.join(map(str,log[k]))for k in ids)
                    for pat in range(16):
                        db['patterns'].append(dict(**desc,signed=int(signed),pattern=format(pat,'04b'),count=hist[format(pat,'04b')]))
    for (phase,branch,group,signed),stack in sorted(opportunities.items()):
        assert len(stack)==(2 if branch=='N'or group.startswith('rep')else 1 if group=='B'else 6)
        z={k:sum(r[k]for r in stack)for k in stack[0]};c=z['credit'];n=z['count']
        q={k:z[k]/c for k in ['eligible_move','moved','to_failure','within','single']}
        s={k:z[k]/c if signed else''for k in ['observed','independent','trained']}
        s['familiar']=z['observed']/(2*n)if signed else''
        s['conflict']=(c-z['observed'])/(2*n)if signed else''
        db['summary'].append(dict(m=m,phase=phase,branch=branch,group=group,signed=int(signed),fits=len(stack),
            n=n,success=c/(4*n),reach=z['covered']/n,perfect=z['perfect']/n,**q,**s))
    out=OUT/m;out.mkdir(parents=True,exist_ok=False)
    files={k:write(out/(k+'.csv'),v)for k,v in db.items()}
    print('verified',put(out/'checked.json',dict(model=m,ref=sha(path/'checked.json'),files=files,job=os.environ['SLURM_JOB_ID'],
          code=sha(Path(__file__)))))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['planted']:tests()
    else:check(*sys.argv[1:])
