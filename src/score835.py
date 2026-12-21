"""Compare joint displays across complementary histories. This is the first step opening labels."""
import os,sys,sqlite3,collections,itertools,functools
import serve834 as trainer
import grade712 as syntax
import paired832
from serve834 import ROOT,Path,put,hx,load,sha,src,config,design,ARMS
from grade712 import np,write
OUT=ROOT/'results/program/835'
F=('joint','method','arguments','valid','declared','copies','tokens','inputs')
VIEWS=src.VIEWS
assert VIEWS==('D','F','R','L')
def seal(m,policies):
    fixed={};models={};receipts={};fees=[]
    for v in policies:
        calls,z,proof=trainer.access(config(m,'0',v))
        assert len(calls)==4
        for i,b in enumerate(z['bills']):
            log=b['train'];obs=b['ask']
            keep={k:h for k,h in log.items()if k not in ('policy','padded','signs','tensors','schedule')}
            keep.update(prompts=obs['data'],routes=obs['index'])
            assert fixed.setdefault(i,keep)==keep
            fees.append(dict(model=m,policy=v,**{k:h for k,h in log.items()if type(h)==int},
                **{'serve_'+k:h for k,h in obs.items()if type(h)==int}))
        models[v]=calls[-1];receipts[v]=proof
    assert set(models)==set(policies)
    assert len({hx(z['routes'])for z in models.values()})==1
    return models,receipts,fees
def grade(m,policies):
    models,receipts,fees=seal(m,policies)
    syntax.test()
    truth=syntax.tape();assert len(truth)==800
    names=set(src.old.state(3)[0]);seen={src.basic.call(x)for x in src.old.state(3)[1]}
    rows=[];digests={}
    for v in policies:
        data=models[v]
        assignment=design.assignments(v)if v!='B'else {}
        for k,g in truth.items():
            nm=hx(g['action']);h=assignment.get(nm)
            scale=design.assignments('X1').get(nm)if v=='B'else h
            if h:assert h['stage']==g['at']
            for u in VIEWS:
                ref=data['routes'][k][u];p=data['proposals'][ref]
                assert digests.setdefault((k,u),p['digest'])==p['digest']
                op,marks=syntax.check(p,g)
                rows.append(dict(model=m,key=k,policy=v,api=nm,start=g['at'],pair=scale['pair']if scale else -1,
                    sign=h['sign']if h else 0,view=u,seen=int(src.basic.call(g)in seen),empty=int(not g['args']),
                    **marks,declared=int(op in names),tokens=p['outputs'],inputs=p['inputs'],copies=int(p['text'].strip()in seen)))
    assert len(rows)==800*4*len(policies)
    return rows,receipts,fees
def contrasts(a):
    # Input shape: pairs x {coupled, separated} x {D,F,R,L} x metrics.
    u,v=a[:,0],a[:,1]
    delta=u-v
    match=(u[:,0]+u[:,3]+v[:,1]+v[:,2])/4
    mismatch=(v[:,0]+v[:,3]+u[:,1]+u[:,2])/4
    j=match-mismatch
    memory_off=delta[:,2]-delta[:,0];memory_on=delta[:,3]-delta[:,1]
    names_off=delta[:,1]-delta[:,0];names_on=delta[:,3]-delta[:,2]
    assert np.allclose(4*j,memory_on-memory_off)and np.allclose(4*j,names_on-names_off)
    return dict(match=match,mismatch=mismatch,J=j,examples_without_names=memory_off,examples_with_names=memory_on,
          names_without_examples=names_off,names_with_examples=names_on,
          **{'delta_'+w:delta[:,i]for i,w in enumerate(VIEWS)},
          **{'coupled_'+w:u[:,i]for i,w in enumerate(VIEWS)},
          **{'separate_'+w:v[:,i]for i,w in enumerate(VIEWS)})
def analyze(m,n,rows):
    reps='123'[:n];array=collections.defaultdict(dict)
    labels=set();spec={};practical=collections.defaultdict(list)
    for x in rows:
        key=(x['start'],x['pair'],x['api'],x['key'])
        novel=not x['seen']and not x['empty']
        assert spec.setdefault(key,novel)==novel
        t=x['policy'];v=x['view'];vec=[x[u]for u in F]
        for panel,take in [('all',True),('paired',x['pair']>=0),('latest',x['start']==3),('novel',novel),
                           ('paired_novel',novel and x['pair']>=0),('unpaired',x['pair']<0 and x['start']<3)]:
            if take:practical[panel,t,v].append(vec)
        if x['pair']<0 or t=='B':continue
        labels.add(key[:2]);i=t[1],x['sign'],v
        assert i not in array[key]
        array[key][i]=vec
    labels=sorted(labels);boot=paired832.boot(labels)
    assert len(array)==576 and len(spec)==800 and sum(spec[k]for k in array)==113
    tables=collections.defaultdict(list)
    def mean(tab,k,v):
        tables[tab].append(dict(**k,**dict(zip(F,v,strict=True))))
    for (g,t,v),data in practical.items():mean('means',dict(model=m,group=g,policy=t,view=v,n=len(data)),np.mean(data,axis=0))
    for g in ('paired','paired_novel'):
        buckets=collections.defaultdict(lambda:collections.defaultdict(list))
        for k in sorted(array):
            if g!='paired'and not spec[k]:continue
            t=array[k]
            assert len(t)==n*8
            arr=np.array([[[t[j,s,v]for v in VIEWS]for s in (1,-1)]for j in reps])
            buckets[k[:2]][k[2]].append(arr)
        keys=sorted(buckets)
        if g=='paired':assert keys==labels
        bundle=np.array([np.mean([np.mean(vec,axis=0) for vec in buckets[k].values()],axis=0)for k in keys])
        wt=np.array([len(buckets[k])for k in keys],float);wt/=wt.sum()
        info=dict(model=m,group=g,n=sum(len(v)for d in buckets.values()for v in d.values()),pairs=len(keys),apis=sum(len(b)for b in buckets.values()))
        for j in ['mean',*reps]:
            arr=bundle.mean(axis=1)if j=='mean'else bundle[:,int(j)-1]
            vals=contrasts(arr)
            for h,z in vals.items():
                mu=wt@z
                if g=='paired':
                    sim=boot@z;lo,hi=np.quantile(sim,[.025,.975],axis=0)
                    for pair,score in zip(keys,z,strict=True):
                        mean('pairs',dict(model=m,rep=j,contrast=h,start=pair[0],pair=pair[1]),score)
                else:lo=hi=['']*len(F)
                for col,metric in enumerate(F):
                    tables['effects'].append(dict(**info,rep=j,contrast=h,metric=metric,value=mu[col],lo=lo[col],hi=hi[col],
                        positive=int(np.sum(z[:,col]>1e-10))))
    return tables
def run(m,reps):
    assert reps in ('1','123')
    n=len(reps);keys=list(ARMS[:2*n])+['B'];rows,refs,fees=grade(m,keys)
    z=analyze(m,n,rows);z.update(cases=rows,costs=fees)
    folder=OUT/m/reps;folder.mkdir(parents=True,exist_ok=False)
    files={k:write(folder/(k+'.csv'),v)for k,v in z.items()}
    print('verified',put(folder/'checked.json',dict(model=m,reps=reps,job=os.environ['SLURM_JOB_ID'],
          code={p.name:sha(p)for p in map(Path,[__file__,trainer.__file__,paired832.__file__,syntax.__file__])},
          history=refs,files=files)))
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
