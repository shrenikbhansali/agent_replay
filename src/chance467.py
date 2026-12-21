"""Enumerate the finite opportunity for coverage at fixed per-column success and validity."""
import agent_signals
from grade461 import *
from seal461 import OUT,ROOT,SEEDS,read,sha,write,enumerated
from panel439 import parent,GREEDY,SLOTS
from repsummary import records
from functools import lru_cache
import os
D=ROOT/'results/program/467'
def gain(Z):
    # Accept probabilities for independent columns, or the actual binary matrix.
    get=choices('N')
    def cov(rows):
        return np.mean([1-(1-Z[...,list(row),[0,1,2]]).prod(-1)for row in rows],axis=0)
    return cov(get['split'])-cov(get['shared'])
def masks():
    return ((np.arange(512)[:,None]>>np.arange(9))&1).reshape(-1,3,3)
BITS=masks();GAINS=clean(gain(BITS))
@lru_cache(None)
def exact(val,n0,n1,n2):
    V=BITS[val]
    valid=np.all(BITS<=V,axis=(1,2))
    counts=np.array([n0,n1,n2])
    feasible=valid&(BITS.sum(1)==counts).all(1)
    y=GAINS[feasible]
    p=counts/np.maximum(1,V.sum(0))
    assert np.isclose(y.mean(),gain(V*p))
    if val==511:assert abs(y.mean())<1.e-10
    return np.array([y.mean(),y.min(),y.max(),len(y)])
def calc(Y,V):
    assert np.all(Y<=V)
    V=V.astype(int)
    labels=(V.reshape(-1,9)@(1<<np.arange(9)))
    e=np.stack([exact(int(label),*k)for label,k in zip(labels,Y.sum(1))])
    g=gain(Y)
    assert np.all(g>=e[:,1]-1.e-10)and np.all(g<=e[:,2]+1.e-10)
    span=e[:,2]-e[:,1];excess=g-e[:,0]
    return dict(A=Y.mean((1,2)),valid=V.mean((1,2)),observed=g,ref=e[:,0],resid=excess,lo=e[:,1],hi=e[:,2],span=span,
       fraction_free=(span>1.e-8).astype(float),locked=(e[:,3]==1).astype(float),allvalid=V.min((1,2)).astype(float),
       available=(e[:,2]-e[:,0]),below=(e[:,0]-e[:,1]),still_possible=(e[:,2]-g))
def pool(data):
    a={};runs={}
    for k in SEEDS:
        d,m=[calc(*data[v,k])for v in 'DM']
        for v,z in [('D',d),('M',m),('I',diff(m,d))]:
            for label,x in z.items():a.setdefault(v+'_'+label,[]).append(x)
        runs[k]=dict(D=d,M=m)
    z={k:clean(np.mean(x,0))for k,x in a.items()}
    assert np.allclose(z['I_ref']+z['I_resid'],z['I_observed'])
    return z
def original(ids):
    data={}
    for k in SEEDS:
        p=parent('7',k,'near')
        assert all(sha(p/f)==z for f,z in read(p/'scores.json')['files'].items())
        raw={r['uid']:r for r in records(p/'cases.csv')}
        pub=read(p/'public.json')
        for v in 'DM':
            names=[v+'.'+x for key in GREEDY['near']for x in SLOTS[key]]
            j=[pub['keys'].index(n)for n in names]
            y=np.array([[int(raw[u][name])for name in names]for u in ids]).reshape(-1,3,3)
            V=np.array([[pub['obs'][u]['meta'][i][0]=='ok' for i in j]for u in ids]).reshape(-1,3,3)
            data[v,k]=(y,V)
    return pool(data)
def loadstage(stage):
    p=OUT/stage
    z=read(p/'graded.json')
    assert sha(p/'seal.json')==z['seal']and all(sha(p/f)==sig for f,sig in z['files'].items())
    return dict(np.load(p/'cases.npz'))
def current(a,tag):
    idx={k:i for i,k in enumerate(a['keys'])}
    data={}
    for v,k in itertools.product('DM',SEEDS):
        j=[idx[enumerated(v,k,tag+str(i)+str(c))]for i in R for c in R]
        data[v,k]=[z[j].T.reshape(-1,3,3)for z in (a['Y'],a['fp']>=0)]
    z=pool(data)
    return z
def run(*stages):
    D.mkdir(exist_ok=True,parents=True)
    assert np.max(abs(GAINS))<=1
    z=loadstage(stages[0]);db=z['db'];ids=z['ids']
    mask=np.ones(len(ids),bool)
    historical=original(ids)
    data={};papers={}
    for stage in stages:
        a=loadstage(stage)
        assert np.array_equal(a['ids'],ids) and np.array_equal(a['keys'],z['keys'])
        a0={}
        for tag in ('ON','CN','OL','CL','OP','CP'):
            fx=current(a,tag)
            known={q['contrast']:float(q['mean'])for q in records(OUT/stage/(tag+'.csv'))}
            assert np.isclose(fx['I_observed'].mean(),known['I_C'])
            a0[tag]=fx
            for label in ('I_observed','I_ref','I_resid','D_observed','M_observed','D_span','M_span','D_fraction_free','M_fraction_free'):
                print(stage,tag,label,round(100*fx[label].mean(),3),flush=True)
        data[stage]=a0
        w={prefix+'_'+k:u for prefix,x in {'old':historical,**a0}.items()for k,u in x.items()}
        for name,base,other in [('ON-old',a0['ON'],historical),('CN-ON',a0['CN'],a0['ON']),('CN-CP',a0['CN'],a0['CP']),
                                ('ON-OP',a0['ON'],a0['OP']),('CN-CL',a0['CN'],a0['CL']),('ON-OL',a0['ON'],a0['OL'])]:
            for k,u in diff(base,other).items():w[name+'_'+k]=u
        dump(D,stage,db,mask,w)
        papers[stage]=sha(OUT/stage/'graded.json')
    if len(stages)==2:
        a,b=stages
        contrast={t+'_'+k:u for t in data[a]for k,u in diff(data[b][t],data[a][t]).items()}
        dump(D,'sampling',db,mask,contrast)
        m=np.array([key[-1]=='0'for key in z['keys']])
        gen=[read(OUT/t/'generated.json')for t in stages]
        rows=[]
        for key in z['keys'][m]:
            matches=[gen[0][key][u]['sql']==gen[1][key][u]['sql'] for u in ids]
            rows.append(dict(key=key,n=len(matches),same=sum(matches),mismatch=len(matches)-sum(matches)))
        csvfile(D/'greedy.csv',rows)
    print('ok',write(D/(stages[-1]+'.json'),dict(source=papers,program=sha(Path(__file__)),plan=sha(ROOT/'notes/467_pre.md'),worlds=exact.cache_info().currsize)))
if __name__=='__main__':run(*sys.argv[1:])
