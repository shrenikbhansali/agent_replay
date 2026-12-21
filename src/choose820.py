"""Choose a deployment memory using 100 rehearsal records. Only archive predictions enter decisions."""
import sqlite3,sys,os,time,functools,collections
import replay819 as run
from replay819 import ROOT,Path,hx,sha,put,load,exp,gen,t,panel,ref,config,POLICIES,controls,base,SETS,study
from world817 import SIZE,N,np,bank,orig,PAIRS,SEED
import grade712 as syntax
OUT=ROOT/'results/program/820'
RULES=('always','gate')
TYPES=('joint','marginal','one','first')
def dest(a):return OUT/a.m/a.agent
@functools.lru_cache(None)
def permutation():return np.random.default_rng(SEED).permutation(SIZE)
@functools.lru_cache(None)
def slices(mask,val,n=N):
    return tuple(int(bool(val&(1<<j)))if mask&(1<<j)else slice(None)for j in reversed(range(n)))
def expand(parts,n=N):
    # Add to every mask extending the path without scanning all masks for every leaf.
    full=np.zeros((2,)*n,dtype=np.int32)
    for (mask,val),score in parts.items():
        assert mask&val==val and (0<=val<=mask<1<<n)
        if score:full[slices(mask,val,n)]+=score
    return full.reshape(-1)
def moments(leaf,n=N):
    # Unconditional count, then signed counts for the 18 first-order contrasts.
    sign=[(1 if leaf['value']&(1<<j)else -1)if leaf['mask']&(1<<j)else 0 for j in range(n)]
    return np.array([1]+[2*x for x in sign],dtype=np.int64)*exp.count(leaf,n)
def choose(points,perm,n=N):
    assert len(points)==len(perm)==1<<n and np.issubdtype(points.dtype,np.integer)
    start=int(perm[0]);best=int(perm[np.argmax(points[perm])]);key=start;local=start;aux=[]
    for j in range(n):
        bit=1<<j;block=points.reshape(-1,2,bit)
        effect=int(block[:,1].sum()-block[:,0].sum())
        if effect>0:key|=bit
        if effect<0:key&=~bit
        if points[start^bit]>points[start]:local^=bit
        aux.append(effect)
    assert points[best]==points.max()
    return dict(joint=best,marginal=key,one=local,first=start),aux
def displayed(rule,leaf,cutoff):
    assert rule in RULES
    return rule=='always'or leaf['score']>=cutoff
def utility(pred,z):
    return int(syntax.check(pred,z)[1]['joint'])
def count_tokens(pred):
    return pred['inputs']+pred['outputs']
def compile_policy(a,trials):
    idx,seal,stamp=exp.read();mem,_=bank.available()
    assert set(trials['routes'])==set(mem)
    cutoff=seal['rule']['threshold']
    outputs=trials['proposals'];data={};costs={}
    for k,route in trials['routes'].items():
        assert len(route)==len(idx[k])+1
        data[k]={h:utility(outputs[r],mem[k])for h,r in route.items()}
        costs[k]={h:count_tokens(outputs[r])for h,r in route.items()}
    rules={}
    for rule in RULES:
        parts=collections.Counter();visible=set()
        exact=np.zeros(1+N,dtype=np.int64)
        for k in sorted(mem):
            for h,u in enumerate(idx[k],1):
                j=str(h)if displayed(rule,u,cutoff)else'0'
                visible.add((k,j))
                val=data[k][j];parts[(u['mask'],u['value'])]+=val
                exact+=moments(u)*val
        scores=expand(parts)
        assert 0<=scores.min()<=scores.max()<=100 and scores.sum()==exact[0]
        decisions,aux=choose(scores,permutation())
        assert np.array_equal(exact[1:],2*np.array(aux))
        if a.agent in PAIRS:
            decisions['plan']=seal['named'][a.agent]
            decisions['opposite']=seal['named'][bank.reverse(a.agent)]
        checks={}
        for name,b in decisions.items():
            # Recompute the exact training score from a direct assignment check.
            wins=0
            for k in mem:
                h,u=next((j,v)for j,v in enumerate(idx[k],1)if v['mask']&b==v['value'])
                wins+=data[k][str(h)if displayed(rule,u,cutoff)else'0']
            assert wins==int(scores[b])
            checks[name]=wins
        bits=[k for k in range(N)if aux[k]==0]
        rules[rule]=dict(decisions=decisions,checks=checks,mean=float(scores.mean()),worst=int(scores.min()),
              maximum=int(scores.max()),nmax=int((scores==scores.max()).sum()),effects=aux,ties=bits,
              calibration_calls=len(visible),calibration_tokens=sum(costs[k][j]for k,j in visible),
              histogram=np.bincount(scores,minlength=101).tolist())
    return dict(plans=rules,direct=sum(data[k]['0']for k in mem),design=stamp,seed=SEED)
def pin():
    return {str(p.resolve().relative_to(ROOT)):sha(p)for p in (Path(__file__),Path(syntax.__file__),Path(run.__file__))}
def seal(m):
    sig=pin();tic=time.monotonic();decisions={};cases={};stamps={}
    for p in POLICIES:
        a=config(m,p)
        archive,info,digest=run.access(a,'archive')
        assert len(archive['routes'])==100
        decisions[p]=compile_policy(a,archive)
        stamps[p]=digest
        cases[p]=hx(archive)
    assert sig==pin()and len(decisions)==13
    print('sealed',put(OUT/(m+'.json'),dict(job=os.environ['SLURM_JOB_ID'],model=m,scripts=sig,receipts=stamps,
            cases=cases,decisions=decisions,permutation=hx(permutation().tolist()),seconds=time.monotonic()-tic)))
def read(m):
    f=OUT/(m+'.json');q=load(f)
    assert set(q['decisions'])==set(POLICIES)and q['model']==m and q['scripts']==pin()and q['permutation']==hx(permutation().tolist())
    for p in POLICIES:
        a=config(m,p);archive,info,digest=run.access(a,'archive')
        assert q['receipts'][p]==digest and q['cases'][p]==hx(archive)
        assert q['decisions'][p]==compile_policy(a,archive)
    return q,sha(f)
if __name__=='__main__':
    os.umask(0o077);seal(*sys.argv[1:]);print(read(*sys.argv[1:])[1])
