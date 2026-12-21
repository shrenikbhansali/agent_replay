"""Trace slot identity in training-only models of two experience-replay buffer updates."""
import sqlite3,os,sys,time,collections,itertools,json,zipfile,csv
from fractions import Fraction
import numpy as np
import trace499 as data
from trace499 import ROOT,Path,hx,sha,put,TASKS
OUT=ROOT/'results/program/678'
DOC=ROOT/'notes/678_pre.md'
SRC=ROOT/'external/cl-code/Bilgecelik--CaLLM-code'
N=5000;C=250;B=16;K=64
def pins():
    assert (SRC/'.git/refs/heads/main').read_text().strip()=='a5275c001c82b53056b2b408f34cfa951f20dc08'
    files=[Path(__file__),Path(data.__file__),DOC,data.OUT/'inventory.json']
    files.extend(SRC/k for k in ['main.py','baselines/er.py','scripts/run_baseline_er_ewc_grid_search.sh',
                                  'callm/data/trace/prepare_trace_data.py'])
    return {str(p.resolve().relative_to(ROOT)):sha(p)for p in files}
def read():
    table=json.loads((data.OUT/'inventory.json').read_text())
    assert sha(data.SRC)==data.HASH==table['id']
    ids=[];seen={}
    with zipfile.ZipFile(data.SRC)as z:
        for t in TASKS:
            rows,digest=data.read(z,'5000',t)
            reg=table['versions']['5000'][t]
            assert reg['sha256']==digest and len(rows)==reg['rows']==N
            u=np.array([seen.setdefault(data.norm(r['prompt']),len(seen))for r in rows],dtype=int)
            assert np.unique(u).size==reg['normalized']
            ids.append(u)
    assert len(seen)==sum(len(set(q))for q in ids)
    return np.array(ids)
def collect(labels):
    return np.bincount(np.asarray(labels)//N,minlength=len(TASKS))
def exact():
    # Enumerate every draw of a one-slot replay from a two-slot bank with three previous admissions.
    # The initial bank here contains a representative of groups X and Y. Then admit one Z.
    def insert(s,n,b,q,out):
        if not b:out[s]+=q;return
        for j in range(n+1):
            p=list(s)
            if j<len(s):p[j]=b[0]
            insert(tuple(p),n+1,b[1:],q/(n+1),out)
    checks={}
    for reoffer in (0,1):
        start=(0,1);states=collections.defaultdict(Fraction)
        for r in start:insert(start,3,[2]+[r]*reoffer,Fraction(1,2),states)
        assert sum(states.values())==1
        frac=[sum(v*k.count(i)/2 for k,v in states.items())for i in range(3)]
        assert frac==[Fraction(3+reoffer,2*(4+reoffer))]*2+[Fraction(1,4+reoffer)]
        checks[str(reoffer)]=[str(f)for f in frac]
    return checks
def theory(epochs,rein):
    mass=np.zeros(8);mass[0]=1
    n=N*epochs
    out=[];draws=np.zeros(8);within=0
    for k in range(8):
        if k:
            for _ in range(epochs):
                for j in range(0,N,B):
                    b=min(N-j,B)
                    draws+=b*mass;within+=b*mass[k]
                    n+=b*(1+rein)
                    mass=mass*(1-b/n);mass[k]+=b/n
        assert np.isclose(mass.sum(),1)and np.isclose(draws.sum(),k*epochs*N)
        if not rein:assert np.allclose(mass[:k+1],1/(k+1))
        out.append((mass.copy(),draws.copy(),within,n))
    return out
def inspect(epochs,rein,seed,ids):
    store=np.full(C,-1,dtype=np.int64)
    mix=np.random.default_rng([10678,epochs,seed,0])
    readrng=np.random.default_rng([10678,epochs,seed,1])
    writer=np.random.default_rng([10678,epochs,seed,2,rein])
    draw=np.zeros(8,dtype=int);same=0;n=0
    for k in range(8):
        for _ in range(epochs):
            fresh=mix.permutation(N)+k*N
            copies=1+int(k>0 and rein)
            # Independent random choices of uniform [0,t] slots for the complete epoch.
            steps=np.arange(n+1,n+copies*N+1)
            slots=writer.integers(steps)
            slots[steps<=C]=steps[steps<=C]-1
            use=np.flatnonzero(slots<C)
            if k:
                # A random ordering of C positions, retaining the first b, is uniform W/O replacement.
                u=readrng.random(((N+B-1)//B,C))
                sel=np.argpartition(u,B,axis=1)[:,:B]
                picks=np.take_along_axis(sel,np.argsort(np.take_along_axis(u,sel,axis=1),axis=1),axis=1)
                old=np.empty_like(fresh)
                ptr=0
                for i in range(0,N,B):
                    b=min(N-i,B)
                    old[i:i+b]=store[picks[i//B,:b]]
                    while ptr<len(use) and use[ptr]<(i+b)*copies:
                        j=use[ptr];ptr+=1
                        offset=j-i*copies
                        assert 0<=offset<copies*b
                        store[slots[j]]=fresh[i+offset]if offset<b else old[i+offset-b]
                assert ptr==len(use)and np.min(old)>=0
                changes=collect(old);draw+=changes;same+=int(changes[k])
            else:
                for j in use:store[slots[j]]=fresh[j]
            n+=copies*N
        assert np.min(store)>=0 and np.max(store)<(k+1)*N
        assert draw.sum()==k*N*epochs
        index,counts=np.unique(store,return_counts=True)
        records=collect(store)
        assert records.sum()==C
        for order in ('forward','reverse'):
            x=store//N if order=='forward'else 7-store//N
            prompts=ids[x,store%N]
            yield dict(epochs=epochs,rule='mixed'if rein else 'incoming',seed=seed,order=order,stage=k+1,
                admissions=n,distinct=len(index),prompt=len(set(prompts)),effective=C**2/float(counts@counts),
                maxcopy=int(max(counts)),replays=int(draw.sum()),same=same,
                **{'stored'+str(j+1):int(v)for j,v in enumerate(records)},
                **{'replay'+str(j+1):int(v)for j,v in enumerate(draw)})
def write(name,rows):
    p=OUT/(name+'.csv')
    with p.open('x')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return sha(p)
def main():
    tic=time.monotonic();sig=pins();check=exact();ids=read();theories=[];allrows=[];reports=[]
    for epochs,rein in itertools.product((3,5),(0,1)):
        pred=theory(epochs,rein)
        rows=[r for j in range(K)for r in inspect(epochs,rein,j,ids)]
        allrows.extend(rows)
        for k,(mass,draws,within,n)in enumerate(pred):
            for order in ('forward','reverse'):
                ts=TASKS if order=='forward'else TASKS[::-1]
                subset=[x for x in rows if x['stage']==k+1 and x['order']==order]
                assert len(subset)==K and all(r['admissions']==n for r in subset)
                common=dict(epochs=epochs,rule='mixed'if rein else 'incoming',order=order,stage=k+1)
                for j,t in enumerate(ts):
                    theories.append(dict(**common,position=j+1,task=t,expected_slots=C*mass[j],expected_replay=draws[j]))
                mean=lambda k:float(np.mean([r[k]for r in subset]))
                report=dict(**common,admissions=n,expected_same=within,**{v:mean(v)for v in
                  ('distinct','prompt','effective','maxcopy','replays','same','stored1','stored8','replay1','replay8')})
                for j,f in enumerate(mass):
                    err=abs(mean('stored'+str(j+1))-f*C)
                    sd=np.std([r['stored'+str(j+1)]for r in subset],ddof=1)
                    assert err<=.25+6*sd/K**.5
                reports.append(report)
                if k==7 and order=='forward':print(report,'seconds',round(time.monotonic()-tic,1),flush=True)
    assert sig==pins()
    OUT.mkdir(exist_ok=False,parents=True)
    print('verified',put(OUT/'checked.json',dict(pins=sig,check=check,job=os.environ['SLURM_JOB_ID'],seeds=K,
      tasks=TASKS,files={k:write(k,v)for k,v in dict(histories=allrows,summary=reports,theory=theories).items()})))
if __name__=='__main__':
    os.umask(0o077);main()
