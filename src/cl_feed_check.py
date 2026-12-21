"""Numerically check the finite feed-forward identity and the price of total mistakes."""
from feedforward import *
from visit_codes import histogram
from cl_visit import *
from itertools import permutations
from pathlib import Path
import time,csv
from scipy.optimize import minimize
DIR=PANEL/'codes'

def enumerate_tables(c,beta):
    # Directly materialize every complete table and every string, including unused prefixes.
    alphabet=''.join(chr(65+j)*k for j,k in enumerate(c))
    strings=sorted(set(''.join(s)for s in permutations(alphabet)))
    h=sorted({v[:i]for v in strings for i in range(len(v))})
    keys={a:sorted(set(v[len(a)]for v in strings if v.startswith(a)))for a in h}
    sol={}
    for k,v in keys.items():
        p=np.array([sum(s.startswith(k+i)for s in strings)for i in v])
        sol[k]=categorical(p/p.sum(),beta)
    count=math.prod(len(k)for k in keys.values())
    assert count<10000
    ch=np.ones((len(strings),count));d=np.zeros_like(ch)
    for j,a in enumerate(product(*[keys[k]for k in h])):
        for i,v in enumerate(strings):
            for k,act in zip(h,a):
                _,_,q,u,z=sol[k]
                idx=keys[k].index(act)
                if v.startswith(k):
                    b=v[len(k)]
                    ch[i,j]*=u[keys[k].index(b),idx]
                    d[i,j]+=b!=act
                else:ch[i,j]*=q[idx]
    assert np.max(abs(1-ch.sum(1)))<1e-9
    pi=ch.mean(0)
    mean=(ch*d).sum()/len(strings)
    rate=(ch*(np.log2(np.maximum(ch,1e-30))-np.log2(np.maximum(pi,1e-30)))).sum()/len(strings)
    predicted=frontier(c,beta)
    assert np.allclose(predicted,(mean,rate,rate+beta*mean),rtol=0,atol=1e-9)

def enumeration(n,parts):
    def go(t,live):
        if not live or t==len(parts):return {tuple([0]*n)}
        result=set()
        for c in parts[t]:
            pos=c&live
            if not pos:continue
            neg=live^pos
            for a,b in product(go(t+1,pos),go(t+1,neg)):
                result.add(tuple(j+k+(neg>>i&1)for i,(j,k)in enumerate(zip(a,b))))
        return result
    return np.array(sorted(go(0,(1<<n)-1)))

def check():
    starts=time.monotonic()
    for c in [(1,),(1,1),(1,2),(1,1,1),(2,2),(1,1,2)]:
        for b in [0.,.1,1.,2.,5.]:
            enumerate_tables(c,b)
    print('exact table KL and distortion verified',flush=True)
    for n in [3,4,5]:
        p=np.arange(n,dtype=float)+1;p/=p.sum()
        parts=[partition([u%2 for u in range(n)]),partition([u//2 for u in range(n)]),partition(list(range(n)))]
        d=enumeration(n,parts)
        for beta in (.1,1.,3.,5.):
            x=2.**-beta
            a=np.power(x,d)
            for i in range(10):
                w=np.random.default_rng(180+i).random(n)
                assert abs((a@w).max()-weighted_choice(w,parts,x)[0])<1e-10
            z=solve(p,parts,beta)
            assert (a@(p/(z['G']*z['Z']))).max()<1+1e-9
            assert z['upper']-z['lower']<3e-6
            q=np.ones(len(d))/len(d)
            r=minimize(lambda u:-p@np.log2(u@a),q,method='SLSQP',bounds=[(0.,1.)]*len(q),
                constraints=[dict(type='eq',fun=lambda v:v.sum()-1)],options={'ftol':1e-11,'maxiter':100})
            assert r.success and abs(r.fun-z['upper'])<1e-6
    print('exhaustive trees verified',flush=True)
    c=(1,)*18+(2,)
    rows=[]
    for i in range(81):
        b=i/4
        for cc in [c,(1,)*20]:
            dist,info,f=frontier(cc,b)
            dual=math.log2(space(cc)/mass(cc,2.**-b))
            assert dual<=f+1e-8
            if len(cc)==20:assert abs(dual-f)<1e-8
            if b==0:assert abs(dist-risk(cc)/space(cc))<1e-10
            rows.append(dict(types=len(cc),beta=b,affected=dist,bits=info,lagrangian=f,counting=dual))
    save(DIR/'feedforward.csv',rows)
    sample=[]
    for m in ['olmo7','olmo1']:
        for v in csv.DictReader((DIR/m/'mean.csv').open()):
            if v['stage']!='shuffle':continue
            k=float(v['affected'])
            level,b=at_cost(c,k)
            assert level+1e-7>=float(v['expected_converse'])
            sample.append(dict(model=m,method=v['method'],affected=k,bits=level,beta=b,lower=v['expected_converse']))
    save(DIR/'operating.csv',sample)
    print('curve',len(rows),'and inverse',len(sample),'seconds',time.monotonic()-starts,flush=True)
    pub=public(SEEDS[0]);j,ordering,_=next(schedules(SEEDS[0]))
    reps=list(dict.fromkeys(map(fp,pub['roster'])))
    indexes=[list(map(fp,pub['roster'])).index(key)for key in reps]
    p=np.array([list(map(fp,pub['roster'])).count(key)for key in reps])/20
    assert np.array_equal(np.sort(p)*20,np.array(c))
    groups=[]
    for q in ordering:
        masks=pub['parts'][q]
        groups.append(partition([next(i for i,v in enumerate(masks)if v>>k&1)for k in indexes]))
    trials=[]
    for beta in (2.,4.,6.):
        a=solve(p,groups,beta)
        trials.append(dict(beta=beta,upper=a['upper'],lower=a['lower'],steps=a['steps'],distortion=a['distortion']))
        print('one initial visit',trials[-1],flush=True)
    save(DIR/'first_cost.csv',trials)
    print('completed',time.monotonic()-starts)
if __name__=='__main__':check()

