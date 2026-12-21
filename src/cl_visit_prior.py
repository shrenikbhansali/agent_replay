"""Exact expectation of optimal rejection cost over all arrivals under public templates."""
from cl_visit import *
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations,permutations
import subprocess, tempfile, time, argparse
SOLVER=ROOT/'src/cl_visit_dp.cpp'
def run(bin,cases):
    lines=[str(len(cases))]
    for n,rules,paths in cases:
        lines.append(f'{n} {len(rules)} {len(paths)}')
        for r in rules:lines.append(' '.join(map(str,[len(r),*r])))
        lines.extend(' '.join(map(str,s))for s in paths)
    result=subprocess.run([str(bin)],input='\n'.join(lines)+'\n',capture_output=True,text=True)
    if result.returncode:raise ValueError(result.stderr)
    out=iter(result.stdout.splitlines())
    for j,(n,_,paths)in enumerate(cases):
        start,*nums=map(int,next(out).split())
        assert start==j and len(nums)==n*2
        counts=nums[::2];totals=nums[1::2]
        assert counts==[math.comb(n,i+1)for i in range(n)]
        losses=[F(x,c*(i+1))for i,(x,c)in enumerate(zip(totals,counts))]
        assert losses[0]==0
        values=[]
        for p in range(len(paths)):
            a,b,*data=map(int,next(out).split())
            assert [a,b]==[j,p] and len(data)==n*3
            values.append(np.array(data).reshape(n,3))
        yield totals,losses,np.array(values)
    assert not list(out)
def reference(rules,n):
    # Different implementation, evaluating paths only reachable from each initial state.
    @lru_cache(None)
    def solve(s,start=0):
        if start==len(rules):return 0
        return min((s&~a).bit_count()+solve(s&a,start+1)+solve(s&~a,start+1)
                   for a in rules[start])if s else 0
    sum_by=[0]*n
    for i in range(1,1<<n):sum_by[i.bit_count()-1]+=solve(i)
    return sum_by
def verify(bin):
    rng=roll('208 cross-check')
    cases=[]
    for n in (2,3,4,5,6):
        for _ in range(3):
            start=[partition([rng.randrange(3)for _ in range(n)])for t in range(3)]
            rules=start+[partition(list(range(n)))]*(n-1)
            cases.append((n,rules,list(permutations(range(n)))))
        cases.append((n,[partition([0]*n)]*3,list(permutations(range(n)))))
        cases.append((n,[partition([k%2 for k in range(n)])]*2,list(permutations(range(n)))))
    for (n,p,paths),(totals,losses,actual)in zip(cases,run(bin,cases)):
        assert totals==reference(p,n)
        mean=F(int(actual[:,:,0].sum()),len(paths)*n)
        assert mean==sum(losses)/n
        assert np.allclose(actual[:,:,0].mean(0),list(map(float,reversed(losses))))
    for n in (2,3,7,9):
        z,=run(bin,[(n,[partition(range(n))]*(n-1),[])])
        assert z[1]==[F(i,2)for i in range(n)]
    print('checked 25 exhaustive arrival problems and four analytic optima',flush=True)
def collect(bin,seeds,suffix):
    log=defaultdict(list)
    clock=time.monotonic()
    path0=PANEL/('prior'+suffix)
    path0.mkdir(exist_ok=True,parents=True)
    for s in seeds:
        pub=public(s)
        first=assignment(s,0);second=assignment(s,1)
        for j,ix,order in schedules(s):
            paths=np.vstack((first[order],second[order]))
            cases=[(B,verdicts(pub,ix),paths)]
            totals,means,actual=next(run(bin,cases))
            assert np.all(actual[:,-1,0]==0)
            value=sum(means)/B
            previous=separate_optimum(pub,ix)
            assert 0<=float(value)<=previous+1e-10 and means[-1]<=previous+1e-10
            for i in range(B):
                log['query'].append(dict(seed=s,layout=j,remaining=i+1,subsets=math.comb(B,i+1),
                    totals=totals[i],expected=float(means[i])))
            log['prior'].append(dict(seed=s,layout=j,exact_num=value.numerator,exact_den=value.denominator,
                    optimum=float(value),first_person=float(means[-1]),isolated=previous,
                    sharing=previous-float(value),simulated=actual[:,:,0].mean(),first=actual[:,:,1].mean(),
                    turns=actual[:,:,2].mean(),flawless=(actual[:,:,0]==0).mean()))
            for h,truth in enumerate((first,second)):
                for a,seq in enumerate(order):
                    for t,u in enumerate(seq):
                        e,f,r=actual[h*REPEATS+a,t]
                        log['runs'].append(dict(seed=s,layout=j,h=h,rep=a,visit=t,user=u,mistakes=e,first=f,turns=r))
            if (j+1)%8==0:print('checked',s,j+1,'elapsed',round(time.monotonic()-clock,2),flush=True)
        for kind in ('prior','runs','query'):save(path0/(kind+'.csv'),log[kind])
    terms='optimum first_person isolated sharing simulated first turns flawless'.split()
    for group,id0 in [(['seed'],'seeds'),([], 'mean')]:
        log[id0]=list(grouped(log['prior'],group,terms,True))
        save(path0/(id0+'.csv'),log[id0])
    row=log['mean'][0]
    print('mean',*[f'{k}={row[k]:.6f}'for k in terms],flush=True)
    manifest=dict(seeds=seeds,solver=sha(SOLVER),sources={name:sha(ROOT/'src'/name)for name in [
       'cl_visit.py','cl_visit_prior.py','cl_calls.py','cl_calls_build.py','cl_blind.py']},
       output={kind:sha(path0/(kind+'.csv'))for kind in log},design=sha(ROOT/'notes/208_joint_pre.md'))
    (path0/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('verified prior',len(log['prior']),len(log['runs']),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    cli.add_argument('--label',default='')
    a=cli.parse_args()
    assert a.label or list(a.seeds)==list(SEEDS)
    with tempfile.TemporaryDirectory()as tmp:
        path0=Path(tmp)/'risk'
        subprocess.run(['g++','-std=c++17','-O3','-Wall','-Werror',str(SOLVER),'-o',str(path0)],check=True)
        verify(path0)
        collect(path0,a.seeds,a.label)
