"""Public aggregate audit and solver-free linkage to local scored inputs.

Only rank aggregates and instructions in the order of anonymous weak grade
patterns are distributed. No raw scores, prompt keys or slot-level grades.
"""
from fractions import Fraction as Q
from pathlib import Path
from collections import Counter
from math import comb,factorial
import os,json,sys,hashlib
from rank2.verify_prefix import rows,scale,verify,replay
ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'rank2/evidence'
BASE=ROOT/'.bench/rank2'
STUDIES={'gsm':'gsm_deployment_4-8-2-70','college_math':'college_math_deployment_1-16-2-12'}
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def package(task):
    return E/'receipts'/(task+'.json')
def inputs(task):
    return E/'prefix'/(STUDIES[task]+'_prefix.json'),E/'census'/(task+'_census.json')
def calc(x,k):
    t=len(x)
    return sum(Q(v*comb(t-i-1,k-1),comb(t,k)) for i,v in enumerate(x))
def check(task,r):
    p,c=inputs(task);z=read(p)['verified'];f=read(c)
    assert digest(c)==r['original'] and digest(p)==r['anchor']
    assert r['program']==digest(Path(__file__)) and r['task']==task
    n,t,j=z['n'],z['t'],z['j'];den=scale(t)*n
    assert f['j']==j and f['t']==t and f['n']==n and int(f['exact_den'])==den==int(z['d'])
    original=[list(map(int,numerators)) for numerators in f['exact_num']]
    assert len(original)==j and all(len(x)==t for x in original) and len(r['changes'])==j
    cells=[];ys=[]
    for b,g in enumerate(r['changes']):
        assert len(g)==j
        answers=[]
        for a,m in enumerate(g):
            ops=m['ops'];delta=list(map(int,m['delta']))
            assert len(delta)==t and len(set(i for i,k in ops))==len(ops)
            assert all(0<=i<n and 0<k<t and min(k,t-k)<=z['h'] for i,k in ops)
            assert sum(min(k,t-k) for i,k in ops)==m['cells'];cells.append(m['cells'])
            cuts=Counter(k for i,k in ops)
            sh=Counter();usage=Counter()
            for p,k,u,count in m['classes']:
                assert 0<p<t and 0<=u<=p and u<=k and k-u<=t-p and count>0
                sh[p]+=count*(p*k-t*u);usage[p]+=count;cuts[k]-=count
            assert all(v<=f['class_counts'][p] for p,v in usage.items())
            assert not any(sh.values()) and not any(cuts.values())
            x=[v+u for v,u in zip(original[a],delta)]
            assert all(0<=v<=den for v in x)
            for k in z['anchors']:
                before=calc(original[a],k)/den;after=calc(x,k)/den
                assert round(before*10000)==round(after*10000)
                if k<=2:assert before==after
            answers.append(x[0])
        assert [str(min(answers)),str(max(answers))]==z['bands'][b][:2]
        ys.append(answers)
    gap=min(min(hi)-max(lo) for lo,hi in zip(ys,ys[1:]))
    assert gap==int(z['min_gap_num'])>0 and max(cells)==z['max_cells']
    assert factorial(j)==z['rankings']
    return dict(rankings=factorial(j),gap_pp=100*float(Q(gap,den)),edits=max(cells))
def record(task,x,cuts,job):
    p,c=inputs(task);z=read(p)['verified'];f=read(c)
    assert len(set(x.strata.tolist()))==1
    n,t,j=x.s.shape
    assert verify(x,cuts,z['anchors'],2,z['h'])==z
    pooled,rr=rows(x.cached())
    assert pooled==[list(map(int,numerators)) for numerators in f['exact_num']]
    # Canonicalize separately within each judge. Identical grade words are interchangeable.
    ranks=canonical(rr,j)
    changes=[]
    for band in cuts:
        row=[]
        for a,actions in enumerate(band):
            delta,cost,_,proof=replay(actions,a,rr,t,z['h'],scale(t))
            codes=sorted([ranks[a][i],k] for i,k in proof)
            stats=Counter()
            for i,k in proof:
                group,rec=rr[i];passed=group[1];moved=sum(rec[a][1][:k])//scale(t)
                stats[passed,k,moved]+=1
            row.append(dict(ops=codes,classes=[[*key,v] for key,v in sorted(stats.items())],
                    cells=cost,delta=list(map(str,delta))))
        changes.append(row)
    return dict(job=job,program=digest(Path(__file__)),task=task,anchor=digest(p),original=digest(c),changes=changes)
def canonical(rr,j):
    return [{row:rank for rank,row in enumerate(sorted(range(len(rr)),
             key=lambda i:(rr[i][0][1],rr[i][1][a][0],i)))} for a in range(j)]
def source(task,r,x):
    _,rr=rows(x.cached())
    back=[{b:a for a,b in ranks.items()} for ranks in canonical(rr,x.s.shape[2])]
    cuts=[[[[back[a][i],k] for i,k in m['ops']] for a,m in enumerate(g)] for g in r['changes']]
    for band in cuts:
        for q in band:q.sort()
    assert record(task,x,cuts,r['job'])==r
    return check(task,r)
def main():
    action=sys.argv[1] if len(sys.argv)>1 else 'check'
    assert action in ('check','source','build') and __debug__
    for task in STUDIES:
        if action=='check':
            print(task,'aggregate',check(task,read(package(task))))
            continue
        from rank2.panel import load
        x=load(task,'deployment')
        if action=='build':
            cuts=read(BASE/read(inputs(task)[0])['job']/(STUDIES[task]+'_proof.json'))
            r=record(task,x,cuts,os.environ['SLURM_JOB_ID'])
            z=source(task,r,x)
            dest=Path(os.environ['RANK_PRIVATE'])/package(task).name
            dest.write_text(json.dumps(r,separators=(',',':'))+'\n')
        else:z=source(task,read(package(task)),x)
        print(task,'source',z)
if __name__=='__main__':main()
