"""Enumerate deletion subsets in the fixed 596 diagnostic. No exposure to probes."""
import sqlite3,os,sys,time,itertools,collections,contextlib
import remove596 as one
from remove596 import ROOT,load,put,sha,hx,Path,policy,audit,lib
OUT=ROOT/'results/program/601'
DOC=ROOT/'notes/601_pre.md'
def pin():
    return dict(old=one.pins(),old_commit=sha(one.OUT/'verified.json'),plan=sha(DOC),source=sha(Path(__file__)))
def inputs():
    doc=load(one.OUT/'verified.json')
    assert doc['pins']==one.pins() and sha(one.OUT/'cases.json')==doc['trajectories']
    cases=load(one.OUT/'cases.json')
    groups,_=audit.enrolled();_,base=audit.verified()
    games,plan,totals=one.choices(groups,base)
    assert doc['coverage']==totals
    lookup={hx(k):k for k in groups['warm']+groups['acquire']}
    cohort={};old={}
    for z in cases:
        tag=(z['channel'],z['case']);result=z.pop('outcomes')
        assert z==plan[tag]
        if z['kind']=='mixed':
            cohort[tag]=z
            old[tag]=result
    assert len(plan)==len(cases) and len(cohort)==54
    return games,lookup,cohort,old
def powerset(n):
    for r in range(n+1):
        yield from itertools.combinations(range(n),r)
def generate(cohort):
    for tag,z in cohort.items():
        ids=sorted(map(int,z['steps']))
        for skip in powerset(len(ids)):
            drop=[ids[j]for j in skip]
            yield tag,'_'.join(map(str,drop)) or 'orig',drop
def replay(jobs,games,lookup,server,bank):
    # Keep legality after interventions. Compare every digest with the original single-deletion program where defined.
    moves=[[x['cmd']for j,x in enumerate(games[name]['steps'])if j not in drop]for name,_,drop in jobs]
    live=server.reset([lookup[name[1]]for name,_,_ in jobs])
    logs=[[]for job in jobs];legal=[[]for job in jobs];done=[False]*len(jobs)
    for j in range(50):
        use={i:q[j]for i,q in enumerate(moves)if not done[i]and j<len(q)}
        if not use:break
        after=server.step(use)
        for i,cmd in use.items():
            ok=cmd in live[i][1]
            if ok:legal[i].append(cmd)
            logs[i].append([hx(live[i]),hx(cmd),int(ok),hx(after[i])])
            done[i]=after[i][2]
        live.update(after)
    for i,(tag,key,drop)in enumerate(jobs):
        rec=logs[i];assert rec
        ans=dict(win=int(done[i]),steps=len(rec),invalid=sum(1-q[2]for q in rec),digest=hx(rec))
        p=lib.abstract(legal[i])if rec[-1][2]and done[i] else None
        binding=lib.emit(p)if p and p['code']in bank and lib.decode(lib.emit(p),bank)==p else None
        yield tag,key,drop,ans,binding
def solve(z,grid):
    ids=sorted(map(int,z['steps']))
    empty=();all_=tuple(ids)
    assert grid[empty]['win']and not grid[all_]['win']
    def win(skip):return grid[skip]['win']
    def keep(x):return tuple(i for i in ids if i not in x)
    def path(seq):
        chosen=empty;paid=[]
        for i in seq:
            candidate=tuple(sorted(chosen+(i,)))
            paid.append(candidate)
            if win(candidate):chosen=candidate
        return chosen,paid
    singles=[(i,)for i in ids]
    joint=tuple(i for i in ids if win((i,)))
    best=min((x for x in grid if win(x)),key=lambda x:(len(keep(x)),keep(x)))
    plans={'original':(empty,[]),'single':(joint,singles),'early':path(ids),'late':path(reversed(ids)),
           'minimal':(best,[x for x in grid if x])}
    out={}
    for k,(skip,paid)in plans.items():
        q=grid[skip]
        assert k=='single' or q['win']
        selected=[z['steps'][str(i)]for i in skip]
        out[k]=dict(drop=list(skip),retain=len(keep(skip)),optimal=int(q['win'] and len(skip)==len(best)),
          memory=sum(s['role']=='memory'for s in selected),slots=sum(len(s['updates'])for s in selected),
          trials=len(paid),cost=sum(grid[x]['steps']for x in paid),**q)
    return out
def run():
    sig=pin();start=time.monotonic()
    games,lookup,cohort,old=inputs();bank=lib.verified()
    tasks=list(generate(cohort));keys=list(dict.fromkeys(lookup[k]for _,k in cohort))
    grids={k:{}for k in cohort};checks=0
    print('plan',len(tasks),len(keys),flush=True)
    with policy.pool(3,keys)as server:
        for j in range(0,len(tasks),24):
            block=tasks[j:j+24]
            for tag,key,drop,ans,binding in replay(block,games,lookup,server,bank):
                assert tuple(drop)not in grids[tag]
                cmp='all'if len(drop)==len(cohort[tag]['steps'])else key
                if cmp in old[tag]:
                    assert old[tag][cmp]==ans
                    checks+=1
                grids[tag][tuple(drop)]=dict(**ans,call=binding)
            print('played',j+len(block),len(tasks),round(time.monotonic()-start,2),flush=True)
    assert checks==sum(len(v)for v in old.values())
    rows=[]
    for tag,z in cohort.items():
        grid=grids[tag];assert len(grid)==2**len(z['steps'])
        rows.append(dict(**z,strategies=solve(z,grid),trials=[dict(skip=list(k),**v)for k,v in grid.items()]))
    assert sig==pin()
    print('verified',put(OUT/'verified.json',dict(job=os.environ['SLURM_JOB_ID'],pins=sig,trials=len(tasks),overlap=checks,
            actions=sum(v['steps']for g in grids.values()for v in g.values()),seconds=time.monotonic()-start,
            cases=put(OUT/'trials.json',rows))))
if __name__=='__main__':
    os.umask(0o077);run()
