"""Verify native training membership through the pinned public split rule. No evaluation content."""
import sqlite3,sys,os,collections,tarfile
import protocol606 as a
from protocol606 import ROOT,Path,hx,sha,load,put,OUT,seq
from build523 import DIR,LIST
def verify():
    name='simulator/src/main/scala/scienceworld/runtime/pythonapi/PythonInterface.scala';src=DIR/'simulator-src.tar'
    source={ROOT/k:h for h,k in (x.split()for x in LIST.read_text().splitlines())}
    assert sha(src)==source[src]
    with tarfile.open(src)as f:
        script=f.extractfile(name).read().decode()
    assert 'val groupSize = math.floor(indices.length / 4).toInt'in script
    assert 'val indices = Range(0, maxVariations).toList'in script
    assert 'val groups = indices.grouped(groupSize).toList'in script
    assert 'val train = groups(0) ++ groups(1)'in script
    old=OUT/'verified.json';report=load(old);assert report['pins']==a.pins()
    data=report['science'];active=set(a.literals(a.PREP,'available_levels'))
    order=a.literals(a.PREP,'level_to_num_tasks');sizes=data['actual']
    assert data['order_same']and all(sizes[k]==order[k]and sizes[k]>4 for k in sizes)
    index=[(k,i)for k,n in order.items()if k in sizes for i in range(n)]
    names={x['task_id']:x['task_name']for x in load(a.TASKS)}
    guard=seq.protect.pilot()
    split=load(a.b.base.OUT/'science.json')['variations']
    native={k:set(range(2*(n//4)))for k,n in sizes.items()}
    for k in sizes:
        t=names[k]
        if t in split:assert set(split[t]['train'])==native[k]
    train=[index[int(r['item_id'].split('_')[-1])]for r in load(a.TRAIN)]
    chosen=[(k,j)for k,j in train if k in active]
    assert len(chosen)==len(set(chosen))==data['selected']
    mapped={};totals=collections.Counter()
    for k in sorted(active):
        src_ids={j for f,j in chosen if f==k}
        assert src_ids<=native[k]
        t=names[k];withheld=set(guard['withheld'].get(t,[]))
        # The public AgentCL stream indexes exactly the sixteen task types in guard.
        assert set(guard['withheld'])==set(guard['science'])==set(split)
        z=dict(native=len(native[k]),registered=len(src_ids),protected=len(withheld&src_ids),left=len(src_ids-withheld))
        totals.update(z)
        mapped[k]=dict(task=t,**z)
    print('verified',totals,put(OUT/'membership.json',dict(job=os.environ['SLURM_JOB_ID'],previous=sha(old),code=sha(Path(__file__)),
        archive=sha(src),method=hx(script),tasks=mapped,counts=dict(totals))))
if __name__=='__main__':
    os.umask(0o077);verify()
