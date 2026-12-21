"""After local commitment, submit only the unused XNLI grades, up to eight jobs."""
from pathlib import Path
import sys,math,subprocess,csv
from collections import defaultdict
sys.path.insert(0,'src')
import xn
from xn_stage import locked, files

def allocate():
    state=xn.load(xn.COMMIT)
    seal=xn.digest(xn.COMMIT)
    assert state['launch']==locked() and state['files']==files(state['files'])
    assert not xn.FINISHED.exists()
    plan=[]
    for sid,st in enumerate(xn.STREAMS):
        size=st[0]
        for part in range(3):
            meta=state['validation'][f'{sid}_{part}']
            assert meta['file']==xn.digest(xn.validation(sid,part))
            n=meta['n']
            if not n:continue
            seconds=60+n*{1:.0027,7:.0115,13:.0185}[size]
            minutes=min(42,math.ceil((seconds*1.6+135)/60)+1)
            plan.append((seconds,sid,part,n,minutes))
    expected=sum(float(v['gpu_sec']) for v in csv.DictReader(open('results/allocations.csv')))
    total=expected+60*sum(x[-1] for x in plan)
    assert total<72*3600
    print('prior hours',expected/3600,'incl planned reservations',total/3600)
    slots=defaultdict(lambda:[0]*4)
    tasks=[]
    for sec,sid,part,n,mins in sorted(plan,reverse=True):
        g=xn.gpu(sid)
        k=slots[g].index(min(slots[g]))
        slots[g][k]+=sec
        tasks.append((g,k,sid,part,n,mins))
    print('commitment',seal,'jobs',len(plan),'additional grades',sum(x[3] for x in plan))
    print('seconds expected per chain',dict(slots))
    return tasks,seal

def submit():
    tasks,seal=allocate()
    parent={}
    with open('logs/xnli_validation_ids.txt','x') as f:
        for g,k,sid,part,n,mins in tasks:
            dep=parent.get((g,k))
            args=['sbatch','--parsable',f'--job-name=ed-xv{sid}-{part}',f'--gres=gpu:{g}:1',
                  f'--time=00:{mins:02d}:00','--exclude=atl1-1-03-015-9-0,atl1-1-03-010-10-0']
            if dep:args.append('--dependency=afterany:'+dep)
            args.extend(['jobs/run.sh','src/xn_worker.py','validation',str(sid),str(part),seal])
            job=subprocess.check_output(args,text=True).strip()
            assert job.isdigit()
            print(job,file=f,flush=True)
            parent[g,k]=job
            print(job,g,k,'stream',sid,'slot',part,'n',n,'minutes',mins,'after',dep,flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['submit']:submit()
    else:
        assert len(sys.argv)==1
        for v in allocate()[0]:print(*v)

