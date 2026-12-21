"""Submit one signed wave of the four-round WiLI audit or calibration."""
import sys,subprocess,shlex,argparse
sys.path.insert(0,'src')
from wili import *

p=argparse.ArgumentParser()
p.add_argument('wave',type=int,choices=range(6))
p.add_argument('tag')
p.add_argument('--only',nargs='+')
p.add_argument('--slots',nargs='+',required=True)
a=p.parse_args()
path=ref(a.wave)
signature=digest(path);seal=load(SEAL)
assert all(digest(ROOT/'src'/name)==h for name,h in seal['code'].items())
if a.wave:
    plan=load(path)
    assert plan['seal']==digest(SEAL) and plan['launch']==digest(LAUNCH)
    jobs=[tuple(int(q[1:]) for q in key.split('_')) for key,v in plan['count'].items() if v]
    jobs.sort(key=lambda item:(-item[0],item[1]))
else:jobs=[(-1,j) for j in range(4)]
if a.only:
    subset=[tuple(map(int,s.split(','))) for s in a.only]
    assert set(subset)<=set(jobs)
    jobs=subset
assert jobs and len(jobs)==len(set(jobs))
slots=[None if s=='free' else str(int(s)) for s in a.slots]
assert 1<=len(slots)<=8 and len(set(x for x in slots if x))==sum(bool(x) for x in slots)
prefix='logs/wili_'+str(a.wave)+'_'+a.tag
avoid='014-16,014-9,011-23,010-25,010-10,015-9,015-30,015-23,015-16,011-28'.split(',')
with open(prefix+'_ids.txt','x') as rec,open(prefix+'_commands.txt','x') as cmd:
    for i,(side,j) in enumerate(jobs):
        assert not list((ROOT/'runs').glob(worker(a.wave,side,j)+'_*/done.json'))
        dev=('h200' if j%2 else 'h100') if a.wave==0 else ('h200' if (i+a.wave)%2 else 'h100')
        if a.wave==0:limit=35
        else:
            n=plan['count'][f's{side}_p{j}']
            limit=20 if n<7500 else 35 if side<2 or n<18000 else 45
        b=i%len(slots)
        dep=['--dependency=afterany:'+slots[b]] if slots[b] else []
        name=f'ed-wili-{a.wave}-{side}-{j}'
        args=['sbatch','--parsable','--job-name='+name,'--gres=gpu:'+dev+':1',
            '--time=00:'+str(limit)+':00','--exclude='+','.join('atl1-1-03-'+q+'-0' for q in avoid),*dep,
            'jobs/run.sh','src/wili_worker.py',str(a.wave),str(side),str(j),signature]
        job=subprocess.check_output(args,text=True).strip()
        assert job.isdecimal()
        print(job,file=rec,flush=True)
        print(job,shlex.join(args),file=cmd,flush=True)
        print(job,name,dev,dep,flush=True)
        slots[b]=job
print(slots)
