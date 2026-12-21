"""Run one fully budgeted acquisition or one post-commitment census phase."""
import sys,subprocess,shlex,argparse
sys.path.insert(0,'src')
from release import *

p=argparse.ArgumentParser()
p.add_argument('phase',choices=PHASES)
p.add_argument('tag')
p.add_argument('--slots',nargs='+',required=True)
p.add_argument('--only',nargs='+')
a=p.parse_args()
setup=load(SETUP)
for name,h in setup['code'].items():assert digest(ROOT/'src'/name)==h
sig=digest(snapshot(a.phase))
# H100 and H200 jobs, fixed family per paid trajectory, alternating validation.
order=[(s,b) for s in [6,7,0,1,2,3,4,5] for b in range(2)]
if a.only:
    subset=[tuple(map(int,t.split(','))) for t in a.only]
    assert set(subset)<=set(order)
    order=subset
assert len(set(order))==len(order)
slots=[None if s=='free' else str(int(s)) for s in a.slots]
assert 1<=len(slots)<=8 and len(set(s for s in slots if s))==sum(s is not None for s in slots)
prefix='logs/release_'+a.phase+'_'+a.tag
avoid='014-16,014-9,011-23,010-25,010-10,015-9,015-30,015-23,015-16,011-28,011-3'.split(',')
with open(prefix+'_ids.txt','x') as rec,open(prefix+'_commands.txt','x') as cmd:
    for i,(sid,part) in enumerate(order):
        assert not list((ROOT/'runs').glob(worker(a.phase,sid,part)+'_*/done.json'))
        family=(sid+part+int(a.phase!='paid'))%2
        dev='h100' if family==0 else 'h200'
        limit=55 if STREAMS[sid][1]=='olmo7' else 35
        b=i%len(slots)
        dep=['--dependency=afterany:'+slots[b]] if slots[b] else []
        name=f'ed-rel-{a.phase[0]}-{sid}-{part}'
        args=['sbatch','--parsable','--job-name='+name,'--gres=gpu:'+dev+':1',
              '--time=00:'+str(limit)+':00','--exclude='+','.join('atl1-1-03-'+q+'-0' for q in avoid),*dep,
              'jobs/run.sh','src/release_worker.py',a.phase,str(sid),str(part),sig]
        job=subprocess.check_output(args,text=True).strip()
        assert job.isdecimal()
        print(job,file=rec,flush=True)
        print(job,shlex.join(args),file=cmd,flush=True)
        print(job,name,dev,dep,flush=True)
        slots[b]=job
print('last jobs',slots)
