"""Dispatch paired time measurements within existing slots."""
import sys,argparse,subprocess,shlex
sys.path.insert(0,'src')
from time_rules import *

parse=argparse.ArgumentParser()
parse.add_argument('tag')
parse.add_argument('--slots',nargs='+',required=True)
parse.add_argument('--only',nargs='+')
parse.add_argument('--exclude',nargs='*',default=[])
args=parse.parse_args()
sig=validate_code()
slots=[None if v=='free' else str(int(v)) for v in args.slots]
assert 1<=len(slots)<=8
assert len(set(v for v in slots if v))==sum(v is not None for v in slots)
avoid='014-16,014-9,011-23,010-25,010-10,015-9,015-30,015-23,015-16,011-28,011-3,017-2'.split(',')+args.exclude
prefix='logs/time_'+args.tag
order=[(sid,b) for sid in (6,7,0,1,2,3,4,5) for b in range(2)]
if args.only:
    take=[tuple(map(int,v.split(','))) for v in args.only]
    assert set(take)<=set(order) and len(set(take))==len(take)
    order=take
with open(prefix+'_ids.txt','x') as f,open(prefix+'_commands.txt','x') as history:
    for j,(s,b) in enumerate(order):
        assert not list((ROOT/'runs').glob(name(s,b)+'_*/done.json'))
        # Keep 7B slots separate because a trial at this size can take 40+ minutes.
        slot=j if j<len(slots) else (4+(j-4)%(len(slots)-4) if len(slots)>=5 else j%len(slots))
        dep=['--dependency=afterany:'+slots[slot]] if slots[slot] else []
        limit=55 if STREAMS[s][1]=='olmo7' else 30
        cmd=['sbatch','--parsable','--job-name=ed-tm-'+str(s)+'-'+str(b),'--gres=gpu:'+family(s,b)+':1',
            '--time=00:'+str(limit)+':00','--exclude='+','.join('atl1-1-03-'+v+'-0' for v in avoid),*dep,
            'jobs/run.sh','src/time_worker.py',str(s),str(b),sig]
        job=subprocess.check_output(cmd,text=True).strip()
        assert job.isdecimal()
        print(job,file=f,flush=True)
        print(job,shlex.join(cmd),file=history,flush=True)
        print(job,s,b,family(s,b),sequence(s,b),dep)
        slots[slot]=job
    print('remaining',slots)
