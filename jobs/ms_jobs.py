"""Explicitly submit a requested finite list of note 97 workers, only when inputs are committed."""
import sys,argparse,subprocess,shlex
sys.path.insert(0,'src')
from ms import *

parse=argparse.ArgumentParser()
parse.add_argument('phase',choices=('fit','paid','validation'))
parse.add_argument('tag')
parse.add_argument('--slots',nargs='+',required=True)
parse.add_argument('--only',nargs='+')
parse.add_argument('--exclude',nargs='*',default=[])
args=parse.parse_args()
decisions()
slots=[None if v=='free' else str(int(v)) for v in args.slots]
assert 1<=len(slots)<=8
assert len(set(v for v in slots if v))==sum(v is not None for v in slots)
avoid='014-16,014-9,011-23,010-25,010-10,015-9,015-30,015-23,015-16,011-28,011-3,017-2'.split(',')+args.exclude
phase=args.phase
prefix='logs/ms_'+phase+'_'+args.tag
launch=PREP if phase=='fit' else snapshot(phase)
sig=digest(launch)
limit={'fit':{'zd':32,'smol17':21},
       'paid':{'zd':21,'smol17':11},
       'validation':{'zd':36,'smol17':16}}[phase]
order=[(sid,b) for sid in [6,7,8,9,10,11,0,1,2,3,4,5] for b in ([0,1] if phase!='fit' else [-1])]
if args.only:
    take=[tuple(map(int,v.split(','))) if phase!='fit' else (int(v),-1) for v in args.only]
    assert set(take)<=set(order) and len(set(take))==len(take)
    order=take
for sid,b in order:
    if phase=='fit':pat=fitname(sid)+'_*/complete.json'
    else:pat=worker(phase,sid,b)+'_*/done.json'
    assert not list((ROOT/'runs').glob(pat)),pat
print('upper bound on hours',sum(limit[STREAMS[s][1]] for s,b in order)/60)
with open(prefix+'_ids.txt','x') as f,open(prefix+'_commands.txt','x') as history:
    for j,(s,b) in enumerate(order):
        slot=j%len(slots)
        dep=['--dependency=afterany:'+slots[slot]] if slots[slot] else []
        cap=limit[STREAMS[s][1]]
        call=['src/ms_fit.py',str(s),sig] if phase=='fit' else ['src/ms_worker.py',phase,str(s),str(b),sig]
        title='ed-ms-'+phase[0]+str(s)+('' if b==-1 else '-'+str(b))
        cmd=['sbatch','--parsable','--job-name='+title,'--gres=gpu:'+gpu(s)+':1','--time=00:'+str(cap)+':00',
            '--exclude='+','.join('atl1-1-03-'+v+'-0' for v in avoid),*dep,'jobs/run.sh',*call]
        job=subprocess.check_output(cmd,text=True).strip()
        assert job.isdecimal()
        print(job,file=f,flush=True)
        print(job,shlex.join(cmd),file=history,flush=True)
        print(job,s,b,gpu(s),dep)
        slots[slot]=job
    print('remaining',slots)
