"""Submit one bounded set of jobs for the specified signed stage.

Each optional dependency slot is a *job* not a recurring trigger. One GPU
per job. Follows existing chains, with no automatic resubmission of failures.
"""
from pathlib import Path
import sys,shlex,subprocess,argparse
sys.path.insert(0,'src')
from cohort import *


def run(a):
    phase=a.stage;size=a.size
    key={'screen':'launch','review':'request','validation':'commit'}[phase]
    ref=path(size)/(key+'.json')
    plan=load(ref)
    signature=digest(ref)
    if phase=='screen':items=[(0,p) for p in range(PANELS)]
    elif phase=='review':items=[(1,-1),(2,-1)]
    else:items=[(0,-1)]+[(j,p) for p in range(PANELS) for j in (1,2)]
    if a.only:items=[tuple(map(int,t.split(','))) for t in a.only]
    slots=[None if v=='free' else str(int(v)) for v in a.slots]
    assert 1<=len(slots)<=8
    assert len(items)==len(set(items))
    prefix=f'logs/coh_{phase}_{size}_{a.tag}'
    avoid='014-16,014-9,011-23,010-25,010-10,015-9,015-23,015-30'.split(',')
    exclude=','.join('atl1-1-03-'+u+'-0' for u in avoid)
    with open(prefix+'_ids.txt','x') as rec,open(prefix+'_commands.txt','x') as cmd:
        for j,(side,part) in enumerate(items):
            assert not list(RUNS.glob(f'coh_{phase}_{size}_{side}_{part}_*/done.json'))
            if phase!='screen':
                n=plan['count'][f's{side}_{part}']
                if not n:continue
            else:n=N
            b=j%len(slots)
            limit=55 if size==13 else 35
            if n<26000:limit=30 if size==13 else 22
            # All requested sizes fit one accelerator.
            dev='h200' if (j%2==0 or size==13 and j%4==1) else 'h100'
            wait=[] if slots[b] is None else ['--dependency=afterany:'+slots[b]]
            args=['sbatch','--parsable','--gres=gpu:'+dev+':1','--exclude='+exclude,*wait,
                  '--job-name=ed-coh-'+phase[0]+str(size)+'-'+str(side)+'-'+str(part),
                  '--time=00:'+str(limit)+':00','jobs/run.sh','src/cohort_worker.py',phase,
                  str(size),str(side),str(part),signature]
            job=subprocess.check_output(args,text=True).strip()
            assert job.isdecimal()
            slots[b]=job
            print(job,file=rec,flush=True)
            print(job,shlex.join(args),file=cmd,flush=True)
            print(job,phase,size,side,part,dev,n,wait,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['screen','review','validation'])
    parser.add_argument('size',type=int,choices=SIZES)
    parser.add_argument('tag')
    parser.add_argument('--slots',nargs='+',required=True)
    parser.add_argument('--only',nargs='+')
    run(parser.parse_args())
