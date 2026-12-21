"""Issue a fixed list of Slurm jobs for one signed migration phase."""
from pathlib import Path
import sys,shlex,subprocess,argparse
sys.path.insert(0,'src')
from migration import *


def submit(a):
    ref=plan(a.phase);info=load(ref)
    slots=[None if t=='free' else str(int(t)) for t in a.slots]
    assert 1<=len(slots)<=8
    busy=[k for k in slots if k]
    assert len(set(busy))==len(busy)
    if a.phase=='screen':items=[(2,0,0),(3,0,0),(0,0,0),(1,0,0)]
    elif a.phase=='review':items=[(-1,j,0) for j in (1,2)]
    else:
        items=[]
        for tag,n in info['count'].items():
            side,t,part=(int(s[1:]) for s in tag.split('_'))
            if n:items.append((t,side,part))
        items.sort(key=lambda v:(v[0]!=2,v[0]!=3,-v[1],v[2]))
    if a.only:items=[tuple(int(z) for z in x.split(',')) for x in a.only]
    assert len(items)==len(set(items))
    avoid='014-16,014-9,011-23,010-25,010-10,015-9,015-30,015-23'.split(',')
    prefix='logs/mig_'+a.phase+'_'+a.tag
    with open(prefix+'_ids.txt','x') as rec,open(prefix+'_commands.txt','x') as cmd:
        for j,(t,side,part) in enumerate(items):
            assert not list((ROOT/'runs').glob(runfile(a.phase,t,side,part)+'_*/done.json'))
            device='h200' if j%2==0 else 'h100'
            limit=55 if t in (-1,2,3) else (25 if side else 18)
            b=j%len(slots)
            dep=['--dependency=afterany:'+slots[b]] if slots[b] else []
            name='ed-mig-'+a.phase[0]+str(t)+'-'+str(side)+'-'+str(part)
            args=['sbatch','--parsable','--job-name='+name,'--gres=gpu:'+device+':1',
                  '--time=00:'+str(limit)+':00','--exclude='+','.join('atl1-1-03-'+q+'-0' for q in avoid),*dep,
                  'jobs/run.sh','src/migration_worker.py',a.phase,str(t),str(side),str(part),digest(ref)]
            job=subprocess.check_output(args,text=True).strip()
            assert job.isdecimal()
            print(job,file=rec,flush=True)
            print(job,shlex.join(args),file=cmd,flush=True)
            print(job,a.phase,t,side,part,device,dep,flush=True)
            slots[b]=job


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('screen','review','verify'))
    p.add_argument('tag')
    p.add_argument('--slots',nargs='+',required=True)
    p.add_argument('--only',nargs='+')
    submit(p.parse_args())
