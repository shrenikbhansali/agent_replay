"""Send a single finite list of replay tasks."""
import sys,subprocess,shlex,argparse
sys.path.insert(0,'src')
from stability import *

p=argparse.ArgumentParser()
p.add_argument('tag')
p.add_argument('--only',nargs='+')
p.add_argument('--slots',nargs='+',required=True)
a=p.parse_args()
signature=digest(PROOF)
validate(signature)
plan=parts() if not a.only else [(v,int(i),int(j)) for code in a.only for v,i,j in [code.split(',')]]
assert all(q in parts() for q in plan) and len(set(plan))==len(plan)
slots=[None if b=='free' else str(int(b)) for b in a.slots]
assert 1<=len(slots)<=8
assert len([k for k in slots if k])==len({k for k in slots if k})
prefix='logs/stability_'+a.tag
exclude='014-16,014-9,011-23,010-25,010-10,015-9,015-30,015-23'.split(',')
with open(prefix+'_ids.txt','x') as rec,open(prefix+'_commands.txt','x') as cmd:
    for j,(v,side,part) in enumerate(plan):
        assert not list((ROOT/'runs').glob(runkey(v,side,part)+'_*/done.json'))
        option,device=config(v)
        b=j%len(slots)
        dep=['--dependency=afterany:'+slots[b]] if slots[b] else []
        name=f'ed-stab-{v}-{side}-{part}'
        limit=45 if side==2 else 35
        args=['sbatch','--parsable','--job-name='+name,'--gres=gpu:'+device+':1',
              '--time=00:'+str(limit)+':00','--exclude='+','.join('atl1-1-03-'+q+'-0' for q in exclude),*dep,
              'jobs/run.sh','src/stability_worker.py',v,str(side),str(part),signature]
        job=subprocess.check_output(args,text=True).strip()
        assert job.isdecimal()
        print(job,file=rec,flush=True)
        print(job,shlex.join(args),file=cmd,flush=True)
        print(job,name,device,dep,flush=True)
        slots[b]=job
print(slots)
