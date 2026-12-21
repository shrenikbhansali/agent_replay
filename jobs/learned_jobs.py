"""Submit a specified finite list of study 121 jobs with afterany lane limits."""
import sys,shlex,subprocess,argparse
from datetime import datetime,timezone,timedelta
sys.path.insert(0,'src')
from learned import *

p=argparse.ArgumentParser()
p.add_argument('phase',choices=['paid','validation'])
p.add_argument('tag')
p.add_argument('--slots',nargs='+',required=True)
p.add_argument('--jobs',nargs='+')
p.add_argument('--cap',type=int)
p.add_argument('--used',type=float,required=True,help='All GPU hours including pending reservations')
p.add_argument('--extra-exclude',nargs='*',default=[])
args=p.parse_args()
design()
phase=args.phase
assert 1<=len(args.slots)<=8
lane=[None if z=='free'else int(z)for z in args.slots]
assert len(set(i for i in lane if i))==sum(bool(i)for i in lane)
targets=[(s,b)for s in (4,5,2,3,0,1)for b in range(2)]
if args.jobs:
    jobs=[tuple(map(int,z.split(','))) for z in args.jobs]
    assert set(jobs)<=set(targets) and len(jobs)==len(set(jobs))
    targets=jobs
cap=dict(fit=(7,9,14),paid=(5,8,13),validation=(5,8,13))[phase]
budgets=[args.cap or cap[s//2] for s,b in targets]
assert 0<min(budgets)<=max(budgets)<=55
assert 0<args.used+sum(budgets)/60<=72
assert datetime.now(timezone.utc)+timedelta(minutes=sum(budgets))<datetime(2026,12,16,1,30,tzinfo=timezone.utc)
signature=digest(dict(fit=PREP,paid=LAUNCH,validation=COMMIT)[phase])
logs='logs/learned_'+phase+'_'+args.tag
stations='015-9,014-16,010-10,013-26,014-9,011-23,010-25,015-30,015-23,015-16,011-28,011-3,017-2,011-18,010-20'.split(',')+args.extra_exclude
for s,b in targets:
    suffix=name(phase,s,b)+'_*/done.json'
    assert not list((ROOT/'runs').glob(suffix))
print('reservations + usage <=',round(args.used+sum(budgets)/60,5))
with open(logs+'_ids.txt','x')as f,open(logs+'_commands.txt','x')as saved:
    for t,((s,b),budget) in enumerate(zip(targets,budgets)):
        j=t%len(lane)
        req=['--dependency=afterany:'+str(lane[j])]if lane[j]else []
        tag=f'ed-lc{phase[0]}{s}'+('' if b<0 else '-'+str(b))
        work=['src/learned_worker.py',phase,str(s),str(b)]
        cmd=['sbatch','--parsable','--job-name='+tag,'--gres=gpu:'+gpu(s)+':1','--time=00:%02d:00'%budget,
            '--exclude='+','.join('atl1-1-03-'+v+'-0'for v in stations),*req,'jobs/run.sh',*work,signature]
        job=subprocess.check_output(cmd,text=True).strip()
        assert job.isdecimal()
        print(job,file=f,flush=True)
        print(job,shlex.join(cmd),file=saved,flush=True)
        lane[j]=int(job)
        print(job,tag,gpu(s),budget,req)
    print('end',lane)

