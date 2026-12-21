"""Submit one predeclared finite Slurm matrix. Independent runs and folders for every cell."""
from pathlib import Path
import subprocess as sp
import sys
import json
import shlex
import itertools
import argparse


def submit(outputs,tasks,parents):
    dest=Path('logs')/(outputs+'_ids.txt')
    cmdfile=dest.with_name(outputs+'_commands.txt')
    if dest.exists() or cmdfile.exists():raise FileExistsError(dest)
    with dest.open('x') as ids,cmdfile.open('x') as log:
        for i,(gpu,name,time,args) in enumerate(tasks):
            lane=i%len(parents)
            dep=parents[lane]
            cmd=['sbatch','--parsable','--gres=gpu:'+gpu+':1',
                 '--exclude=atl1-1-03-014-16-0,atl1-1-03-014-9-0,atl1-1-03-011-23-0,atl1-1-03-010-25-0,atl1-1-03-010-10-0',
                 '--job-name='+name,'--time='+time]
            if dep:cmd+=['--dependency=afterany:'+str(dep)]
            cmd+=['jobs/run.sh',*args]
            jid=sp.check_output(cmd,text=True).strip()
            assert jid.isdecimal()
            parents[lane]=jid
            print(jid,file=ids,flush=True)
            print(jid,shlex.join(cmd),file=log,flush=True)
            print(jid,name)


if __name__=='__main__':
    tasks=[]
    for dataset,seed in [('clinc',23),('bank',23),('clinc',47),('bank',47)]:
        for arm in ['static','observed','ipw','partial','paired','mixed','fine','uniform']:
            gpu='h200' if arm in ('ipw','paired','mixed') else 'h100'
            tasks.append((gpu,'ed-'+dataset+'-'+arm+'-'+str(seed),'00:15:00',
                 ['src/route_train.py','olmo1',dataset,str(seed),arm]))
    for dataset in ('clinc','bank'):
        tasks.append(('h100','ed-'+dataset+'-uniform-11','00:15:00',
                      ['src/route_train.py','olmo1',dataset,'11','uniform']))
    parents=list(sys.argv[1:])
    assert len(parents)<=6
    submit('route_repl',tasks,parents+[None]*(6-len(parents)))
