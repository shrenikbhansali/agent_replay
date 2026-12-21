"""Submit the next auditable CPU stage. No inference worker reads a test key."""
import subprocess
from pathlib import Path
import sys,shlex
step,tag=sys.argv[1:3]
assert step in ('request','commit','validate')
jobs=sys.argv[3:]
with open('logs/inc_'+step+'_'+tag+'_ids.txt','x') as rec,open('logs/inc_'+step+'_'+tag+'_commands.txt','x') as cmds:
    for p in jobs:
        sid,dep=p.split(',')
        assert sid.isdecimal() and dep.isdecimal()
        cmd=['sbatch','--parsable','--job-name=ed-inc-'+step+'-'+sid,'--dependency=afterok:'+dep,
            'jobs/cpu.sh','src/inc_stage.py',step,sid]
        uid=subprocess.check_output(cmd,text=True).strip()
        assert uid.isdecimal()
        print(uid,file=rec,flush=True);print(uid,shlex.join(cmd),file=cmds,flush=True)
        print(uid,step,sid,dep,flush=True)
