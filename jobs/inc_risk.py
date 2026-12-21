"""Submit post-validation CPU analyses."""
import sys,subprocess
import shlex
tag,*spec=sys.argv[1:]
with open('logs/inc_risks_'+tag+'_ids.txt','x') as rec,open('logs/inc_risks_'+tag+'_commands.txt','x') as out:
    for arg in spec:
        sid,*deps=arg.split(',')
        assert sid.isdecimal() and all(v.isdecimal() for v in deps)
        prefix=[] if not deps else ['--dependency=afterok:'+':'.join(deps)]
        cmd=['sbatch','--parsable','--job-name=ed-inc-risks-'+sid,*prefix,'jobs/cpu.sh','src/inc_risk.py',sid]
        uid=subprocess.check_output(cmd,text=True).strip()
        assert uid.isdecimal()
        print(uid,file=rec,flush=True)
        print(uid,shlex.join(cmd),file=out,flush=True)
        print(uid,sid,flush=True)
