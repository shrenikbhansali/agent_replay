"""Recompute all tables with the same known-law cutting-plane check."""
import subprocess,shlex
from pathlib import Path

if __name__=='__main__':
    tasks=[(t,m,str(s)) for t in ['wmt','rubric','judgment','utility'] for m in ['olmo1','olmo7'] for s in ([11] if m=='olmo7' else [11,23,47])]
    tasks+=[('qa','olmo7','101')]
    slots=[None]*6
    with open('logs/fraction_verified_ids.txt','x') as f,open('logs/fraction_verified_commands.txt','x') as cmds:
        for j,(t,m,s) in enumerate(tasks):
            dep=slots[j%len(slots)]
            when=[] if not dep else ['--dependency=afterany:'+dep]
            cmd=['sbatch','--parsable','--job-name=ed-fracV-'+t+'-'+m+'-'+s,*when,'jobs/cone.sh','src/fraction_real.py',t,m,s]
            jid=subprocess.check_output(cmd,text=True).strip()
            print(jid,file=f,flush=True);print(jid,shlex.join(cmd),file=cmds,flush=True)
            print(jid,cmd[2])
            slots[j%len(slots)]=jid
