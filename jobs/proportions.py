import subprocess,sys,shlex
from pathlib import Path
if __name__=='__main__':
    v=sys.argv[1]
    tasks=[(t,m,str(s)) for t in ['wmt','rubric','judgment','utility'] for m in ['olmo1','olmo7'] for s in ([11] if m=='olmo7' else [11,23,47])]
    if v=='first':tasks=tasks[:1]
    elif v=='more':tasks=tasks[1:]
    elif v=='qa':tasks=[('qa','olmo7','101')]
    else:raise KeyError(v)
    with open('logs/fraction_'+v+'_ids.txt','x') as f,open('logs/fraction_'+v+'_commands.txt','x') as cmds:
        for t,m,s in tasks:
            cmd=['sbatch','--parsable','--job-name=ed-frac-'+t+'-'+m+'-'+s,'jobs/cone.sh','src/fraction_real.py',t,m,s]
            jid=subprocess.check_output(cmd,text=True).strip()
            print(jid,file=f,flush=True);print(jid,shlex.join(cmd),file=cmds,flush=True)
            print(jid,cmd[2])
