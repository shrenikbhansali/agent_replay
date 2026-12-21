import subprocess,shlex
from pathlib import Path
import sys

if __name__=='__main__':
    kinds=sys.argv[1:]
    pairs=[('olmo1',11),('olmo1',23),('olmo1',47),('olmo7',11)]
    slots=[None]*8
    i=0
    for k in kinds:
        with open('logs/esa_'+k+'_ids.txt','x') as out,open('logs/esa_'+k+'_commands.txt','x') as log:
            for m,s in pairs+([('length',1),('rate',1)] if k=='reference' else []):
                script='jobs/cone.sh' if k in ['constants','proportional'] else 'jobs/cpu.sh'
                dep=slots[i%len(slots)]
                if m=='olmo7' and not list(Path('runs').glob('esa_olmo7_11_*/done.json')) and not dep:dep='7760997'
                wait=['--dependency=afterany:'+dep] if dep else []
                cmd=['sbatch','--parsable',*wait,'--job-name=ed-e'+k[:4]+'-'+m+'-'+str(s),script,'src/esa_studies.py',k,m,str(s)]
                jid=subprocess.check_output(cmd,text=True).strip()
                print(jid,file=out,flush=True);print(jid,shlex.join(cmd),file=log,flush=True)
                print(jid,k,m,s)
                slots[i%len(slots)]=jid;i+=1
