"""Explicit finite CPU matrix with grading after validated model completions."""
from pathlib import Path
import sys,subprocess,shlex

if __name__=='__main__':
    assert len(list(Path('runs').glob('qa_*/done.json')))==12
    with open('logs/qa_cpu_ids.txt','x') as f,open('logs/qa_cpu_commands.txt','x') as log:
        def send(args,p=None):
            cmd=['sbatch','--parsable','--job-name=ed-qa-'+('-'.join(args[1:]) if p else 'grade')]
            if p:cmd+=['--dependency=afterok:'+p,'--kill-on-invalid-dep=yes']
            cmd+=['jobs/cone.sh' if 'local' in args else 'jobs/cpu.sh',*args]
            jid=subprocess.check_output(cmd,text=True).strip()
            print(jid,file=f,flush=True)
            print(jid,shlex.join(cmd),file=log,flush=True)
            print(jid,cmd[2],flush=True)
            return jid
        grade=send(['src/qa_grade.py'])
        for k in ['binary','ordinal','local']:
            for o in ['native','shuffle']+(['placebo'] if k=='binary' else []):
                for i in ([1,7] if k=='binary' else range(3)):
                    send(['src/qa_risk.py',k,o,str(i)],grade)
