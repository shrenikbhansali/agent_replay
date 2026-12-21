from pathlib import Path
import subprocess as sp,shlex
with Path('logs/stress_ids.txt').open('x') as ids,Path('logs/stress_commands.txt').open('x') as cmds:
    for dataset in ('routes','wmt','rubric','judgment','utility'):
        for model,seed in [('olmo1',11),('olmo1',23),('olmo1',47),('olmo7',11)]:
            if dataset=='routes' and model=='olmo7':continue
            cmd=['sbatch','--parsable',f'--job-name=ed-rb-{dataset}-{model}-{seed}','jobs/cpu.sh',
                 'src/sensitivity.py',dataset,model,str(seed)]
            n=sp.check_output(cmd,text=True).strip()
            print(n,dataset,model,seed)
            print(n,file=ids,flush=True)
            print(n,shlex.join(cmd),file=cmds,flush=True)
