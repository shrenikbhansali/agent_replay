"""One finite CPU sweep, split into independent jobs by fit. Job time and resources in cpu.sh."""
from pathlib import Path
import shlex,subprocess as sp
from itertools import product
p=Path('logs/ordinal_wave_ids.txt')
with p.open('x') as ids,p.with_name('ordinal_wave_commands.txt').open('x') as cmds:
    for data,(model,seed) in product(('wmt','rubric','judgment','utility'),
                           [('olmo1',11),('olmo1',23),('olmo1',47),('olmo7',11)]):
        cmd=['sbatch','--parsable',f'--job-name=ed-od-{data}-{model}-{seed}','jobs/cpu.sh',
             'src/ordinal_risk.py',data,model,str(seed)]
        job=sp.check_output(cmd,text=True).strip()
        print(job,file=ids,flush=True)
        print(job,shlex.join(cmd),file=cmds,flush=True)
        print(job,data,model,seed)
