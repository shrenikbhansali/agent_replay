"""Single finite batch for one stage of 52. Pass exact commit digest to GPU jobs."""
import sys
import shlex
import subprocess
import hashlib
from pathlib import Path
sys.path.insert(0,'src')
from pros_paths import *


if __name__=='__main__':
    stage=sys.argv[1]
    label=sys.argv[2]
    slots=[v if v!='free' else None for v in sys.argv[3:]]
    assert 1<=len(slots)<=8 and stage in STAGES
    dest,link=assets(stage)
    signature=hashlib.sha256(link.read_bytes()).hexdigest()
    models=[v for k,pair in FAMILIES.items() for v in pair if label=='all' or (label=='o' and k.startswith('olmo')) or (label=='z' and k=='zephyr')]
    assert models and all((ROOT/'env'/f'{name}.json').is_file() for name in models)
    prefix='pros_'+stage+'_'+label
    miss='014-16,014-9,011-23,010-25,010-10,015-9'.split(',')
    exclude=','.join('atl1-1-03-'+u+'-0' for u in miss)
    with open('logs/'+prefix+'_ids.txt','x') as jobs, open('logs/'+prefix+'_commands.txt','x') as cmds:
        for j,name in enumerate(models):
            h='h100' if name.startswith('olmo1') or name=='zs' else 'h200'
            b=j%len(slots)
            wait=[] if not slots[b] else ['--dependency=afterany:'+str(slots[b])]
            call=['sbatch','--parsable','--gres=gpu:'+h+':1','--exclude='+exclude,'--job-name=ed-pros-'+stage+'-'+name,
                  '--time=00:20:00',*wait,'jobs/run.sh','src/pros_eval.py',stage,name,signature]
            jid=subprocess.check_output(call,text=True).strip()
            assert jid.isdecimal()
            slots[b]=jid
            print(jid,file=jobs,flush=True);print(jid,shlex.join(call),file=cmds,flush=True)
            print(jid,stage,name,h,signature)
