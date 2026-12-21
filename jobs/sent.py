"""Launch one fixed stage, skipping empty lists."""
from pathlib import Path
import sys,shlex,subprocess
sys.path.insert(0,'src')
from sent import *

if __name__=='__main__':
    stage,tag=sys.argv[1:3]
    assert stage in STAGES
    file=DEST/(stage+'.json')
    plan=load(file)
    signature=digest(file)
    assert digest(DEST/(stage+'.npz'))==plan['file']
    assert digest(PLAN)==plan['plan']
    jobs=sys.argv[3:] or list(plan['count'])
    assert len(jobs)<=8
    miss='014-16,014-9,011-23,010-25,010-10,015-9'.split(',')
    exclude=','.join('atl1-1-03-'+u+'-0' for u in miss)
    key='logs/sent_'+stage+'_'+tag
    with open(key+'_ids.txt','x') as rec,open(key+'_commands.txt','x') as commands:
        for name in jobs:
            n=plan['count'][name]
            if not n:continue
            assert not list((ROOT/'runs').glob('sent_'+stage+'_'+name+'_*/done.json'))
            dev='h100' if name in ('olmo1d','olmo1s','zd','zs') else 'h200'
            lim=50 if n>51000 else (33 if n>20000 else 18)
            call=['sbatch','--parsable','--gres=gpu:'+dev+':1','--exclude='+exclude,
                  '--job-name=ed-sent-'+stage+'-'+name,'--time=00:'+str(lim)+':00',
                  'jobs/run.sh','src/sent_eval.py',stage,name,signature]
            job=subprocess.check_output(call,text=True).strip()
            assert job.isdecimal()
            print(job,file=rec,flush=True);print(job,shlex.join(call),file=commands,flush=True)
            print(job,name,stage,n,dev,signature)
