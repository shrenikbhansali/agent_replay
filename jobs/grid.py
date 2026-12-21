"""Frozen grid shards, parent lanes and hardware. No repeated polling."""
import sys,shlex,subprocess
from pathlib import Path


def main():
    first=sys.argv[1]=='first'
    assert first or sys.argv[1]=='rest'
    tasks=[]
    for part in range(4):
        for s in ['s','d','']:
            tasks.append(('olmo7'+s,part))
            if part<2:tasks.append(('olmo1'+s,part))
    head=tasks[:2]
    tasks=[v for v in tasks if (v in head)==first]
    parents=[None if v=='free' else v for v in sys.argv[2:]]
    miss='014-16,014-9,011-23,010-25,010-10,015-9'.split(',')
    exclude=','.join('atl1-1-03-'+u+'-0' for u in miss)
    label='grid_'+sys.argv[1]
    with open('logs/'+label+'_ids.txt','x') as f,open('logs/'+label+'_commands.txt','x') as cmds:
        for i,(name,part) in enumerate(tasks):
            assert Path('external/qa-grid-v1/manifest.json').exists()
            lane=i%len(parents)
            h=name.startswith('olmo7')
            k='h200' if h else 'h100'
            cmd=['sbatch','--parsable','--gres=gpu:'+k+':1','--exclude='+exclude,
                 '--job-name=ed-grid-'+name+'-'+str(part),'--time=00:'+('55' if h else '35')+':00']
            if parents[lane]:cmd+=['--dependency=afterany:'+parents[lane]]
            cmd+=['jobs/run.sh','src/grid_eval.py',name,str(part)]
            jid=subprocess.check_output(cmd,text=True).strip()
            print(jid,file=f,flush=True);print(jid,shlex.join(cmd),file=cmds,flush=True)
            print(jid,name,part,flush=True)
            parents[lane]=jid

if __name__=='__main__':main()
