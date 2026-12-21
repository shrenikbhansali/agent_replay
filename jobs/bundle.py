"""List unsubmitted requests or send one finite Slurm batch from existing study plans."""
from pathlib import Path
import argparse,sys,subprocess,json
from cl_batch import transaction,ROOT
def cli():
    p=argparse.ArgumentParser()
    p.add_argument('tag',nargs='?')
    p.add_argument('studies',nargs='*')
    p.add_argument('--count',type=int,default=16)
    p.add_argument('--reserve',type=int,default=0)
    a=p.parse_args()
    plan=json.loads((ROOT/'jobs/pending_manifest.json').read_text())
    if not a.tag:
        q,done=transaction()
        print('active',q['total'],'gpu',q['gpu'],'room',q['room'],'tails',[v[0]for v in q['slots']])
        for k,g in plan.items():
            rest=[j for j in g if j[3]not in done]
            print(k,len(rest),'/',len(g),rest[0][0]if rest else '')
        return
    assert a.studies and a.tag.isalnum()and 0<a.count<=42
    calls=[]
    for code in a.studies:
        part=code.split(':')
        v=plan[part[0]]
        if len(part)>1:v=v[int(part[1]or '0'):int(part[2]or len(v))]
        calls.extend(v)
    path=ROOT/'logs'/f'cl_{a.tag}_submit.txt'
    assert not (ROOT/'logs'/f'cl_{a.tag}_ids.txt').exists()
    cmd=[sys.executable,'jobs/cl_batch.py',a.tag,str(a.count),'--reserve',str(a.reserve)]
    with path.open('a')as f:
        result=subprocess.run(cmd,input=json.dumps(calls),text=True,stdout=f)
    for line in path.read_text().splitlines():
        if line.startswith(('requested','upper','lane','GPUh')):print(line.split(' active [')[0],flush=True)
    sys.exit(result.returncode)
if __name__=='__main__':cli()
