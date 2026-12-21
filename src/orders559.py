"""Task ID overlap only. The CITB release need not be checked out."""
import json,hashlib,re,subprocess,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/'external/cl-code/hyintell--CITB'
COMMIT='bf50533b5bced4c388691ecc75e26773da96b3fd'
def digest(b):return hashlib.sha256(b).hexdigest()
def run():
    files={}
    def get(path):
        raw=subprocess.check_output(['git','-c','core.hooksPath=/dev/null','show',COMMIT+':'+path],cwd=REPO)
        files[path]=digest(raw)
        values=[k.strip()for k in raw.decode().splitlines()if k.strip()]
        assert len(set(values))==len(values)
        assert all(re.match(r'^task[0-9]+_',s)for s in values)
        return values
    def ids(names):
        items=[int(re.match('task([0-9]+)',z)[1])for z in names]
        assert len(set(items))==len(items)
        return set(items)
    def split(name):return get('data/splits/CIT_splits/'+name+'.txt')
    path=ROOT/'results/program/503/split.json'
    local=ids(json.loads(path.read_text())['counts'])
    assert len(local)==15
    base=ids(split('multitask_100_train_tasks'))
    short=ids(split('cl_dialogue_tasks'));long=ids(split('cl_38_random_tasks'))
    output={}
    for name,cases in [('short',short),('long',long)]:
        tag='cl_dialogue_tasks'if name=='short'else'cl_dialogue_long_tasks'
        stream=[]
        for i in range(1,4):
            z=get('data/CIT_data/task_orders/stream='+tag+'/order'+str(i)+'.txt')
            stream.append(z)
        sets=[ids(z)for z in stream]
        output[name]=dict(n=len(cases),overlap=sorted(local&cases),initial=sorted(cases&base),
                 distinct_orders=len(set(tuple(r)for r in stream)),counts=list(map(len,sets)),
                 missing=[sorted(cases-s)for s in sets],additional=[sorted(s-cases)for s in sets],
                 final=[r[-1]for r in stream])
    meta=dict(source=digest(Path(__file__).read_bytes()),commit=COMMIT,local=digest(path.read_bytes()),files=files,
             initial=len(base),local_initial=sorted(base&local),short_only=sorted(short-long),
             common=sorted(short&long),**output)
    dest=ROOT/'results/program/559/orders.json'
    dest.parent.mkdir(exist_ok=True,parents=True)
    raw=json.dumps(meta,sort_keys=True,indent=2).encode()
    if dest.exists():assert dest.read_bytes()==raw
    else:
        with dest.open('xb')as w:w.write(raw)
    print(digest(raw),meta['local_initial'],len(meta['common']),output)
if __name__=='__main__':os.umask(0o077);run()
