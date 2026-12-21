"""CL-ALFRED expert stream manifests and ER counts. Never imports the external repo."""
import os,math,hashlib,json,collections,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'external/cl-code/snumprlab--cl-alfred'
OUT=ROOT/'results/program/654'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def count(z):
    return dict(collections.Counter(z))
def expected(counts,n=484):
    # E(number of distinct base trajectory IDs in a uniform n-row subset).
    m=sum(counts.values())
    assert m>=n
    return sum(f*(1-math.prod((m-n-i)/(m-i) for i in range(k)))for k,f in count(counts.values()).items())
def apply(rows):
    traj=[r['task']['task']for r in rows]
    indexed=[(k,r['task']['repeat_idx'])for k,r in zip(traj,rows)]
    base=collections.Counter(traj)
    batch=16
    used=len(rows)//batch*batch
    within=sum(len(z)-len(set(z))for j in range(0,used,batch)for z in [traj[j:j+batch]])
    prior=sum(traj[i]==traj[i-1]for i in range(1,len(traj)))
    return dict(n=len(traj),distinct=len(base),indexed=len(set(indexed)),copies=count(base.values()),
        repeats=count(r['task']['repeat_idx']for r in rows),aug=count(str(r.get('swapColor'))for r in rows),
        adjacent=prior,current_in_batch=within,used=used,presentations=used*16,reviews=(used-16)*16,
        expected_resident=expected(collections.Counter(traj[:used]))),set(traj),set(indexed)
def run():
    paths=[Path(__file__).resolve(),ROOT/'notes/654_pre.md',ROOT/'external/cl-papers/2403.07548.txt']
    paths+=[SRC/f for f in ('models/model/seq2seq.py','methods/er_baseline.py','models/train/train_seq2seq.py','utils/data_loader.py')]
    tab={};seeds={}
    for partition,n in [('behavior_il',7),('environment_il',4),('environment_il_nosampling',4)]:
        for seed in range(1,6):
            lists=[];stages=[]
            for task in range(n):
                path=SRC/'embodied_split'/partition/f'embodied_data_disjoint_rand{seed}_cls1_task{task}.json'
                paths.append(path);data=json.loads(path.read_text())
                stages.append(dict(klass=count(r['klass']for r in data),n=len(data),distinct=len(set(r['task']['task']for r in data))))
                lists+=data
            obj,ids,indexed=apply(lists)
            ref=seeds.setdefault(partition,(ids,indexed))
            obj.update(shared_first=len(ids&ref[0]),indexed_first=len(indexed&ref[1]),stages=stages)
            tab[f'{partition}_{seed}']=obj
            print(partition,seed,obj['n'],obj['distinct'],obj['indexed'],obj['shared_first'],obj['current_in_batch'],round(obj['expected_resident'],2))
    entry=dict(job=os.environ['SLURM_JOB_ID'],pins={str(p.relative_to(ROOT)):sha(p)for p in paths},metrics=tab)
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'summary.json').write_text(json.dumps(entry,sort_keys=True))
    print('verified',sha(OUT/'summary.json'))
if __name__=='__main__':run()
