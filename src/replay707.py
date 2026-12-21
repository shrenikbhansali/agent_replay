"""Static reconstruction of STE's rehearsal selection, independent of any author runtime."""
import sqlite3,sys,os,json,hashlib,collections,math,statistics
from pathlib import Path
import numpy as np
from catalogue699 import ROOT,sha,write,put,hx
BASE=ROOT/'external/cl-code/microsoft--simulated-trial-and-error/llama-recipes'
ORIGIN='672459460e5985c2f0c25f30de8bde9052748532'
BLOBS={'data_proc_format.py':'dca6d451da563c9f1a0b0328622c54089ba5cc97','ft_datasets/tool_data_batches.json':'3bc504c2cb26f9cc9f8406081e662b3ac82f52e5',
     'ft_datasets/flan_v2_2k.json':'e26840c0278b928d7403505e81134f126041567a','jobs/run_ft_CL.sh':'b1d292b452ac7788ed86d12012fbe05b9e4df764',
     'sysmsg_dir/sysmsg_tool.json':'ab2b69ad9606030e546462443ae4075ec2fe5cc7'}
OUT=ROOT/'results/program/707'
def main():
    for file,name in BLOBS.items():
        x=(BASE/file).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(x)).encode()+b'\0'+x).hexdigest()==name
    raw=json.loads((BASE/'ft_datasets/tool_data_batches.json').read_bytes())
    gen=json.loads((BASE/'ft_datasets/flan_v2_2k.json').read_bytes())
    assert set(raw)=={'batch_'+str(i)for i in range(4)}
    batches=[raw['batch_'+str(i)]for i in range(4)]
    out=[];per=[];byround=[];origins=collections.defaultdict(set);tally=collections.Counter()
    ident=set()
    repeat=collections.Counter()
    for i,rows in enumerate(batches):
        assert all('action'in x and 'query'in x and 'observation'in x and 'final_ans'in x for x in rows)
        actions=collections.Counter(x['action']for x in rows)
        for u in actions:origins[u].add(i)
        size=round(.1*len(rows))
        sel=np.random.RandomState(i).choice(len(rows),size,replace=False).tolist()
        assert sel==np.random.RandomState(i).permutation(len(rows))[:size].tolist()
        assert len(set(sel))==len(sel)
        take=collections.Counter(rows[j]['action']for j in sel)
        qnorm=[' '.join(x['query'].lower().split())for x in rows]
        for u in actions:
            per.append(dict(batch=i,id=hx(u),total=actions[u],kept=take[u],rate=take[u]/actions[u],by_api=round(.1*actions[u]),replayed=int(i<3)))
        out.append(dict(batch=i,n=len(rows),queries=len(set(qnorm)),unique_incoming=len(set(qnorm)-ident),names=len(actions),
                     selected=size,retained_names=len(take),min_n=min(take[k]for k in actions),max_n=max(take.values()),
                     low=min(take[k]/actions[k]for k in actions),high=max(take[k]/actions[k]for k in actions),
                     per_api_n=sum(round(.1*k)for k in actions.values()),different=sum(take[x]!=round(.1*actions[x])for x in actions),
                     opportunities=3-i,sample=hx(sel)))
        ident.update(qnorm)
        repeat.update((x['action'],q)for x,q in zip(rows,qnorm,strict=True))
        for at in range(i+1,4):
            idx=np.random.RandomState(i).choice(len(rows),size,replace=False).tolist()
            assert sel==idx
            tally.update((i,j)for j in idx)
    for i,block in enumerate(batches):
        fresh=len(block)
        old=sum(out[j]['selected']for j in range(i))
        byround.append(dict(stage=i,fresh=fresh,old=old,example_count=2*(fresh+old),general=len(gen),n=2*(fresh+old)+len(gen),
                      old_slots=2*old,old_names=sum(out[j]['retained_names']for j in range(i)),general_unique=len(set(hx(x)for x in gen))))
    total=dict(rows=sum(map(len,batches)),names=len(origins),overlap=sum(len(y)>1 for y in origins.values()),queries=len(ident),
        query_action=len(repeat),distinct_replay=len(tally),replay=sum(tally.values()),exposures=dict(collections.Counter(tally.values())),
        unique_gen=len(set(hx(x)for x in gen)),raw_general=len(gen))
    OUT.mkdir(exist_ok=False,parents=True)
    digests={k:write(OUT/(k+'.csv'),v)for k,v in dict(batches=out,rounds=byround,api=per).items()}
    print(total,flush=True)
    print('verified',put(OUT/'verified.json',dict(origin=ORIGIN,files=BLOBS,code=sha(Path(__file__)),job=os.environ['SLURM_JOB_ID'],
        numpy=np.__version__,results=digests,table=total)))
if __name__=='__main__':
    os.umask(0o077);main()

