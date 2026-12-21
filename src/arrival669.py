"""Program availability under distinct written descriptions of the same ALFRED trial."""
import sqlite3,os,sys,itertools,collections,functools
import reissue663 as cur
from reissue663 import ROOT,Path,hx,sha,put,load,lib,audit,lessons
import manifest654 as trace
OUT=ROOT/'results/program/669'
LOCK=OUT/'verified.json'
DOC=ROOT/'notes/669_pre.md'
def pins():
    return {str(p.resolve().relative_to(ROOT)):sha(p)for p in (DOC,Path(__file__),cur.LOCK,cur.orders.REF,Path(cur.__file__),Path(lib.__file__))}
def register():
    stamp=pins()
    assert cur.pins()==load(cur.LOCK)['pins']
    keys=cur.release('keys')
    trials={};items={};by={}
    table=cur.release('helper')['maps']
    for j in range(6):
        for x in cur.release('train'+str(j)):
            k=x['case'];items[k]=x;by[k]=j
            identity='/'.join(keys[k].split('/')[2:4])
            assert k==hx(keys[k])and identity not in trials
            trials[identity]=k
    assert len(items)==len(trials)==192
    streams={};counts={};raw_counts={}
    for seq in range(1,6):
        schedule=[];full=0;raw=0;n=0
        for j in range(7):
            p=trace.SRC/'embodied_split/behavior_il'/f'embodied_data_disjoint_rand{seq}_cls1_task{j}.json'
            assert sha(p)==load(cur.orders.REF)['pins'][str(p.relative_to(ROOT))]
            rows=load(p);[family]={r['klass']for r in rows}
            raw+=len(rows)
            if family not in table:continue
            code=table[family];block=[]
            for r in rows:
                task=r['task'];k=trials.get(task['task'])
                if k:
                    full+=1
                    if task['repeat_idx']<2:
                        assert by[k]==code
                        block.append((k,task['repeat_idx']));n+=1
            assert len(block)==len(set(block))==64 and len({k for k,j in block})==32
            schedule.append((code,block))
        assert n==384 and raw==21023 and len(schedule)==6
        raw_counts[seq]=dict(raw=raw,within=full,projected=n,order=[c for c,b in schedule])
        for mode in 'DGS':
            story=[];stats=collections.Counter();study=[]
            for code,block in schedule:
                first={};last={};where={}
                for k,v in block:
                    if k not in first:first[k]=v
                    else:last[k]=v
                assert len(last)==len(first)==32
                pairs=[((k,v),(k,last[k]))for k,v in first.items()]
                feed={'D':block,'G':[x for p in pairs for x in p],'S':[p[j]for j in (0,1)for p in pairs]}[mode]
                assert set(feed)==set(block)and len(feed)==64
                story.append((code,feed))
                seen=set();birth=None;trial=set();records=0;naive=None
                block_counts=[]
                for b in range(4):
                    q=feed[16*b:16*b+16]
                    old=sum(k in seen for k,v in q)
                    currently={k for k,v in q if k not in seen}
                    stats['previous']+=old;stats['unique']+=len(currently)
                    stats['samebatch']+=len(q)-old-len(currently)
                    block_counts.append((old,len(currently)))
                    for z,(k,v) in enumerate(q):
                        if lib.infer(items[k]):
                            trial.add(k);records+=1
                            if naive is None and records>=3:naive=b*16+z+1
                            if birth is None and len(trial)>=3:birth=b*16+z+1
                    assert len(trial)>=3
                    seen.update(currently)
                assert birth>=naive and len(seen)==32
                study.append(dict(code=code,independent=birth,by_row=naive,batches=block_counts))
            assert sum(stats.values())==384 and stats['unique']==192
            name=str(seq)+mode
            streams[name]=story;counts[name]=dict(**stats,details=study)
            print(name,dict(stats),[d['independent']for d in study],flush=True)
    assert stamp==pins()
    outputs={n:put(OUT/(n+'.json'),story)for n,story in streams.items()}
    print('verified',put(LOCK,dict(pins=stamp,files=outputs,reports=counts,raw=raw_counts,job=os.environ['SLURM_JOB_ID'])))
def order(code):
    p=OUT/(code+'.json');z=load(LOCK)
    assert z['pins']==pins()and sha(p)==z['files'][code]
    return load(p)
if __name__=='__main__':
    os.umask(0o077);register()
