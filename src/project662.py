"""Curator crosswalk from an independently released embodied replay sequence to enrolled text games."""
import sqlite3,sys,os,collections
import manifest654 as trace
import library594 as lib
from library594 import ROOT,Path,sha,hx,load,put,audit,lessons
OUT=ROOT/'results/program/662'
LOCK=OUT/'verified.json'
DOC=ROOT/'notes/662_pre.md'
REF=trace.OUT/'summary.json'
def pins():
    pre=load(REF)
    assert sha(REF)=='43ffdecc258e4043eaf8729fcf4a1a1d64e4943bd2d95a5fa79ce1f0cc35e87f'
    assert all(sha(ROOT/k)==v for k,v in pre['pins'].items())
    return {str(p.resolve().relative_to(ROOT)):sha(p)for p in (Path(__file__),DOC,REF,Path(lessons.__file__),lessons.LOCK,Path(audit.__file__),audit.LOCK)}
def counts(keys):
    assert len(set(keys))==len(keys)
    old=set();first=0;seen=0;dupe=0;full=0
    for i in range(0,len(keys),16):
        group=set()
        for ident,j in keys[i:i+16]:
            if ident in old:seen+=1
            elif ident in group:dupe+=1
            else:first+=1
            group.add(ident)
        full+=len(group)
        old.update(group)
    assert first==len(old)and first+seen+dupe==len(keys)
    return dict(rows=len(keys),plans=first,previous=seen,current_first_batch=dupe,within_any_batch=len(keys)-full)
def run():
    sig=pins();groups,desc=audit.enrolled()
    train=groups['warm']+groups['acquire'];probe=groups['probe']
    key={'/'.join(n.split('/')[2:4]):hx(n)for n in train+probe}
    enrolled={hx(n)for n in train}
    assert len(key)==816 and len(enrolled)==696
    total=sum(len(x['annotations'])for x in desc.values());assert total==2537
    files={};report={}
    for seed in (1,2,3):
        blocks=[];reads=[];classes=[]
        for j in range(7):
            p=trace.SRC/'embodied_split/behavior_il'/f'embodied_data_disjoint_rand{seed}_cls1_task{j}.json'
            data=load(p);[name]={r['klass']for r in data}
            accepted=[]
            for r in data:
                v=r['task'];cur=key.get(v['task'])
                if not cur:continue
                idx=v['repeat_idx']
                assert cur in desc and 0<=idx<len(desc[cur]['annotations'])
                reads.append((cur,idx))
                if cur in enrolled:accepted.append((cur,idx))
            if accepted:blocks.append(accepted);classes.append(name)
        assert len(set(reads))==len(reads)
        raw=sum(blocks,[]);first=[];used=set()
        for x in raw:
            if x[0]not in used:first.append(x)
            used.add(x[0])
        shuffled=sum([sorted(b,key=lambda z:hx([10662,'shuffle',z]))for b in blocks],[])
        reports=dict(order=classes,all_read=len(reads),all_games=len({u for u,j in reads}),train=counts(raw),
                         shuffled=counts(shuffled),first=counts(first),sizes=[len(b)for b in blocks])
        report[str(seed)]=reports
        files[str(seed)]=put(OUT/f'order{seed}.json',blocks)
        print(seed,reports,flush=True)
    assert pins()==sig
    print('verified',put(LOCK,dict(summary=report,pins=sig,files=files,job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':
    os.umask(0o077);run()
