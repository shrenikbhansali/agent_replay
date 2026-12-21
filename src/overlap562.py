"""What was available before a learning opportunity? No longitudinal response file is opened."""
import sqlite3,os,collections
import flow555 as flow
from flow555 import ROOT,Path,hx,sha,put,src,t,DS,core,parser
frame=src.frame
PATH=ROOT/'results/program/562'
DOC=ROOT/'notes/562_pre.md'
def warm_keys(d):
    if d=='home':return frame.home.panels()['bank']
    if d=='grid':return [(t,s)for s in range(12200,12212)for t in frame.protect.pilot()['seeds']]
    return list(core.shop.goals())
def features(d,keys):
    data=frame.metadata(d,keys)
    for k,x in data.items():
        if d=='home':
            for tag,f in [('operation_object',('family','noun')),('operation_room',('family','room')),
                        ('triple',('family','noun','room'))]:
                x[tag]=hx([x[j]for j in f])
    return {hx(k):z for k,z in data.items()}
def compare(signals,old,target):
    assert set(old).isdisjoint(target)and len(set(target))==len(target)and target
    by={}
    for k in signals[target[0]]:
        now={signals[i][k]for i in target}
        prior={signals[i][k]for i in old}
        novel=[i for i in target if signals[i][k]not in prior]
        by[k]=dict(n=len(target),unique=len(now),old=len(prior),shared=len(prior&now),unknown=len(novel),held=novel)
    return by
def run():
    parser.prepare()
    stages=[];ledger={};inputs={}
    for d in DS:
        keys=warm_keys(d);init=t.read(d);train=src.history(d)
        warm={x['case']:x['approved']for x in init};other={x['case']:x['approved']for x in train}
        assert set(map(hx,keys))==set(warm)
        learning=frame.requests(d,'I');test=frame.requests(d,'probe')
        allkeys=keys+learning+test
        assert len(set(allkeys))==len(allkeys) and set(map(hx,learning))==set(other)
        tags=features(d,allkeys);probes=list(map(hx,test))
        whos={**warm,**other}
        inputs[d]=dict(init=hx(init),data=hx(train),keys=hx(allkeys))
        ledger[d]=tags
        for order in ('I','B','R'):
            prior=list(warm)
            for stage in range(7):
                nextkeys=list(map(hx,frame.requests(d,order,stage+1)))if stage<6 else []
                for condition in ('all','approved'):
                    old=prior if condition=='all'else [i for i in prior if whos[i]]
                    for phase,target in [('probe',probes),('learning',nextkeys)]:
                        if not target:continue
                        info=compare(tags,old,target)
                        if order=='I'and phase=='probe'and stage in (0,6):
                            print(d,condition,stage,{k:u['unknown']for k,u in info.items()},flush=True)
                        stages.append(dict(d=d,order=order,after=stage,condition=condition,target=phase,info=info,
                                            past=hx(old),now=hx(target),n=len(old)))
                prior.extend(nextkeys)
            assert set(prior)==set(whos)
    pins={str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),DOC,frame.FILE,ROOT/'src/timeline547.py',
                    ROOT/'src/flow555.py',ROOT/'src/skill510.py',ROOT/'src/collect548.py',ROOT/'src/record531.py']}
    PATH.mkdir(parents=True,exist_ok=False)
    print('done',put(PATH/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],sources=inputs,pins=pins,
        records=put(PATH/'attributes.json',ledger),changes=put(PATH/'exposures.json',stages))))
if __name__=='__main__':
    os.umask(0o077);run()
