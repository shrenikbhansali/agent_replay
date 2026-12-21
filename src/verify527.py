"""Reissue all simulated commands, check generated actions and grade the complete cohort."""
from open527 import *
from verify525 import write,choices,ALPHA
import statistics
def locked(m,j):
    from transformers import AutoTokenizer
    d=ROOT/'runs'/(name(m)+'_'+j);target=goals()
    doc=load(d/'complete.json')
    assert doc['pins']==proofs()and doc['order']==hx(list(target))and doc['job']==j
    assert sha(d/'history.jsonl')==doc['source']
    assert doc['server']['n']==len(target)==384 and m==doc['model']
    assert load(d/'args.json')==dict(m=m,seed=10527,tag='bank',limit=32)
    assert load(d/'hashes.json')=={f.name:sha(f)for f in files()}
    assert all(sha(d/'code'/f.name)==sha(f)for f in files())
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/f'env/{m}.json')and env['rank']==8 and env['seed']==10527
    assert env['target']=='full'and env['choices']==choices(m)and env['ids']==ALPHA['ids'][m]
    tr=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),trust_remote_code=False,local_files_only=True)
    from seal511 import FixedSize
    return d,doc,target,FixedSize(tr)
def reply(raw,tr):
    def agent(msgs,t):
        recs={}
        for k,q in msgs.items():
            rec=raw[k]['history'][t]['rec']
            check(tr,q,rec,32);recs[k]=rec
        for ks in groups({k:range(v['tokens'])for k,v in recs.items()},32,24576):
            assert all(recs[k]['padded']==recs[ks[-1]]['tokens']for k in ks)
            assert all(recs[k]['decwidth']==max(len(recs[i]['seq'])for i in ks)for k in ks)
        return recs
    return agent
def data(m,k,trial):
    h=trial['history'];reward=trial['reward'];done=trial['done']
    z=[x['rec']for x in h];c=collections.Counter(x['kind']for x in h)
    assert 1<=len(h)<=15 and 0<=reward<=1 and reward==h[-1]['reward']and done==h[-1]['end']
    assert done or (len(h)==15 and reward==0)
    return dict(case=hx(k),model=m,reward=reward,exact=int(reward==1),near=int(reward>=.9),settled=int(done),
          steps=len(h),queries=c['query'],clicks=c['button'],invalid=len(h)-c['query']-c['button'],
          format=c['format'],no_bar=c['search'],unavailable=c['unavailable'],same_text=sum(x['same']for x in h),
          repeated=sum(v['cmd']==u['cmd']for v,u in zip(h,h[1:])),shortened=sum(x['clip']>0 for x in h),
          calls=len(z),tokens=sum(x['tokens']for x in z),padded=sum(x['padded']for x in z),
          decode=sum(len(x['seq'])for x in z),decode_padded=sum(x['decwidth']for x in z),full32=sum(len(x['seq'])==32 for x in z))
def audit(m,j):
    t=time.monotonic()
    d,doc,target,tr=locked(m,j)
    keys=list(target);rows=[]
    with shop()as w,(d/'history.jsonl').open()as f:
        for i in range(0,len(keys),48):
            block={k:target[k]for k in keys[i:i+48]}
            raw=[]
            for k in block:
                u,r=json.loads(next(f));assert u==k;raw.append(r)
            fresh=batch(w,tr,block,reply(raw,tr))
            assert hx(raw)==hx(fresh)
            rows.extend(data(m,k,r)for k,r in zip(block,fresh))
            print('checked',i,len(rows),round(time.monotonic()-t,2),flush=True)
        assert not f.read().strip()
    assert w.summary==doc['server']
    tr.check()
    dest=OUT/m;dest.mkdir(exist_ok=False,parents=True)
    totals=dict(model=m,n=len(rows),wins=sum(x['exact']for x in rows),
                **{k:statistics.mean(x[k]for x in rows)for k in list(rows[0])[2:]})
    record={k:write(dest/k,v)for k,v in [('summary.csv',[totals]),('episodes.csv',rows)]}
    print(put(dest/'graded.json',dict(model=m,origin=j,job=os.environ['SLURM_JOB_ID'],receipt=sha(d/'complete.json'),
             grader=sha(Path(__file__)),files=record,wall=time.monotonic()-t)))
    print('cached vocab',tr.calls,tr.bound,tr.original,sha(ROOT/'src/seal511.py'))
    print('total',totals)
if __name__=='__main__':
    os.umask(0o077);audit(*sys.argv[1:])

