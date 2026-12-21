"""Rebuild prompts, costs and key actions before an evaluator joins private simulator observations."""
from plan478 import ROOT,OUT,DOC,SEEDS,LETTERS,MODES,load,read,write,sha,training,batches,test,files,args,name,ordered,adjust,sys,os,Path
from board478 import material,catalogue
import numpy as np,math
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(ROOT/'models/olmo7'),local_files_only=True,trust_remote_code=False)
def pars(stage):
    assert stage in ('one','all')
    seeds=SEEDS[:1]if stage=='one'else SEEDS
    return [f'B{SEEDS[0]}']+[v+str(k)for k in seeds for v in MODES]
def context():
    from sql_write import show
    doc=load();tr=tokenizer()
    assert material()==doc
    ids,prompt=zip(*ordered(tr,doc))
    labels=tr(list(LETTERS),add_special_tokens=False).input_ids
    assert all(len(row)==1 for row in labels)
    n=np.array([len(q)for q in tr(list(prompt),add_special_tokens=False).input_ids])
    train={}
    for v in MODES:
        enc=tr([show(tr,text)for text,k in training(doc,v)],add_special_tokens=False).input_ids
        train[v]=np.array(list(map(len,enc)))
    assert np.array_equal(train['M'],train['P'])and np.array_equal(train['P'],train['U'])
    return dict(ids=ids,labels=[l[0]for l in labels],n=n,train=train,doc=doc)
def sizes(n):
    return int(n.sum()),int((int(max(n))+7)//8*8*len(n))
def verify(job,c):
    [f]=(ROOT/'runs').glob('dispatch478_*_'+job+'/complete.json')
    d=f.parent;x=read(d/'args.json')
    a=args(x['k'],x['v']);z=read(f)
    assert z['job']==job and x==vars(a)and d.name==name(a)+'_'+job and z['board']==sha(DOC)
    env=read(d/'environment.json')
    assert env['model']==read(ROOT/'env/olmo7.json')and env['seed']==a.k and env['ids']==c['labels']
    assert env['choices']==a.labels and env['rank']==8 and env['target']=='full'
    pins=read(d/'hashes.json')
    assert pins=={p.name:sha(p)for p in files()}and all(sha(d/'code'/n)==v for n,v in pins.items())
    assert z['trace']==sha(d/'train.json') and z['answers']==sha(d/'actions.json')
    assert max(z['before'],z['after'])<.2
    t=read(d/'train.json');p=sizes(c['n'][:3])
    counts=dict(train=0,eval=2*p[0],train_padded=0,eval_padded=2*p[1],steps=0)
    if a.v=='B':assert t==dict(trace=[],steps=[])and z['adapter']is None
    else:
        assert z['adapter']==sha(d/'adapter.safetensors')
        expected=batches(a.k,len(c['train'][a.v]))
        assert t['steps']==expected and len(t['trace'])==len(expected)==69
        for j,(row,ix)in enumerate(zip(t['trace'],expected)):
            n,pad=sizes(c['train'][a.v][ix])
            assert (n,pad)==(row['input'],row['padded'])
            assert row['lr']==adjust(j,len(expected),a.lr)and all(math.isfinite(row[k])for k in ['loss','grad'])
            counts['train']+=n;counts['train_padded']+=pad;counts['steps']+=1
    assert counts==z['train_counts']
    for i in range(0,len(c['n']),a.eval_batch):
        n,pad=sizes(c['n'][i:i+a.eval_batch])
        counts['eval']+=n;counts['eval_padded']+=pad
    assert counts==z['counts']
    rows=read(d/'actions.json')
    assert [k for k,r in rows]==list(c['ids'])
    assert all(len(row)==6 and np.isfinite(row).all()for u,row in rows)
    scores={k:int(np.argmax(q))for k,q in rows}
    print('verified',d.name,counts,flush=True)
    return a.v+str(a.k),scores,dict(job=job,run=d.name,digest=sha(f),counts=counts,gpu=env['gpu'],wall=z['elapsed'])
def sources():return {p.name:sha(p)for p in files()+[Path(__file__)]}
def seal(stage,jobs):
    arms=pars(stage);c=context()
    assert len(jobs)==len(set(jobs))==len(arms)
    scores={};proofs={}
    for j in jobs:
        key,score,proof=verify(j,c)
        assert key not in scores
        scores[key]=score;proofs[key]=proof
    assert sorted(scores)==sorted(arms)
    doc=c['doc'];_,rows=test(doc);total={};costs={}
    length=dict(zip(c['ids'],map(int,c['n'])))
    # Store the key, not the result of the simulator action. The evaluator binds the chosen key.
    for u,row in rows.items():
        total[u]={v:{k:scores[v][uid]for k,uid in row.items()}for v in arms}
        costs[u]={k:length[uid] for k,uid in row.items()}
    dst=OUT/stage
    print('sealed',write(dst/'seal.json',dict(files=sources(),proofs=proofs,
         data=write(dst/'decisions.json',dict(keys=total,costs=costs)))))
def locked(stage):
    dst=OUT/stage
    z=read(dst/'seal.json')
    assert z['files']==sources()and z['data']==sha(dst/'decisions.json')and sorted(z['proofs'])==sorted(pars(stage))
    assert all(sha(ROOT/'runs'/v['run']/'complete.json')==v['digest']for v in z['proofs'].values())
    return read(dst/'decisions.json')
if __name__=='__main__':
    os.umask(0o077);seal(sys.argv[1],sys.argv[2:])
