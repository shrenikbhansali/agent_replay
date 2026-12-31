"""Build alternate frozen cohorts. Initially output only exclusions and a dyadic table."""
import hashlib,json,os,sys
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as Q
import numpy as np
from rank2.generator_plan import sha,ROOT,TASKS,P,SCREEN,AIMS,forecast
from rank2.panel import build,Panel,load,BASE
from rank2.structure import PRIVATE,pq
from rank2.cohort import FOLDS,split
from rank2.trajectory import exact
from rank2.decision import save
BLIND=ROOT/'prereg/rank2_generators_blind.md'
READOUT=ROOT/'prereg/rank2_generators_dyadic.json'
POWERS=[2,4,8,16,32]
ORIG='qwen2.5-1.5b'

def ordered(joins,task):
    g,src,ref=TASKS[task]
    block=[q for q in joins if q['setting']==g and q['source']==src]
    if g=='llama3.2-3b':
        roles={}
        for q in block:
            if not q['clean_paired']:continue
            role,=[r for t,x,r,k in q['prior'] if t==ref and x==q['id'] and r and k=='id']
            roles[q['id']]=role
        for role in FOLDS:
            assert set(i for i,r in roles.items() if r==role)<=set(split(ref,role))
    else:
        roles={q['id']:'new' for q in block if q['fresh_disjoint']}
    def key(q):
        b=json.dumps(['rank2-gen-20261231',g,q],separators=(',',':')).encode()
        return hashlib.sha256(b).hexdigest()
    return sorted(roles,key=key),roles

def getfile(name):
    rep=json.loads((ROOT/'rank2/evidence/quant_inputs.json').read_text())
    pin,=[r['sha256'] for r in rep['files'] if r['file']==name]
    p=PRIVATE/'quant'/name
    assert sha(p)==pin
    return p

def read(g,ids,models):
    def fetch(p,cols,filters):
        rec=defaultdict(dict)
        for v in pq.read_table(p,columns=['question_id','cand']+cols,
                 filters=filters+[('question_id','in',ids)],use_threads=False).to_pylist():
            i=v['question_id'];k=v['cand']
            assert k not in rec[i]
            rec[i][k]=v
        return rec
    raw=fetch(getfile(f'store/candidates/{g}__eval.parquet'),['correct','text'],[])
    tables=[]
    for m in models:
        p=getfile(f'store/scores/{g}__{m}__bf16.parquet')
        fields=pq.ParquetFile(p).schema_arrow.names
        cols=['score']+(['truncated'] if 'truncated' in fields else [])
        tables.append(fetch(p,cols,[('split','=','eval')]))
    rows={};bad={}
    for i in ids:
        row=raw[i];keys=sorted(row)
        if len(keys)!=32 or any(set(tab[i])!=set(keys) for tab in tables):
            bad[i]='key';continue
        labels=[row[k]['correct'] for k in keys]
        texts=[row[k]['text'] for k in keys]
        scores=np.array([[t[i][k]['score'] for t in tables] for k in keys],dtype=float)
        trunc=[[t[i][k].get('truncated',None) for t in tables] for k in keys]
        if not all(isinstance(v,bool) for v in labels) or not all(isinstance(v,str) for v in texts):
            bad[i]='grade_or_text';continue
        if len(set(zip(labels,texts)))!=len(set(texts)):
            bad[i]='conflicting_grade';continue
        if not np.isfinite(scores).all():bad[i]='score';continue
        rows[i]=(labels,texts,scores,trunc)
    return rows,bad

def save_panel(directory,name,rows,ids,models,roles):
    labels,texts,scores,trunc=zip(*(rows[i] for i in ids))
    x=build(labels,scores,texts,models,[roles[i] for i in ids])
    assert not x.report()['label_conflicts']
    info=x.report()
    info['truncated']=[]
    for a in range(len(models)):
        flags=[q[a] for r in trunc for q in r]
        info['truncated'].append(dict(known=sum(f is not None for f in flags),positive=sum(bool(f) for f in flags)))
    info['id_sha']=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
    np.savez(directory/f'{name}.npz',**x.as_dict())
    save(directory/f'{name}.json',info)
    with np.load(directory/f'{name}.npz',allow_pickle=False) as raw:
        args=dict(raw);args['models']=tuple(args['models'].tolist())
        assert Panel(**args).fingerprint()==info['sha256']
    return info,x

def panel(directory,name):
    info=json.loads((directory/f'{name}.json').read_text())
    with np.load(directory/f'{name}.npz',allow_pickle=False) as raw:
        args=dict(raw);args['models']=tuple(args['models'].tolist())
        x=Panel(**args)
    assert x.fingerprint()==info['sha256']
    return x.cached()

def masks(task,x):
    n=len(x.y)
    yield 'all',np.ones(n,bool)
    if task.startswith('h'):
        yield 'first',np.arange(n)<n//2
        yield 'second',np.arange(n)>=n//2
    else:
        for role in FOLDS:yield role,x.strata==role

def disclose(x,ks):
    _,_,_,num,d,_=exact(x.y,x.s)
    rounded=[[round(10000*Q(int(v[k-1]),int(d[k-1]))) for k in ks] for v in num]
    return dict(models=list(x.models),n=len(x.y),t=x.s.shape[1],f1=str(Q(int(x.y.sum()),x.y.size)),
            indices=list(ks),display=rounded)

def main(job):
    directory=Path(os.environ['RANK_PRIVATE'])
    assert not READOUT.exists() and forecast()==json.loads(AIMS.read_text())
    p=BASE/job/'generator_join.json'
    assert sha(p)==json.loads(SCREEN.read_text())['private_sha256']
    joins=json.loads(p.read_text())
    rep=dict(job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),plan=sha(AIMS),blind=sha(BLIND),
             crosswalk_job=job,reports={},panels={})
    for task,(g,src,ref) in TASKS.items():
        ids,roles=ordered(joins,task)
        assert len(ids)==dict(h7=1000,h6=733,llama_gsm=200,llama_math=90)[task]
        models=forecast()['targets'][task]['models']
        dest={task:g}
        if task.startswith('llama'):dest[task+'_source']=ORIG
        raw={name:read(generator,ids,models) for name,generator in dest.items()}
        kept=[i for i in ids if all(i not in b for r,b in raw.values())]
        exclusions={name:dict(Counter(b.values())) for name,(r,b) in raw.items()}
        print(task,len(ids),len(kept),exclusions,flush=True)
        rep['reports'][task]=dict(eligible=len(ids),retained=len(kept),exclusions=exclusions)
        save(directory/f'{task}_private.json',dict(kept=kept,bad={n:b for n,(r,b) in raw.items()}))
        for name,(r,b) in raw.items():
            meta,x=save_panel(directory,name,r,kept,models,roles)
            c=x.cached()
            if name.endswith('_source'):
                for role in FOLDS:
                    init=load(ref,role)
                    rows=split(ref,role)
                    sub=init.subset([rows.index(i) for i in kept if roles[i]==role])
                    idx=[init.models.index(m) for m in models]
                    y=x.subset(x.strata==role)
                    assert np.array_equal(sub.y,y.y) and np.array_equal(sub.s[:,:,idx],y.s)
                    assert np.array_equal(sub.same,y.same)
            rep['panels'][name]=dict(meta=meta,tables={r:disclose(c.subset(mask),POWERS) for r,mask in masks(task,c)})
    save(directory/'dyadic.json',rep)
if __name__=='__main__':main(sys.argv[1])
