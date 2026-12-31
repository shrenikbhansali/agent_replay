"""Primary archive protocol. Unobserved grades stay unset until all locks exist."""
from dataclasses import dataclass
import json,re
from pathlib import Path
import numpy as np
from rank2.mt_enroll import ROOT,sha,hid
from rank2.mt_eval import group_weights

DIR=ROOT/'rank2/evidence'
PLAN=ROOT/'prereg/rank2_identity_v1.md'
PLAN_SHA='dd4b5d8c6235148ade60babfba9a4078ed00854ecd3e86cb4314d57e0233bfe1'
SOURCES={'w26':4,'mist':24,'rbench':2}
LOCK={s:ROOT/f'prereg/rank2_identity_{s}.json' for s in SOURCES}

def require_locks():
    assert __debug__ and sha(PLAN)==PLAN_SHA
    for key,n in SOURCES.items():
        z=json.loads(LOCK[key].read_text())
        assert z['source']==key and z['plan']==PLAN_SHA and len(z['panels'])==n
        assert z['sealed'] is True and all(d['future']['labels'] is None for d in z['panels'].values())
        for f,h in z['code'].items():assert sha(ROOT/f)==h
        for f,h in z['inputs'].items():assert sha(DIR/f)==h

@dataclass
class Table:
    name:str
    task:str
    systems:list
    judges:list
    ids:np.ndarray
    groups:np.ndarray
    scores:np.ndarray
    y:object
    def __post_init__(self):
        assert sorted(set(self.systems))==self.systems and sorted(set(self.judges))==self.judges
        n,t,j=self.scores.shape
        assert self.ids.shape==self.groups.shape==(n,)
        assert len(set(self.ids))==n and t==len(self.systems) and j==len(self.judges)
        assert n>=1 and t>=8 and j>=2 and np.isfinite(self.scores).all()
        if self.y is not None:
            assert self.y.shape==(n,t) and np.isfinite(self.y).all() and self.y.min()>=0 and self.y.max()<=1
    @property
    def w(self):return group_weights(self.groups)
    def desc(self):
        def digest(x):
            import hashlib
            return hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()
        return dict(n=len(self.groups),groups=len(set(self.groups)),items=hid(repr(list(zip(self.ids.tolist(),
            self.groups.tolist())))),scores=digest(self.scores),labels=digest(self.y) if self.y is not None else None)
    def subset(self,idx):
        return Table(self.name,self.task,self.systems,self.judges,self.ids[idx],self.groups[idx],self.scores[idx],
                     self.y[idx] if self.y is not None else None)

def check(a,b):
    assert (a.name,a.systems,a.judges,a.task)==(b.name,b.systems,b.judges,b.task)
    assert min(len(set(a.groups)),len(set(b.groups)))>=2
    assert a.y is not None and not set(a.ids)&set(b.ids) and not set(a.groups)&set(b.groups)

def w26(assess=False):
    from rank2.w26_enroll import check_enrollment,CORE,ROSTER,part
    from rank2.w26_stage import inspect,dataset,obj,good
    if assess:require_locks()
    a,p,links=check_enrollment()
    t,_,_=inspect()
    cols=[a['models'][j]['column'] for j in ROSTER]
    tables={k:{q:[] for q in ['select','assess']} for k in CORE}
    for item,x in dataset(t,['item_id','ground_truth__record']+cols):
        _,src,tgt,_,_,_=item
        k=src+'~'+tgt
        if k not in tables:continue
        i=hid(x['item_id'])
        doc=links[p[k][i].legacy.doc]
        subset=part(doc)
        systems=sorted(a['panels'][k]['all'])
        scores=[]
        for c in cols:
            pred=obj(x[c]);assert len(pred)==1
            z=pred[0]['task2_pred']
            assert all(good(z.get(s)) for s in systems)
            scores.append([float(z[s]) for s in systems])
        grade=None
        if subset=='select' or assess:
            truth=obj(x['ground_truth__record'])
            assert len(truth)==1
            ys=[q['task2_pred'] for q in truth[0]['screens']]
            val=[[float(d[s]) for d in ys if good(d.get(s))] for s in systems]
            assert all(len(v)>0 and min(v)>=0 and max(v)<=100 for v in val)
            grade=[np.mean(v)/100 for v in val]
        tables[k][subset].append((i,'w26:'+doc,scores,grade))
    pairs={}
    for k,v in tables.items():
        def create(side):
            id0,g,z,y=zip(*v[side])
            return Table('w26/'+k,'w26',sorted(a['panels'][k]['all']),ROSTER,np.array(id0),np.array(g),
                np.array(z).transpose(0,2,1),np.array(y) if side=='select' or assess else None)
        A,B=create('select'),create('assess')
        check(A,B);pairs[A.name]=(A,B)
    return pairs

def mist(assess=False):
    from rank2.mist_enroll import CACHE,CLEAN,PRIMARY,STRICT,MANIFEST,sources,split,header,records,judge_key
    from rank2.mist_stage import ALIASES
    if assess:require_locks()
    z=json.loads(MANIFEST.read_text())
    digest,shape,index=sources()
    assert z['header']==header() and z['files']==digest and z['complete']==CLEAN
    pairs={}
    for task,dim in PRIMARY.items():
        ix=index[task]
        plan,sel=split(task,ix)
        assert z['panels'][task]['split']==plan
        index_cells={judge_key(task,dim,r['item_id'],r['system']):i for i,r in enumerate(ix)}
        assert len(index_cells)==len(ix)
        scores=np.full((len(ix),len(CLEAN)),np.nan)
        for c,j in enumerate(CLEAN):
            for r in records(CACHE/f'data/submissions_judge_{task}/{j}.json'):
                h=index_cells.get(r['taskid'])
                if h is None:continue
                v=r['answer'].strip()
                assert STRICT.fullmatch(v) and r['tokens']['finish_reason']=='stop' and np.isnan(scores[h,c])
                scores[h,c]=int(v)
        assert np.isfinite(scores).all()
        # Decode numbers as strings. No assessment rating is converted until the lock gate.
        h=json.loads((CACHE/f'data/humeval/{task}.json').read_bytes(),parse_int=str,parse_float=str,parse_constant=str)
        assert len(h)==len(ix)
        def full(s):return ALIASES.get(s,s) if task=='oeg' else s
        sys=sorted(full(x) for x in shape[task]['systems'])
        data={}
        for i,(r,d) in enumerate(zip(ix,h)):
            assert r['language']==d['language'] and r['system']==d['system' if task=='oeg' else 'model']
            code=r['language'];key=r['item_id'];group=r['component']
            assert (d['doc_id']==r['group'] if task=='oeg' else d['taskid']==key)
            s=full(r['system'])
            rows=data.setdefault(code,{})
            item=rows.setdefault(key,{'group':group,'ix':{},'y':{}})
            assert item['group']==group and s not in item['ix']
            item['ix'][s]=i
            if group in sel or assess:
                val=float((d if task=='oeg' else d['rating'])[dim])
                assert 1<=val<=7,(task,dim,'outside stated range')
                item['y'][s]=(val-1.)/6.
        for lang,u in sorted(data.items()):
            name='mist/'+task+'/'+lang
            def create(train):
                keys=sorted(k for k,a in u.items() if (a['group'] in sel)==train)
                assert all(sorted(u[k]['ix'])==sys for k in keys)
                pos=np.array([[u[k]['ix'][s] for s in sys] for k in keys])
                yy=np.array([[u[k]['y'][s] for s in sys] for k in keys]) if train or assess else None
                g=np.array(['mist:'+task+':'+hid(u[k]['group']) for k in keys])
                return Table(name,task,sys,CLEAN,np.array([hid(k) for k in keys]),g,scores[pos],yy)
            A,B=create(True),create(False)
            assert len(A.ids)==plan['select'][lang]
            check(A,B);pairs[name]=(A,B)
    return pairs

def read(source,assess=False):
    assert __debug__ and PLAN_SHA==sha(PLAN)
    if assess:require_locks()
    if source=='rbench':
        from rank2.identity_rbench import rbench
        pairs=rbench(assess)
    else:pairs={'w26':w26,'mist':mist}[source](assess)
    assert len(pairs)==SOURCES[source]
    history=set();future=set()
    for key,(a,b) in pairs.items():
        check(a,b);assert key==a.name and assess==(b.y is not None)
        history.update(a.groups);future.update(b.groups)
    assert not history&future
    return pairs
