"""Finite, role-specific labeled candidate pools. Private raw arrays stay off Git."""
from dataclasses import dataclass
from pathlib import Path
import os, argparse, json, hashlib
import numpy as np
from rank2.acquire import ROOT
from rank2.cohort import split, ace_rows, quant_rows, rb_rows, FOLDS, SETTINGS
from rank2.structure import jsonl, ace_files, datafiles

BASE=ROOT/'.bench/rank2'
PRIMARY=('college_math','gsm','rb')

@dataclass
class Panel:
    y: np.ndarray       # bool, n x T
    s: np.ndarray       # float64, n x T x J
    same: np.ndarray    # first equal text within prompt
    length: np.ndarray  # utf-8 bytes (response only)
    models: tuple
    strata: np.ndarray
    def __post_init__(self):
        n,t,j=self.s.shape
        assert len(self.strata)==n and len(set(self.models))==len(self.models)==j and n>0
        assert self.y.shape==self.same.shape==self.length.shape==(n,t)
        assert np.all((self.y==0)|(self.y==1)) and np.isfinite(self.s).all()
        assert np.all((self.same>=0)&(self.same<=np.arange(t)))
        assert np.array_equal(np.take_along_axis(self.same,self.same,1),self.same)
    def subset(self,idx):
        return Panel(self.y[idx],self.s[idx],self.same[idx],self.length[idx],self.models,self.strata[idx])
    def cached(self):
        return Panel(self.y,np.take_along_axis(self.s,self.same[...,None],1),
                     self.same,self.length,self.models,self.strata)
    def as_dict(self):
        return {k:np.asarray(v) for k,v in self.__dict__.items()}
    def fingerprint(self):
        h=hashlib.sha256()
        for k,v in sorted(self.as_dict().items()):
            assert not v.dtype.hasobject
            h.update(json.dumps((k,v.dtype.str,v.shape)).encode())
            h.update(v.tobytes())
        return h.hexdigest()
    def report(self):
        n,t,j=self.s.shape
        c=self.cached()
        diffs=(self.s!=c.s)
        return dict(n=n,t=t,j=j,models=self.models,strata={str(a):int((self.strata==a).sum()) for a in np.unique(self.strata)},
            repeats=int((self.same!=np.arange(t)).sum()),
            label_conflicts=int((np.take_along_axis(self.y,self.same,1)!=self.y).sum()),
            cache_mismatches=diffs.sum((0,1)).tolist(),sha256=self.fingerprint())

def build(y,score,texts,models,strata):
    def unique(row):
        d={}
        return [d.setdefault(v,i) for i,v in enumerate(row)]
    same=np.asarray([unique(row) for row in texts],np.int32)
    lens=np.asarray([[len(s.encode()) for s in row] for row in texts],np.int32)
    return Panel(np.asarray(y,dtype=np.uint8),np.asarray(score,np.float64),same,lens,tuple(models),np.asarray(strata))

def ace(task,part):
    from rank2.infer import collect
    ids=split(task,part); valid=set(ids)
    paths=list(datafiles('ace'))
    raw={x['idx']:x for x in ace_rows(task,['idx','question','code','score','pred']) if x['idx'] in valid}
    y=[raw[i]['score'] for i in ids]
    texts=[raw[i]['code'] for i in ids]
    name=task+'_'+part
    with (BASE/'bank'/f'{name}.jsonl').open() as f:
        for i,line in zip(ids,f,strict=True):
            assert json.loads(line)==[raw[i]['question'],raw[i]['code']]
    judges=[];scores=[];meta={};lens=[]
    for tag in ['7b','72b']:
        vals={}
        for path in ace_files(paths,task,tag):
            for x in jsonl(path):
                i=x['idx']
                if i not in valid:continue
                assert i not in vals and x['score']==raw[i]['score'] and x['pred']==raw[i]['pred']
                vals[i]=x['rm_score']
        assert set(vals)==valid
        judges.append('AceMath-'+tag)
        scores.append(np.asarray([vals[i] for i in ids],float))
    for tag in ('q17','l1'):
        s,l,record=collect(tag,name)
        scores.append(s); judges.append(tag); lens.append(l);meta[tag]=record
    s=np.stack(scores,axis=2)
    keep=np.isfinite(s).all((1,2))
    lengths=np.stack(lens,2)
    assert np.all(keep<=(lengths<=8192).all((1,2)))
    meta['excluded']=int((~keep).sum())
    meta['rows_over4096']=int((lengths>4096).any((1,2)).sum())
    return build(np.asarray(y)[keep],s[keep],[v for v,k in zip(texts,keep) if k],judges,[task]*sum(keep)),meta,dict(tokens=lengths[keep])

def gsm(task,part):
    from rank2.structure import pq
    ids=split(task,part); valid=set(ids)
    paths=list(datafiles('quant'))
    data={q:(item,keys,y,texts) for q,item,keys,y,texts in quant_rows() if q in valid}
    scores=[]; judges=[]
    for p in sorted(paths):
        if p.parent.name!='scores' or not p.name.startswith('qwen2.5-1.5b__') or not p.name.endswith('__bf16.parquet'):continue
        fields=['question_id','cand','score']
        ds=pq.read_table(p,columns=fields,filters=[('split','=','eval'),('question_id','in',ids)],use_threads=False).to_pylist()
        vals={(x['question_id'],x['cand']):x['score'] for x in ds}
        assert len(vals)==len(ds)==len(ids)*32
        scores.append([[vals[i,k] for k in data[i][1]] for i in ids])
        judges.append(p.name.split('__')[1])
    assert len(judges)==6
    return build([data[i][2] for i in ids],np.stack(scores,2),[data[i][3] for i in ids],judges,[data[i][0]['source'] for i in ids]),{},{}

def rb(task,part):
    ids=split(task,part)
    rows=rb_rows()
    assert all(rows[i]['num_correct']==1 and len(rows[i]['rejected'])==3 for i in ids)
    scores=[]; judges=[]
    for p in sorted(datafiles('rb')):
        doc=json.load(p.open())
        z=np.asarray([doc['scores'][i] for i in ids],float)
        assert z.shape in [(len(ids),4),(len(ids),4,1)],(p.stem,z.shape)
        scores.append(z.reshape(len(ids),4))
        judges.append(p.stem)
    assert len(judges)==17
    return build([[1,0,0,0]]*len(ids),np.stack(scores,2),[rows[i]['chosen']+rows[i]['rejected'] for i in ids],
                 judges,[rows[i]['subset'] for i in ids]),{},{}

def load(task,part,folder=None):
    folder=Path(folder or BASE/'panels')
    name=f'{task}_{part}'
    with np.load(folder/f'{name}.npz',allow_pickle=False) as f:
        x=dict(f)
    panel=Panel(x['y'],x['s'],x['same'],x['length'],tuple(x['models'].tolist()),x['strata'])
    rep=json.loads((folder/f'{name}.json').read_text())
    assert rep['sha256']==panel.fingerprint()
    return panel

def stage(task,part):
    from rank2.source_transfer import TASKS,predict
    if task in TASKS:
        source_forecast=ROOT/'prereg/rank2_transfer_source.json'
        assert json.loads(source_forecast.read_text())==predict()
        if part!='pilot':
            lock=json.loads((ROOT/'prereg/rank2_transfer_pilot.json').read_text())
            assert set(lock['targets'])==set(TASKS) and lock['source_sha256']==hashlib.sha256(source_forecast.read_bytes()).hexdigest()
    if part!='pilot':
        assert (ROOT/'prereg/rank2_forecasts.json').is_file(), 'Lock pilot forecasts before using other roles'
    fn=ace if task in SETTINGS else rb if task=='rb' else gsm
    panel,source,extra=fn(task,part)
    out=Path(os.environ['RANK_PRIVATE'])
    name=f'{task}_{part}'
    rec=panel.report()
    rec.update(task=task,part=part,source=source)
    np.savez(out/f'{name}.npz',**panel.as_dict(),**extra)
    (out/f'{name}.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    assert load(task,part,out).fingerprint()==panel.fingerprint()
    print(name,rec['n'],rec['t'],rec['j'],'inconsistent labels',rec['label_conflicts'],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('part',choices=FOLDS)
    ap.add_argument('tasks',nargs='+',choices=sorted(set(SETTINGS)|{'gsm','math_extra','rb'}))
    a=ap.parse_args()
    for t in a.tasks:stage(t,a.part)
