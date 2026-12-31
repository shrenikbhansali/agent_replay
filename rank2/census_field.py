"""Unify empirical fields for a descriptive census. Do not alter locked primary panels."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import json,zipfile
import numpy as np
from rank2.panel import load,Panel
from rank2.generator_test import read
from rank2.generator_plan import TASKS,sha
from rank2.generator_lock import TABLES
from rank2.source_transfer import TASKS as XTASKS

PPE=['ppe_'+n for n in ('math','mmlu_pro','gpqa','mbpp_plus','ifeval')]
ESTABLISHED=['college_math','gsm','rb']+list(XTASKS)
REGISTERED=list(TASKS)
FIELDS=PPE+ESTABLISHED+REGISTERED

@dataclass
class Field:
    name:str
    y:np.ndarray
    s:np.ndarray
    models:list
    clusters:np.ndarray
    strata:np.ndarray
    meta:dict
    def __post_init__(self):
        n,t,j=self.s.shape
        assert self.y.shape==(n,t) and len(self.models)==j
        assert len(self.clusters)==len(self.strata)==n and np.isfinite(self.s).all()
        assert set(self.y.ravel())<={0,1}
        assert len(set(zip(self.clusters,self.strata)))==len(set(self.clusters))

def ppe_data(task):
    import ppe,crossfit
    store=crossfit.DATA
    ppe.ensure(store)
    data,record=ppe.load(store,task)
    with zipfile.ZipFile(store/'data.zip') as z:
        reference=json.loads(z.read(f'data/{task}_best_of_k/{ppe.FIRST}.json'))
        keys=sorted(map(ppe.tag,reference))
        y,draws,_,txt,_=ppe.standardize(reference,keys)
        good=np.ones(len(y),bool)
        for model,row in record['files'].items():
            if row['errors']:
                raw=json.loads(z.read(f'data/{task}_best_of_k/{model}.json'))
                bad=ppe.standardize(raw,keys)[4]
                assert bad.sum()==row['errors']
                good&=~bad.any(1)
    assert np.array_equal(y,data['y']) and np.array_equal(data['original'],draws)
    models=record['models'][:13]
    assert len(models)==13 and ppe.CONTROL not in models and len(txt)==len(y)
    x=data['scores'][:,:,:13]
    panel_y=y[good].astype(np.uint8);panel_s=x[good].copy()
    return panel_y,panel_s,models,data['groups'][good],draws[good],[r for r,m in zip(txt,good) if m],record

def ppe_field(name):
    import ppe
    y,s,models,groups,files,txt,record=ppe_data(name[4:])
    n,t,j=s.shape
    acc=[];ties=[]
    for a in range(j):
        values,t=ppe.choices(y,files,s[:,:,a])
        acc.append(float(values.mean()));ties.append(int(t.sum()))
    exposure=np.stack([np.bincount(row.ravel(),minlength=32) for row in files])
    assert np.all(exposure.sum(1)==10)
    valid=np.array([len(set(e[g==1]))==1 and len(set(e[g==0]))==1 for e,g in zip(exposure,y)])
    meta=dict(pin=record['index'],loaded=record['n'],excluded=record['n']-n,released_valid=acc,ties=ties,
      exposed_slots_hist=dict(Counter(map(str,(exposure>0).sum(1)))),
      every_slot_exposed=int((exposure>0).all(1).sum()),equal_exposure=int(valid.sum()),
      repeats=sum(len(set(texts))<32 for q,texts in txt),rule='all retained slot scores as released')
    return Field(name,y,s,models,groups,np.zeros(n,int),meta)

def get(name):
    if name in PPE:return ppe_field(name)
    assert name in FIELDS
    if name in REGISTERED:
        x=read(name,json.loads(TABLES.read_text()))
        if name.startswith('llama'):x=x.subset(x.strata=='deployment')
    else:x=load(name,'deployment').cached()
    return Field(name,x.y,x.s,list(x.models),np.arange(len(x.y)),x.strata,
        dict(pin=x.fingerprint(),rule='first occurrence caching',repeats=x.report()['repeats']))

def cluster_trials(field,rng,size):
    # The estimand is the row mean. Preserve clustered responses by prompt.
    n=len(field.y)
    counts=np.zeros((size,n))
    for stratum in np.unique(field.strata):
        mask=field.strata==stratum
        labels,idx=np.unique(field.clusters[mask],return_inverse=True)
        k=len(labels)
        draws=rng.multinomial(k,np.full(k,1/k),size)
        counts[:,mask]=draws[:,idx]
    assert np.all(counts.sum(1)>0)
    return counts/counts.sum(1)[:,None]
