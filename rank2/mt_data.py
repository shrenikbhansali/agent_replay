"""Common data-side controls for document-held-out WMT experiments.

Using an assessment split in numerical mode requires a separately frozen selection lock.
"""
from pathlib import Path
from collections import Counter
from dataclasses import dataclass
import json,os
import numpy as np
from rank2.mt_enroll import ROOT,sha,check,record

PLAN=ROOT/'prereg/rank2_mt_v1.md'
ENROLL=ROOT/'rank2/evidence/mt_enroll.json'
SEL=ROOT/'prereg/rank2_mt_decisions.json'
ROSTER={
    'wmt23':'CometKiwi GEMBA-MQM KG-BERTScore MS-COMET-QE-22 MetricX-23-QE XCOMET-QE-Ensemble cometoid22-wmt22 prismSrc'.split(),
    'wmt24':'CometKiwi CometKiwi-XXL MetricX-24-Hybrid-QE XCOMET-QE gemba_esa metametrics_mt_mqm_qe_kendall.seg.s'.split(),
    'wmt25':'COMETKiwi22 EnsembleSlick GEMBA-v2 MetricX-25-QE SEGALE-QE TASER-No-Ref hw-tsc mr7_2_1'.split()}
LLM='AyaExpanse-32B AyaExpanse-8B Claude-4 CommandA CommandR7B DeepSeek-V3 GPT-4_1 Gemini2_5-Pro Llama-3_1-8B Llama-4-Maverick Mistral-7B Qwen2_5-7B Qwen3-235B'.split()
SCOPE={'wmt23':{'dev'},'wmt24':{'select','assess'},'wmt25':{'select','assess'}}
def roster(year,which):
    z=list(ROSTER[year])
    if year=='wmt25':
        if which=='organizers':z+=LLM
        elif which=='trim':z=[x for x in z if x not in ('SEGALE-QE','hw-tsc')]
    return sorted(z)

def metadata():
    panels,g,s=check();rec=record(panels,g,s);ref=json.loads(ENROLL.read_text())
    rec['job']=ref['job']
    assert json.loads(json.dumps(rec))==ref
    return panels,g,s

def numeric(p,n,rows,systems):
    # Filter the allowed row IDs before numeric conversion. None and NaN on eligible
    # slots indicate a protocol violation and cannot be turned into neutral grades.
    given={s:i for i,s in enumerate(systems)}
    positions={r.i:i for i,r in enumerate(rows)}
    assert len(positions)==len(rows)>0 and len(given)==len(systems)>0
    ans=np.full((len(rows),len(systems)),np.nan)
    ctr=Counter()
    with p.open('rb') as reader:
        for line in reader:
            key,raw=line.split();s=key.decode()
            j=ctr[s];ctr[s]+=1
            if s in given and j in positions:
                ans[positions[j],given[s]]=float(raw)
    assert set(ctr.values())=={n} and np.isfinite(ans).all(),p.name
    return ans

@dataclass
class Sample:
    key:str
    year:str
    lp:str
    unit:str
    part:str
    variant:str
    systems:list
    models:list
    indices:np.ndarray
    groups:np.ndarray
    blank:np.ndarray
    domains:np.ndarray
    scores:np.ndarray
    humans:np.ndarray
    def restriction(self,subset):
        assert len(subset)==len(self.groups) and np.any(subset)
        return Sample(self.key,self.year,self.lp,self.unit,self.part,self.variant,self.systems,self.models,
            self.indices[subset],self.groups[subset],self.blank[subset],self.domains[subset],
            self.scores[subset],self.humans[:,subset])
    def grade(self,rater=0):
        return self.humans[rater-1] if rater else self.humans.mean(0)
    def fingerprint(self):
        import hashlib
        h=hashlib.sha256()
        for a in [self.models,self.systems,self.key,self.part]:h.update(repr(a).encode())
        for a in [self.indices,self.scores,self.humans]:
            h.update(np.ascontiguousarray(a,dtype='<f8').tobytes())
        return h.hexdigest()

def samples(part,which='main',meta=None):
    assert __debug__ and part in ['dev','select','assess'] and which in ['main','organizers','trim']
    if part=='assess':
        z=json.loads(SEL.read_text())
        assert z['plan']==sha(PLAN) and z['enroll']==sha(ENROLL) and len(z['panels'])==28
        assert z['stage']=='select' and z['sealed'] is True
    panels,g,s=metadata() if meta is None else meta
    for p in panels:
        if part not in SCOPE[p.year]:continue
        rows=[r for r in p.rows if s[p.key,r.i]==part]
        ms=roster(p.year,which)
        suffix='-refA' if p.year=='wmt25' else '-src'
        scores=np.stack([numeric(p.met(m+suffix),p.n,rows,p.sys) for m in ms],axis=2)
        human=np.stack([numeric(f,p.n,rows,p.sys) for f in p.human])
        if p.unit=='esa':assert 0<=human.min()<=human.max()<=100
        yield Sample(p.key,p.year,p.lp,p.unit,part,which,p.sys,ms,
            np.array([r.i for r in rows]),np.array([g[r.doc] for r in rows]),
            np.array([r.blank for r in rows]),np.array([r.domain for r in rows]),scores,human)
