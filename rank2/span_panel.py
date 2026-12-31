"""Locked SQuAD analysis. Only open references after authenticating every bank."""
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from math import comb
from pathlib import Path
import numpy as np
from rank2 import span_stage as stage, span_enroll as enroll, span_grade as grade
from rank2 import span_score as scored, span_encode as encoded, span_metric as metric
from rank2 import span_route as route
from rank2.acquire import ROOT,sha
from rank2.menu import offsets

TAGS,ARMS = route.TAGS,route.ARMS
WIDTHS = (4,10)
GRADES = ("em","f1")
SEED = 2026123213
DRAWS = 16384
LOCK = ROOT/"prereg/rank2_span_forecast.json"
ASSESS = ROOT/"rank2/evidence/span_assessment.json"
SETS = ("full","all")
TARGETS = ("eq10","eb10","ieq","ieb","de")


def pins():
    assert __debug__ and sorted(scored.e.TAGS)==list(TAGS)
    assert tuple(enroll.SUITES)==ARMS and len(stage.SYSTEMS)==10
    modules = ("span_panel","span_fit","span_assess","span_grade","span_metric",
               "span_stage","span_enroll","span_encode","span_score","span_route",
               "span_replay","check_span","menu","route","mt_eval")
    inputs = [enroll.MANIFEST,stage.MANIFEST,ROOT/"prereg/rank2_span_v1.md",
              ROOT/"rank2/menu_construction.md",*[ROOT/"rank2"/(k+".py") for k in modules]]
    for tag in TAGS:
        inputs.extend([scored.report(tag),encoded.target(tag)])
    return {str(p.relative_to(ROOT)):sha(p) for p in inputs}


def digest(arr):
    x=np.asarray(arr)
    assert x.dtype.kind in "iufb" and np.isfinite(x).all()
    h=hashlib.sha256(str(x.shape).encode())
    h.update(np.ascontiguousarray(x,dtype="<f8").tobytes())
    return h.hexdigest()


def labels(rows):
    out = []
    for r in rows:
        code = {}
        out.append([code.setdefault(metric.normalize(a),len(code)) for a in r.answers])
    return np.array(out,dtype=int)


def normweights(groups):
    g,i,n = np.unique(groups,return_inverse=True,return_counts=True)
    return 1./(len(g)*n[i])


def fractions(y,groups):
    assert y.shape == (len(groups),10) and np.isin(y,[0,1]).all()
    keys = np.unique(groups)
    assert len(keys)
    m = [Fraction(0) for _ in range(10)]
    for k in keys:
        rows = y[groups==k]
        for j,n in enumerate(rows.sum(0)):
            m[j] += Fraction(int(n),len(rows)*len(keys))
    return m


def sorted_ids(mu):
    return np.array(sorted(range(10),key=lambda j:(-mu[j],j)))


def group_values(values, groups):
    assert len(values)==len(groups)
    x=np.asarray(values,float)
    names,ix,n=np.unique(groups,return_inverse=True,return_counts=True)
    if x.ndim == 1:
        return np.bincount(ix,weights=x)/n
    assert x.ndim==2
    out=np.zeros((len(names),x.shape[1]))
    np.add.at(out,ix,x)
    return out/n[:,None]


@dataclass
class Panel:
    rows: list
    groups: np.ndarray
    history: np.ndarray
    full: np.ndarray
    labels: np.ndarray
    scores: dict
    lengths: dict
    refs: dict

    def __post_init__(self):
        n = len(self.groups)
        assert self.history.shape==self.full.shape==(n,)
        assert self.history.dtype==self.full.dtype==bool
        assert not set(self.groups[self.history]) & set(self.groups[~self.history])
        assert self.labels.shape==(n,10)
        for k in TAGS:
            for a in ARMS:
                assert self.scores[k][a].shape==(n,10) and np.isfinite(self.scores[k][a]).all()

    def side(self,history):
        assert type(history)==bool
        return self.history if history else ~self.history

    def subset(self,which):
        assert which in SETS
        return self.full if which=="full" else np.ones_like(self.full)

    def metadata(self):
        return {s:{k:dict(n=int((u&self.subset(k)).sum()),
                         groups=len(set(self.groups[u&self.subset(k)]))) for k in SETS}
                for s,u in (("history",self.history),("assessment",~self.history))}

    def responses(self,history):
        mask=self.side(history)
        return [r for r,use in zip(self.rows,mask) if use]


def open_scores():
    z,ids = enroll.enrollment()
    assert z["rows"] == 10556 and z["screen"]["all"]["full"] == 9913
    rows,_ = stage.verify()
    chosen = [rows[i] for i in ids["indices"]]
    assert ids["key"]==enroll.h.key("span-order",[r.id for r in chosen])
    assert ids["full"]==[all(r.supported) for r in chosen]
    scores,lengths,refs={},{},{}
    for tag in TAGS:
        banks=scored.verified(tag)
        scores[tag]={k:banks[k][0] for k in ARMS}
        lengths[tag]={k:banks[k][1] for k in ARMS}
        x,_=encoded.read(tag)
        refs[tag]={k:x["ref"][idx].copy() for k,idx in encoded.rows(x,z["rows"]).items()}
        for k in ARMS:
            assert np.max(lengths[tag][k]) <= 8192 and np.min(lengths[tag][k])>0
        del x
    p=Panel(chosen,np.array(ids["groups"]),np.array(ids["select"]),np.array(ids["full"]),
            labels(chosen),scores,lengths,refs)
    assert p.metadata()=={"history":{"all":{"n":3627,"groups":16},"full":{"n":3370,"groups":16}},
                          "assessment":{"all":{"n":6929,"groups":32},"full":{"n":6543,"groups":32}}}
    return p


def validate_grades(labels, y):
    for metric in GRADES:
        v=y[metric]
        assert v.shape==labels.shape and np.isfinite(v).all() and v.min()>=0 and v.max()<=1
        for a,b in zip(*np.triu_indices(10,1)):
            same=labels[:,a]==labels[:,b]
            assert np.max(np.abs(v[same,a]-v[same,b]),initial=0)<1.e-12
    assert np.isin(y["em"],[0,1]).all()


def history(p):
    y=grade.grades(p.responses(True))
    validate_grades(p.labels[p.history],y)
    return y


def _votes(labels,candidates):
    y=labels[:,candidates]
    counts=(y[:,:,None]==y[:,None,:]).sum(2)
    return candidates[counts.argmax(1)]


def direct(labels,scores,seq):
    """Indices at both widths, plus pooled plurality. Common across grade metrics."""
    out={}
    for width in WIDTHS:
        js=seq[:width]
        choices={"plurality":_votes(labels,js),"h":np.full(len(labels),js[0],int)}
        for arm in ARMS:
            for tag in TAGS:
                choices[arm+":"+tag]=js[scores[tag][arm][:,js].argmax(1)]
        out[width]=choices
    return out


def train(p,y):
    """Certify all assessment choices, including calibrated and random controls."""
    seq=sorted_ids(fractions(y,p.groups[p.history]))
    picks=direct(p.labels,p.scores,seq)
    aux={k:{} for k in WIDTHS}
    beta={}
    best={}
    wh=normweights(p.groups[p.history])
    for arm in ARMS:
        beta[arm]={}
        training_values=[]
        for tag in TAGS:
            x=p.scores[tag][arm]
            z,beta[arm][tag]=offsets(x[p.history],x,y,wh)
            for k in WIDTHS:
                use=seq[:k]
                i=use[z[:,use].argmax(1)]
                aux[k][arm+"_offset:"+tag]=np.eye(10)[i]
                top=(x[:,use]==x[:,use].max(1)[:,None])
                v=np.zeros_like(x,dtype=float)
                v[:,use]=top/top.sum(1)[:,None]
                aux[k][arm+"_ties:"+tag]=v
            full=picks[10][arm+":"+tag][p.history]
            training_values.append(float(wh@y[np.arange(len(full)),full]))
            # Random-four menu over ten fixed reader slots.
            idx=seq[np.argsort(-x[:,seq],axis=1,kind="stable")]
            probs=np.array([comb(9-r,3)/comb(10,4) for r in range(10)])
            aux[4][arm+"_random:"+tag]=probs[np.argsort(idx,axis=1)]
            aux[10][arm+"_random:"+tag]=np.eye(10)[picks[10][arm+":"+tag]]
        best[arm]=TAGS[int(np.argmax(training_values))]
        for k in WIDTHS:
            picks[k][arm+"_best"]=picks[k][arm+":"+best[arm]]
    for k in WIDTHS:
        for w in aux[k].values():
            assert w.shape==p.labels.shape and np.allclose(w.sum(1),1,atol=1.e-12,rtol=0)
    return seq,picks,aux,beta,best


def selected(u,index):
    return {tag:{k:x[index] for k,x in d.items()} for tag,d in u.items()}


def paid(y,picks,seq,ix=None,aux=None):
    """Grade an aligned subset. No grade influences selection in this routine."""
    ix=slice(None) if ix is None else ix
    out={}
    for k in WIDTHS:
        x={name:y[np.arange(len(y)),v[ix]] for name,v in picks[k].items()}
        x["oracle"]=y[:,seq[:k]].max(1)
        if aux is not None:
            x.update({name:(y*v[ix]).sum(1) for name,v in aux[k].items()})
        for prefix in ("",) if aux is None else ("","_offset","_ties","_random"):
            for arm in ARMS:
                x[arm+prefix]=np.mean([x[arm+prefix+":"+tag] for tag in TAGS],axis=0)
        out[k]=x
    return out


def contrasts(values,suffix=""):
    s,a=values[4],values[10]
    def level(k,arm):
        return k[arm+suffix]
    def gap(arm):
        return level(a,arm)-level(s,arm)
    out={"eq10":level(a,"e")-level(a,"q"), "eb10":level(a,"e")-level(a,"b"),
         "ieq":gap("e")-gap("q"),"ieb":gap("e")-gap("b"),"de":gap("e"),
         "dq":gap("q"),"db":gap("b"), "eq4":level(s,"e")-level(s,"q"),
         "eb4":level(s,"e")-level(s,"b"),"bq10":level(a,"b")-level(a,"q")}
    for v in (out["ieq"]-(out["eq10"]-out["eq4"]),out["ieb"]-(out["eb10"]-out["eb4"])):
        assert np.max(abs(v))<1.e-12
    return out
