"""RAGTruth QA. Historical recommendations and action hashes before assessment."""
import os,re,unicodedata
from pathlib import Path
import numpy as np
from rank2 import ground_panel as p,ground_triples as tr
from rank2.helm_fit import select
from rank2.helm_controls import controls
from rank2.expansion import winners,grade,token,rates
from rank2.menu import offsets
from rank2.mt_eval import choose
from rank2.decision import save

SEED=2026123193
DRAWS=16384
TAGS=sorted(p.TAGS)
FIELDS=dict(rm=p.REWARDS,direct=p.DIRECT,all=TAGS)
BASE=[0,1,3,5]
STEMS=['H','two','S','A']

def fit(a):
    _,i,size=np.unique(a.groups,return_counts=True,return_inverse=True)
    assert tuple(sorted(p.MODELS))==tuple(p.MODELS)
    # Fixed ties by sorted model ID. Use integer totals even on mixed-size groups.
    scale=np.lcm.reduce(size)
    w=scale//size[i]
    assert scale>0 and np.allclose(w/w.sum(),a.w,atol=1.e-13,rtol=0)
    mu=(w@a.y.astype(np.int64))/w.sum()
    seq=np.argsort(-mu,kind='stable')
    sel=select(a.y,a.w,a.scores['q'],p.REWARDS)
    return dict(order=seq.tolist(),means=mu.tolist(),selection=sel)

def tokens(s):return set(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))

def word_scores(answers,passage):
    v=np.array([[tokens(x) for x in row] for row in answers],object)
    s=np.zeros(v.shape);z=np.zeros(v.shape)
    for i,row in enumerate(v):
        q=tokens(passage[i]) if passage is not None else set()
        for j,a in enumerate(row):
            z[i,j]=len(q&a)/max(1,len(a))
            for k,b in enumerate(row[:j]):
                t=2*len(a&b)/max(1,len(a)+len(b))
                s[i,j]+=t;s[i,k]+=t
    return s/(len(v[0])-1),z

def consensus_choice(answers,seq):
    # Every score must be available before seeing any later responses.
    out=np.empty((len(answers),len(seq)),int)
    for k in range(1,len(seq)+1):
        ids=seq[:k]
        if k==1:out[:,k-1]=ids[0];continue
        subset=[[row[t] for t in ids] for row in answers]
        scores=word_scores(subset,None)[0]
        # Numerical noise in the sum of equal token F1 values should not break ties.
        out[:,k-1]=ids[choose(scores)]
    return out

def action(a,b,fc,k):
    seq=np.array(fc['order'])
    text=b.passage[k] if k!='q' else None
    simple=controls(b.answers,seq)
    simple['consensus']=consensus_choice(b.answers,seq)
    if text is not None:simple['overlap']=winners(seq,word_scores(b.answers,text)[1])
    slopes={};z={}
    for tag in TAGS:
        s=b.scores[k][tag]
        z[tag]=winners(seq,s)
        o,slopes[tag]=offsets(a.scores[k][tag],s,a.y,a.w)
        z[tag+'_offset']=winners(seq,o)
    z.update(simple)
    assert all(np.array_equal(x[:,0],np.full(len(x),seq[0])) for x in z.values())
    log=dict(slopes=slopes,actions={name:token(val) for name,val in z.items()})
    return z,log

def payoffs(y,acts,fc,seq,oracle=True):
    vals={tag:grade(y,z) for tag,z in acts.items()}
    if oracle:vals['oracle']=np.maximum.accumulate(y[:,seq],axis=1)
    for suffix in ('','_offset'):
        vals['P'+suffix]=vals[fc['selection']['P']+suffix]
        for group,tags in p.FAMILIES.items():
            vals[group+suffix]=np.mean([vals[tag+suffix] for tag in tags],axis=0)
    return vals

def describe(curves):
    o={}
    for k,m in curves.items():
        for t,r in zip(STEMS,m[:,BASE].T):o[k+'_'+t]=r
        for i,name in [(3,'D'),(1,'D2'),(0,'A-H')]:o[k+'_'+name]=m[:,-1]-m[:,i]
        o[k+'_S-H']=m[:,3]-m[:,0]
    for x in ['q','w']:
        if x not in curves:continue
        for j in STEMS+['D','D2','A-H','S-H']:
            o['e-'+x+'_'+j]=o['e_'+j]-o[x+'_'+j]
    return o

def contrasts(m):
    all_tags=sorted(set.union(*(set(v) for v in m.values())))
    return {t:describe({k:r[t] for k,r in m.items() if t in r}) for t in all_tags}

def triples(a,b,k,fc):
    seq=np.array(fc['order'])
    specs={};acts={}
    for field,tags in FIELDS.items():
        x=tr.actions(a.scores[k],seq,tags)
        y=tr.actions(b.scores[k],seq,tags)
        u=fc['selection']['P']
        if field=='direct':
            ave=tr.payoff(a.y,x).mean(1)
            u=tags[int(choose(a.w@ave))]
        specs[field]=tr.fit(a.w,a.y,x,y,u,tags,a.groups)
        acts[field]=y
    return specs,acts

def recommend(a,b,include_triples):
    """Also supports the explicitly retrospective official-split sensitivity."""
    assert a.y is not None and not set(a.groups)&set(b.groups)
    fc=fit(a);seq=np.array(fc['order'])
    raw={};receipt={};history={};tfit={};tact={}
    for k in p.SUITES:
        raw[k],receipt[k]=action(a,b,fc,k)
        ia=action(a,a,fc,k)[0]
        history[k]=payoffs(a.y,ia,fc,seq)
        if include_triples:tfit[k],tact[k]=triples(a,b,k,fc)
    n=len(set(b.groups))
    def stat(v):
        groups=rates(a.groups,v[:,None])[:,0]
        return dict(point=float(100*a.w@v),mde80=float(280.2*groups.std(ddof=1)/np.sqrt(n)))
    prediction={name:{k:stat(v) for k,v in r.items()} for name,r in contrasts(history).items()}
    rec=dict(fit=fc,plans=receipt,forecast=prediction,triples=tfit,
             groups=len(set(a.groups)),assess_groups=n)
    return rec,(raw,tact)

def forecast(a,b,src):
    assert a.y is not None and b.y is None and b.grades is None
    hist=p.official_subset(a,b,'history_train')
    test=p.official_subset(a,b,'assessment_test')
    assert test.y is None and not set(hist.donors)&set(test.donors)
    main,actions=recommend(a,b,True)
    official,other=recommend(hist,test,False)
    return dict(pins=src,sealed=True,assessment=b.signature(),history=a.signature(),
                audit=a.audit(),main=main,official=official),dict(main=actions,official=other)

def main():
    assert __debug__ and not p.LOCK.exists()
    a,b,source=p.history()
    rec,_=forecast(a,b,source)
    assert p.pins()==source and rec['assessment']['grades'] is None
    job=os.environ['SLURM_JOB_ID']
    save(Path(os.environ['RANK_PRIVATE'])/p.LOCK.name,dict(job=job,**rec))
    print('PASS masked',len(a.index),len(b.index),rec['main']['fit']['selection']['P'])
if __name__=='__main__':main()
