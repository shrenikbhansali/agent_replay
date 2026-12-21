"""Public schedules for the fresh sentiment benchmark, notes 63-64.

The decisions depend only on the number of Y errors seen so far. The full-set
risk comparison is separate from collection. No private inputs are required.
"""
from pathlib import Path
import numpy as np
import hashlib
import json
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'external/sentiment-v1'
PLAN=ROOT/'notes/64_sentiment_pre.md'
SEED=813917
FAMILIES={'olmo1':('olmo1s','olmo1d'),'olmo7':('olmo7s','olmo7d'),'zephyr':('zs','zd')}
TOKENS={'olmo1':'olmo','olmo7':'olmo','zephyr':'mistral'}
SPLITS={'yelp':38000,'amazon':50000,'imdb':25000}
ORIGINAL=dict(SPLITS,amazon=400000)
STAGES=('pilot','extend','suffix','check','verify')
FIRST='What is the sentiment of this review? Choose only the letter A or B.\nReview: '
LAST='\nA. Negative\nB. Positive'
PREFILL='The correct answer is'


def identify(model):
    return next((family,pair.index(model)) for family,pair in FAMILIES.items() if model in pair)


def section(i):
    ns=list(SPLITS.values())
    return slice(sum(ns[:i]),sum(ns[:i+1]))


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def stamp(path,meta):
    meta=dict(meta,utc=datetime.now(timezone.utc).isoformat())
    with Path(path).open('x') as f:json.dump(meta,f,indent=2,sort_keys=True,allow_nan=False)
    return digest(path)


def restore(path,signature=None):
    if signature is not None:assert digest(path)==signature
    with np.load(path,allow_pickle=False) as z:return dict(z)


def indices(fam,i):
    seed=[SEED,list(FAMILIES).index(fam),i]
    sl=section(i)
    return (np.random.default_rng(seed+[0]).permutation(np.arange(sl.start,sl.stop)),
            np.random.default_rng(seed+[1]))


def decision1(n,c0):
    """Size of suffix after observing c0 Y errors in a uniform first quarter."""
    return np.minimum(n-n//4,np.ceil(8*np.sqrt(n*(np.asarray(c0,dtype=float)+1))).astype(np.int64))


def decision2(n,L,c,extra=0):
    """How many suffix rows h to leave completely unqueried. L is the suffix size."""
    c=np.asarray(c,dtype=float)
    L=np.asarray(L,dtype=float)
    b=np.maximum(1,np.maximum(c**.6,c*(c/n)**.25))
    b=np.maximum(b,(c*L+3*np.sqrt((c+1)*L*n))/(n-L)+5)
    h=np.minimum(L-1,np.maximum(0,c+np.ceil(b)-extra))
    return h.astype(np.int64)


def estimate(n,L,h,m_obs,reviewed_x,suffix):
    """Return the fraction of regressions, using X grades from sampled Y errors."""
    d=len(reviewed_x)
    if not 0<=h<L<=n or not 0<=d<=m_obs or len(suffix)!=d:raise ValueError
    if m_obs==0:return 0.
    if d==0:raise ValueError
    weights=np.where(np.asarray(suffix,dtype=bool),L/(L-h),1.)
    return float((m_obs/n)*np.mean((1-np.asarray(reviewed_x))*weights))
