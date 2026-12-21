"""Exercise both real request builders on artificial binary tables including extremes."""
from learned import *
from learned_plan import run
from learned_reader import validate_estimate
from copy import deepcopy
import sys
import json

def trial(sid,band,arm,X,t):
    log=[]
    def process(phase,a,b):
        rec=dict(phase=phase,arm=arm,signals={})
        for i,ids in enumerate((a,b,b)):
            if len(ids):rec['signals'][i]=(ids.copy(),t[i,ids].copy())
        log.append(rec)
        return t[0,a],t[1:,b]
    record=json.loads(json.dumps(run(sid,band,arm,process,X)))
    err=validate_estimate(sid,band,arm,log,record,X)
    altered=deepcopy(record)
    altered['estimate'][0]+=0.5
    try:validate_estimate(sid,band,arm,log,altered,X)
    except AssertionError:pass
    else:raise AssertionError
    if not t[0].any():assert np.max(np.abs(record['estimate']))<=1.e-8
    if t[0].all() and not t[1:].any():
        if record['rank']==X.shape[1]:
            assert np.max(np.abs(np.array(record['estimate'])-N))<=1.e-7
        else:
            # Documented failure mode of quota WLS when the sample omits
            # the full support of the negative-score indicator.
            assert (sid,band,arm,record['rank'])==(3,1,1,5)
            assert np.max(np.abs(np.array(record['estimate'])-N+9))<=1.e-7
    return [err,record['balance'],record['rounds'],record['cost']]

def main():
    design()
    rng=np.random.default_rng(121333)
    tr=[]
    for band in range(2):
        X=Fmat(band)
        for m in (0,1,17,512,1077,7000,22504,49000,N):
            t=rng.integers(2,size=(3,N)).astype(bool)
            t[0]=rng.permutation(N)<m
            if m==N:t[1:]=False
            for sid in range(6):
                for arm in (0,1):tr.append(trial(sid,band,arm,X,t))
        print('verified',band,len(tr),'max',np.max(tr,axis=0),'min',np.min(tr,axis=0))
    X=np.column_stack([np.ones(N),np.arange(N)==127])
    t=rng.integers(2,size=(3,N)).astype(bool)
    t[0]=True
    for arm in (0,1):tr.append(trial(0,0,arm,X,t))
    print('including high leverage',len(tr),'maximum',np.max(tr,axis=0))
if __name__=='__main__':main()
