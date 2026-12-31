"""Check a whole benchmark against per-repetition score vectors and paired dense results."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

def verify(p,reps):
    x=json.loads(p.read_text())
    assert p.name==f"{x['tag']}_{x['k']}_timing.json" and p.parent.name==x['job']
    assert len(x['replicates'])==reps
    for field,source in [('program','rank2/timing.py'), ('protocol','prereg/rank2_timing.md')]:
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==x[field]
    methods=['fixed_dense','fixed_group','fixed_serial','dynamic_dense','dynamic_group']
    stats={m:[] for m in methods}
    for r,row in enumerate(x['replicates']):
        assert sorted(row['order'])==sorted(methods)
        observed={}
        for m in methods:
            with np.load(p.with_name(f"{x['tag']}_{x['k']}_{r}_{m}.npz")) as arr:
                ids,s,y=[arr[k] for k in ('ids','scores','y')]
            z=row[m]
            assert len(ids)==len(s)==len(set(ids))==z['unique'] and np.isfinite(s).all()
            assert np.all(np.diff(ids)>0) and y.shape==(x['mixed'],) and ((0<=y)&(y<=1)).all()
            assert z['grade_digest']==hashlib.sha256(y.tobytes()).hexdigest()
            observed[m]=ids,s.astype(float),y
        for m,(ids,s,y) in observed.items():
            z=row[m]
            for mode in ('fixed','dynamic'):
                a,b,c=observed[mode+'_dense']
                pos=np.searchsorted(a,ids)
                assert np.array_equal(a[pos],ids)
                dl=s-b[pos]
                d=y-c
                ref=z[mode]
                assert ref['different_logits']==np.count_nonzero(dl) and ref['different_grades']==np.count_nonzero(d)
                for k,v in dict(abs_mean=np.abs(dl).mean(),peak=np.abs(dl).max(),absolute=np.abs(d).sum(),signed=d.sum()).items():
                    assert np.isclose(ref[k],v,atol=1e-12,rtol=0)
            stats[m].append([z['seconds'],z['unique'],z['tokens'],z['padded_tokens'],z['fixed']['different_logits'],z['fixed']['different_grades'],z['dynamic']['different_grades']])
    print(p,x['mixed'],reps)
    for m,v in stats.items(): print(m,np.round(np.median(v,axis=0),4).tolist())

if __name__=='__main__':verify(Path(sys.argv[1]),int(sys.argv[2]))
