"""Check bytes and individual adapter entries before composing two potential outcomes."""
import numpy as np
from safetensors.numpy import load_file
from api_data import ROOT,sha
from api_outcome import spec
from api_bank import completed
def compare(m):
    x,y=[completed(spec(m,'pair',v))for v in ('plain','recall')]
    assert sha(x/'curriculum.json')==sha(y/'curriculum.json')
    a,b=[load_file(str(d/'adapter'/'adapter_model.safetensors'))for d in (x,y)]
    assert set(a)==set(b)
    norm=sum(np.vdot(v,v)for v in a.values())
    diffs=[(a[k]-b[k])for k in a]
    n=sum(w.size for w in diffs)
    print(m,'n',n,'max',max(np.max(abs(w))for w in diffs),'different',sum(np.count_nonzero(w)for w in diffs),
         'relative',np.sqrt(sum(np.vdot(w,w)for w in diffs)/norm),
         'training loss identical',sha(x/'loss.npy')==sha(y/'loss.npy'))
if __name__=='__main__':
    for m in ('olmo1','olmo7'):compare(m)
