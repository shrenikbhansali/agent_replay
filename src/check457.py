"""Replay public demonstration IDs using CPU kernels. No pilot marks or grades."""
from board448 import *
import os
for k in SEEDS:
    b=load('7',k)
    m,x=contexts(b)
    for a in ARMS:
        [p]=(ROOT/'runs').glob(f'inside448_7_{a}_{k}_*/complete.json')
        f=p.parent/'examples.json'
        y=read(f)
        assert sha(f)==read(p)['bank'] and y['A']==b.A
        neq=[u for u in b.ids if m[u]!=y['m'][u]]
        print(os.getenv('OPENBLAS_CORETYPE'),a,k,len(neq),len(m),len(y['m']),flush=True)
