"""Time vocabulary-bound checks without looking at any prompts or outputs."""
import sqlite3,time
from panel500 import tok
for m in ('olmo7','zd'):
    r=tok(m)
    t=time.perf_counter()
    n=500
    x=set(len(r)for _ in range(n))
    dt=time.perf_counter()-t
    print('vocab',m,x,'seconds per call',dt/n,'seconds per 10^6 tokens',dt/n*1e6)
    sig=len(r.get_vocab())
    assert list(x)==[sig]and len(r)==sig
    t=time.perf_counter()
    for i in range(n):r.decode([312,5934,1021],skip_special_tokens=True,clean_up_tokenization_spaces=False)
    print('decode',m,time.perf_counter()-t)
