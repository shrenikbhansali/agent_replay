"""324. Recover equality classes of proposed terminal plans in 312. Record plans before labels."""
from teach_numpy import select
if __name__=='__main__':select()
from refit_exact import (history,terms,boards,rulebook,Meta,scores,AREACODES,unpack,verify_asset,
    State,query_state,fit,predict,correct,references,OUT,ROOT,sha)
from response_seeds import index
from factor307 import read,write
from itertools import product
import numpy as np,json,hashlib,sys,time,os
def tuplestruct(o):
    if o is None:return None
    if isinstance(o,(tuple,list)):return tuple(map(tuplestruct,o))
    return int(o)
KEYS=list(product(range(2),repeat=3))
def label(k):return 's'+''.join(map(str,k))
def run(m,a,arm):
    t=time.monotonic();area=AREACODES[a]
    log=OUT/f'exact312_{m}_{a}_{arm}_cases.csv'
    h=history(index(m,a,arm));args=h.args
    assert (args.deploy=='portable')==(arm[0]in 'PU')
    dev=boards(area,'dev');stream=boards(area,'stream')
    bs={**stream,**dev}
    book={u:rulebook(bs[u],area)for u in [*h.archive,*dev]}
    meta=Meta(stream,book,h.archive)
    prior=scores('olmo'+m,area)
    z0={c:prior['stream',c[0]][c[1]]for k in meta.channels.values()for c in k.coords}
    q0={u:prior['dev',u]for u in dev}
    q1=unpack(dev,dev,verify_asset(h.d,h.ledger['dev'],'dev.npy',np.load))
    last=h.rec[-1]
    new=State.load(h.d,3,last['public'])
    old,c0,_,_=fit(meta,z0,terms(args),float(args.deploy=='portable'))
    ext=[query_state(old,c0,q0,bs,book,dev),query_state(new,last['cal'],q1,bs,book,dev)]
    actions={}
    for u,b in dev.items():
        def choose(i):
            return tuplestruct(predict(b,sum(ext[ix][j][u]for j,ix in enumerate(i))))
        actions[u]=[choose(i)for i in KEYS]
    key=OUT/f'actions324_{m}_{a}_{arm}'
    path=key.with_suffix('.json')
    assert not path.exists()
    path.write_text(json.dumps(actions,separators=(',',':')))
    # Correctness is read only after actions are fixed. Match the main calibration of 312 exactly.
    obs=[r for r in read(log)if r['calibration']=='main']
    assert list(actions)==[r['uid']for r in obs]
    ref=references(area,'dev',dev)
    counts=[]
    for row in obs:
        u=row['uid']
        y=[correct(s,ref[u])for s in actions[u]]
        assert [int(row[label(k)])for k in KEYS]==y and y[-1]==h.ref[u]
        counts.append(len(set(actions[u])))
    log_key=key.with_suffix('.txt')
    log_key.write_text(json.dumps(dict(answers=sha(log),actions=sha(path),code=sha(ROOT/'src'/'editplans.py'),
                   history=h.d.name,elapsed=time.monotonic()-t,job=os.environ['SLURM_JOB_ID']),indent=1))
    print('verified',key.name,len(actions),np.bincount(counts),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    m,a,arms=sys.argv[1:4]
    for b in a:
        for e in arms:
            for s in [307,317,327]:run(m,b,e+str(s))

