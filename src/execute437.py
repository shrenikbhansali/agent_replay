"""Private ALFWorld trials. Only the named successful pilot episodes are released."""
from boot435 import inputs,play,VAULT,index
from trial437 import (ROOT,HERE,BASE,SEED,CAP,LABEL,POST,REPS,N,read,write,sha,ghash,np,policies,
                      sys,os,requests,batch,groups,freeze,positive)
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import time,secrets,traceback
AREA=VAULT/'trial437'
KEY=AREA/'coins.json'
STAMP=AREA/'manifest.json'
def output(i):return AREA/f'games{i}.json'
def marks():
    return {**freeze(),**{p.name:sha(p)for p in [ROOT/'src'/(x+'.py')for x in ('execute437','boot435')]}}
def solve(args):
    u,path,d,initial=args
    try:
        seq=[play(path,d,initial,lab,z,order)for lab,z,order in zip(LABEL,
            [A.original,A.new,A.dense],[None,A.order[u],None])]
        return u,seq
    except Exception:
        # Do not put failed assignments or outcome information in the public progress log.
        return u,{'exception':traceback.format_exc()}
def run(i):
    global A
    ids=batch(i)
    A=policies()
    data={};errors=0
    with ProcessPoolExecutor(max_workers=int(os.environ['SLURM_CPUS_PER_TASK']))as ex:
        for u,v in ex.map(solve,inputs(A.q,ids)):
            data[u]=v
            if isinstance(v,dict):errors+=1
            if len(data)%64==0:print('executed',i,len(data),errors,flush=True)
            if errors>=4:break
    if errors:
        write(AREA/('failure_'+os.environ['SLURM_JOB_ID']+'.json'),{u:v for u,v in data.items()if isinstance(v,dict)})
        raise ValueError('simulator exception, private report saved')
    # The archive enumerates the two scene splits interleaved.
    # Validate exact membership and restore the registered split order.
    assert len(data)==len(ids) and set(data)==set(ids)
    data={u:data[u] for u in ids}
    assert list(data)==ids
    sig=write(output(i),dict(files=marks(),job=os.environ['SLURM_JOB_ID'],data=data))
    print('checked',i,len(ids),len(ids)*len(LABEL),sig,flush=True)
def boards():
    out={}
    for i in range(N):
        rec=read(output(i))
        assert rec['files']==marks()and list(rec['data'])==batch(i)
        out.update(rec['data'])
    assert len(out)==len(groups())and set(out)==set(groups())
    for u,a in out.items():
        assert [z['agent']for z in a]==list(LABEL)
        for z in a:
            assert len(z['log'])==z['status']['commands']<=CAP
            assert bool(z['log'][-1][2])==bool(z['status']['win'])and not any(x[2]for x in z['log'][:-1])
    return out
def coins():
    q=requests()
    if not KEY.exists():
        secret=[[secrets.randbelow(4) for _ in q['trial']]for r in REPS]
        write(KEY,dict(marks=marks(),ids=q['trial'],assignment=secret))
    k=read(KEY)
    assert k['marks']==marks() and k['ids']==q['trial']
    A=np.asarray(k['assignment'],int)
    assert A.shape==(len(REPS),len(q['trial']))and np.isin(A,range(4)).all()
    return A
def prepare():
    # Keep the pilot and pending grades on distinct files. Evaluation of the latter is a later step.
    assert not STAMP.exists()
    A=coins()
    q=requests();out=boards()
    for r in REPS:
        wins={}
        for u,a in zip(q['trial'],A[r]):
            if a!=POST and out[u][a]['status']['win']:
                wins[u]=out[u][a]
        print('release',r,len(wins),write(positive(r),dict(freeze=freeze(),r=r,wins=wins)),flush=True)
    sign=write(STAMP,dict(marks=marks(),key=sha(KEY),sessions=[sha(output(i))for i in range(N)],
        public=[sha(positive(r))for r in REPS]))
    print('manifest',sign,flush=True)
def sealed():
    m=read(STAMP)
    assert m['marks']==marks()and m['key']==sha(KEY)
    assert m['public']==[sha(positive(r))for r in REPS]
    return m
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='coins':coins();print('coins locked',sha(KEY))
    else:run(int(sys.argv[1]))
