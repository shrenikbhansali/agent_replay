"""Finite post-training audit and private scoring. Verify exact ranking under compatible CPU math kernels.
Select the BLAS setting solely from the public retrieval trace, prior to reconstruction or scoring.
No changes to training, the replay or score acceptance tests. See notes/392_replay.md, SkylakeX extension 405."""
import subprocess,sys,os
from pathlib import Path
def examine(lib,s,v,k):
    if lib=='stream':
        from streamaudit import args,inspect,stage,read,block,public,init,bodies
    elif lib=='paid':
        from paidaudit import args,inspect,stage,read,block,public,init,bodies
    else:raise ValueError(lib)
    a=args(s,v,k);d,z=inspect(a);x=public();env=init(x);bank=[]
    mismatches=[];n=[]
    for t in range(1,4):
        f,r=stage(d,t,z)
        bank.extend(read(f/'history.json')['M'])
        ids=(block(x,a,t+1)if t<3 else [])+x['dev']
        retrieved=read(f/'retrieved.json')
        _,look=bodies(env,bank,ids)
        assert set(retrieved)==set(look)==set(ids)
        mismatches.append(sum(retrieved[u]!=look[u]for u in ids));n.append(len(ids))
    print('kernel',os.environ['OPENBLAS_CORETYPE'],lib,s,v,k,n,mismatches,flush=True)
    return int(bool(sum(mismatches)))
def run(lib,s,v,k):
    assert lib in ('stream','paid')
    path=Path(__file__).resolve().parent
    env=None
    for opt in ('SkylakeX',):
        e=dict(os.environ,OPENBLAS_CORETYPE=opt)
        z=subprocess.run([sys.executable,__file__,lib,s,v,k,'inspect'],env=e)
        if z.returncode==0:
            env=e;break
        if z.returncode!=8:raise RuntimeError('kernel check failed')
    if env is None:raise RuntimeError('no exact ranking found')
    cmd=[sys.executable,str(path/(lib+'audit.py')),s,v,k]
    subprocess.run(cmd,env=env,check=True)
    subprocess.run([sys.executable,str(path/(lib+'eval.py')),s,v,k],env=env,check=True)
    if lib=='stream'and v=='paired':
        subprocess.run([sys.executable,str(path/'pricemeasure.py'),s,k],env=env,check=True)
if __name__=='__main__':
    if len(sys.argv)==6 and sys.argv[-1]=='inspect':
        sys.exit(8*examine(*sys.argv[1:5]))
    run(*sys.argv[1:])
