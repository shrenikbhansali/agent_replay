"""CPU tests of the actual feedback interface and causal state transitions."""
from streams import *
from schoolscore import execute,partition
from streamjudge import oracle
from queryoracle import lookup
def do(s):
    v=public();env=init(v)
    a=args(s,'paired',3841);U=block(v,a,1)
    body=start(s,v,U)
    obs,f,n=assemble(v,U,body,execute,partition)
    t,z=lookup(s,4)
    for u in U:assert f[u]==[z[u][i]for i in [1,0,3]]
    choose=apply(env,U,obs,None)
    for arm in ARMS:
        a=args(s,arm,3841)
        begin=oracle(s)
        send,close=begin(U,f,obs)
        r=take(a,1,U,obs,choose,send);close()
        if arm in ('flat','paired'):
            send,close=oracle(s)(U,f,obs)
            q=take(a,1,U,obs,choose,send,False);close()
            assert r.W==q.W and r.M==q.M and r.H==q.H
        tutor=refit(env,r.H)
        decision=apply(env,U,obs,tutor)
        assert all(o['inc']>=0 or max(obs[u]['eq'][0])<0 for u,o in decision.items())
        rows,steps=trainrows(env,a,r.W,1)
        p,l=memory(env,r.M,block(v,a,2))
        print('valid',s,arm,len(rows),len(steps),len(r.M),len(r.H),sum(t['skip']for t in r.log),
            sum((t['grade']or 0)for t in r.log),sum(not w for w in l.values()),tutor['grad'],flush=True)
    print('complete',s)
if __name__=='__main__':do(sys.argv[1])
