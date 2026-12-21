"""389. Cross-check the paid learner with a counterfactual unlimited grader on initial public panels."""
from paid import *
from paidaudit import files
from paideval import full,lookup
from schoolscore import execute,partition
from streamjudge import oracle
from classpanel import reduce_panel
import sys
def run(s):
    v=public();env=init(v)
    a=args(s,'blend',3841);U=block(v,a,1)
    body=start(s,v,U)
    obs,f,n=assemble(v,U,body,execute,partition)
    choose=apply(env,U,obs,None)
    t,z=lookup(s,4);check=full(t,f,obs,choose)
    assert all(p.exists()for p in files(s))
    for k in (3841,3842,3843):
        for arm in ARMS:
            a=args(s,arm,k);outputs=[]
            for mode in (True,False):
                send,close=oracle(s)(U,f,obs)
                x=take(a,1,U,obs,choose,send,mode);close()
                outputs.append(x)
            x,g=outputs
            assert x.W==g.W and x.M==g.M and x.H==g.H
            rank=order(a,1,U)
            offered=[]
            for i,row in enumerate(g.log):
                u=row['uid'];h=check[u];p=h.g
                assert u==rank[i]
                if not h.v:continue
                j=int(np.argmax(h.x));prob=serve(p,a.alpha)[j]
                if p.rep[j]==row['send']and uniform(k,'approve',u)<a.alpha/prob:
                    offered.append((i,u,obs[u]['docs'][p.rep[j]]['sql'],int(j!=0),int(p.slot[0]!=j)))
            B=offered[:a.W]
            if arm=='blend':
                M=sorted(B,key=lambda r:(-r[3],-r[4],r[0]))[:a.M]
            else:M=[r for r in (B if arm=='nested'else offered)if r[3]][:a.M]
            assert [[r[1],r[2]]for r in B]==x.W and [[r[1],r[2]]for r in sorted(M)]==x.M
            if arm=='separate':prev=x
            else:assert x.W==prev.W and x.H==prev.H
            if k==3841:
                model=refit(env,x.H)
                apply(env,U,obs,model)
                trainrows(env,a,x.W,1)
            prompts,links=memory(env,x.M,block(v,a,2))
            print('valid',s,k,arm,len(x.W),len(x.M),len(x.H),sum(r['skip']for r in x.log),
                sum(r['grade']or 0 for r in x.log),sum(not l for l in links.values()),flush=True)
    print('verified',s)
if __name__=='__main__':run(sys.argv[1])
