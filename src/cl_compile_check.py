"""Exhaust all three-change streams, including changes that cannot distinguish the attributes."""
from cl_compile import *
from itertools import product
def run():
    c=Counter();traces=0
    # All fixed binary choices as outputs and both possible answer slots.
    for bits in product(range(2),repeat=4):
        z=np.zeros((5,2))
        for j,v in enumerate(bits,1):z[j,v]=1
        for b,key,seq,name in product(BOARDS[1:],(0,1),product(range(3),repeat=3),ADAPT):
            truth=b[key]
            guess=key if name=='oracle'else 1-key
            p,cost=Runtime.start(name,b,truth,z,z,z,guess,guess)
            assert cost==(int(b[0]==b[1])*(2 if name in ('early','late')else 1 if name in ('early1','late1')else 0))
            possible={j for j in (0,1) if b[j]==truth}
            current=b;mistakes=0
            for version,op in enumerate(seq,1):
                current=toggle(current,op)
                tool=Environment(key,current)
                action=p.turn(version,tool.read,tool.reward,True)
                correct=tool.reward(action)
                mistakes+=int(not correct)
                if len(possible)==1 or current[0]==current[1]:assert correct
                if not correct:assert len(possible)==2
                possible&={j for j in (0,1) if current[j]==current[key]}
                assert possible==set(p.options)
                assert tool.calls==1
                for _ in range(2):assert tool.reward(p.turn(version,tool.read,tool.reward,True))
                assert tool.calls==1
            assert mistakes<=int(b[0]==b[1])
            c[mistakes]+=1;traces+=1
    print('exhaustive',traces,'mistakes',dict(c))
    # Exercise strong controls, including no-feedback semantics and field labels from prior interactions.
    n=0
    for s in SEEDS:
        g=np.random.default_rng(s)
        z=g.normal(size=(4,2,len(db()),5,2))
        history={}
        for h in range(3):history.update(intake(s,h,'hit',z[h,0]))
        for feedback,j,policy in product((True,False),(0,1),POLICIES):
            data=rollout(s,z,history,policy,feedback,j)
            for item in data:
                if policy=='stale':assert item['first']==1-item['target_changed']
                if policy=='oracle':assert item['all_success']==1
                if policy in ADAPT and not item['ambiguous']:assert item['all_success']==1
                if policy in ('version','warm'):assert item['execution_cost']==8
                if policy=='uncached':assert item['execution_cost']==24
                if policy in ('early','late'):assert item['total_cost']==2*item['ambiguous']
            n+=len(data)
    print('simulated',n,'release streams')
if __name__=='__main__':run()
