"""334. Reuse the audited continual agent, with a one-use terminal verifier."""
from teach_numpy import select
if __name__=='__main__':select()
from live_data import references,required,ROOT,tx,verify_only
from graph_store import alternatives
from teach_state import ingredients as old
from pathlib import Path
import sys,numpy as np,os
def ingredients():return old()+[ROOT/'src'/'singlelive.py',ROOT/'src'/'teach_grade.py',ROOT/'notes'/'334_replan_pre.md']
def label(q):return f'live334_{q.size}_{q.area}_{q.policy}_{q.deploy}_{q.cost}_{q.acquire}_{q.seed}_{q.tag}'
class Once:
    def __init__(self,area,bs):
        self.__y=references(area,'stream',bs)
        self.__used=set()
    def commit(self,u,answer):
        assert u not in self.__used
        self.__used.add(u)
        if answer is None:return []
        z,t,k=answer
        bit=verify_only(self.__y[u])(z,t)
        return [dict(law=k,nodes=tx(z),links=tx(t),passed=bit)]
    def batch(self,group,values):
        calls={}
        for u,b in group.items():
            assert all(np.isfinite(values[u][e])for e in required(b))
            calls[u]=next(alternatives(b,values[u]),None)
        return {u:self.commit(u,a)for u,a in calls.items()}
def use(module):
    module.ingredients=ingredients;module.PassBit=Once;module.label=label
def cli():
    import teach_loop as loop
    verify='--replay'in sys.argv
    if verify:sys.argv.remove('--replay')
    q=loop.parse()
    assert q.policy in ('uniform','off')and q.cost=='normal'and q.acquire=='full'
    if not verify:
        use(loop);loop.run(q)
    else:
        import teach_grade as grade
        use(grade);grade.evaluate(q)
if __name__=='__main__':cli()

