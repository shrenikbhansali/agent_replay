"""384. Restricted judge. The evolving learner never receives unsubmitted outcomes."""
from queryoracle import lookup,checks
import collections
def oracle(s):
    gold,initial=lookup(s,4)
    attempted=set()
    def begin(U,fp,obs):
        available=set(U)
        assert set(fp)==available==set(obs)and not attempted.intersection(available)
        def send(u,j):
            assert u in available and u not in attempted and 0<=j<3
            attempted.add(u)
            a=gold[u];x=fp[u][j]
            assert x is not None and obs[u]['eq'][0][j]>=0
            return int(a is not None and x[a[0]]==a[1])
        def close():
            assert available.intersection(attempted)=={u for u in U if max(obs[u]['eq'][0])>=0}
        return send,close
    return begin
