"""Count every retained demo. Check original trained snapshots and privacy of the serving prompts."""
import sqlite3
import serve813 as serve
from serve813 import config,hx,sha,plan,study,orig
def test():
    for m in ('olmo1','olmo7'):
        for p in ('D','LW'):
            a=config(m,p);sig,f,r,msgs,routes,fee=serve.prepare(a)
            assert sha(f)==r['weight']and set(msgs)=={x for v in routes.values()for x in v.values()}
            assert len(routes)==4800
            choices,seal,tag=plan.read()
            mem,asks=plan.available()
            for bank in plan.PAIRS:
                keep=seal['policies'][bank]['ids']
                for k,q in asks.items():
                    path=routes[bank+'|'+k]
                    for view,h in path.items():
                        demos=[]if view=='D'else choices[bank][view[-1]][k]['keys']
                        assert all(i in keep and i!=k for i in demos)
                        assert msgs[h]==orig.old.message(q,orig.old.state(3)[0]if view.startswith('L')else[],[mem[x]for x in demos])
            print('passed',m,p,fee['n'],len(msgs),flush=True)
if __name__=='__main__':test()
