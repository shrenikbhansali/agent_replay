"""Inspect only metadata needed to match navigation query inputs on one fixture."""
from menu516 import *
def probe():
    from textworld.envs.pddl.textgen import ContextSensitiveGrammar as C
    original=C.derive
    signal=[]
    def derive(self,start,context=None):
        if start==NAV and not signal:
            mapping=[(k.name,v.type)for k,v in context['mapping'].items()]
            names=collections.Counter((f.name,len(f.arguments))for f in context['facts'])
            keys=[v.name for k,v in context['mapping'].items()if k.name=='lend']
            counts=collections.Counter(tuple(n.name in keys for n in f.arguments)for f in context['facts']if 'location'in f.name)
            print('maps',mapping,'tags',names.most_common(50),'relevant',counts,'match',len(keys),flush=True)
            signal.append(1)
        return original(self,start,context)
    C.derive=derive
    e=engine();k=frame()['fixtures'][0]
    with zipfile.ZipFile(GAME)as z:game=Game(e,data(z,k))
if __name__=='__main__':probe()
