"""ALFWorld timing restricted to the 509 fixtures."""
from restore512 import *
import pstats,cProfile
from textworld.envs.pddl.textgen import ContextSensitiveGrammar
from collections import Counter
def profile():
    rep=verified();d=frame()
    e=engine();meter=cProfile.Profile();c=Counter()
    wrap=ContextSensitiveGrammar.derive
    def watch(self,start,context={}):
        now=time.perf_counter();result=wrap(self,start,context);c[start]+=(time.perf_counter()-now);return result
    ContextSensitiveGrammar.derive=watch
    with restore(rep),zipfile.ZipFile(GAME)as z:
        for k,expected in zip(d['fixtures'][::6],d['validation'][::6]):
            g=Game(e,data(z,k))
            meter.enable()
            steps=[g.initial]+[exercise(g,j)for j in range(12)if not g.done]
            meter.disable()
            assert hx(steps)==expected['trace']
    pstats.Stats(meter).strip_dirs().sort_stats('cumulative').print_stats(28)
    pstats.Stats(meter).strip_dirs().sort_stats('tottime').print_stats(20)
    print('derived',c.most_common(14))
if __name__=='__main__':profile()
