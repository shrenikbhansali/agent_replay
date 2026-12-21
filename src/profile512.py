"""Measure exact reset costs in ALFWorld. No learning, official evaluation or plan request."""
import rooms509 as a
from rooms509 import *
import textworld.envs.pddl.logic as logic
import fast_downward
import resource,statistics
def profile():
    d=json.loads((OUT/'frame.json').read_text());assert d['pins']==pins()
    names=d['fixtures'][::4]
    stats=collections.defaultdict(list);curr=collections.Counter()
    def track(module,f):
        fn=getattr(module,f)
        def call(*args,**kw):
            mark=time.perf_counter();z=fn(*args,**kw)
            curr[f]+=time.perf_counter()-mark
            return z
        setattr(module,f,call)
    track(fast_downward,'pddl2sas');track(logic,'_parse_and_convert')
    with zipfile.ZipFile(GAME)as z:
        gram=collections.Counter();domains=collections.Counter()
        for f in d['games']:
            u=data(z,f)
            gram[hx(u['grammar'])]+=1;domains[hx(u['pddl_domain'])]+=1
        print('grammars,domains',len(gram),len(domains),gram.most_common(1)[0][1])
        for k in names:
            u=data(z,k)
            curr.clear();st=time.perf_counter()
            e=engine();curr['init']=time.perf_counter()-st
            st=time.perf_counter();e.load(u);curr['load']=time.perf_counter()-st
            st=time.perf_counter();first=e.reset();curr['reset']=time.perf_counter()-st
            st=time.perf_counter()
            sequence=[]
            for i in range(12):
                action='look' if i%2 else next((v for v in first['admissible_commands']if v.startswith('go to ')),'inventory')
                x,r,v=e.step(action)
                if v:break
                sequence.append(len(x['admissible_commands']))
            curr['steps']=time.perf_counter()-st
            raw=e.unwrapped
            curr['sas']=len(raw._pddl_state.sas)+len(raw._pddl_state.sas_replan)
            for label,value in curr.items():stats[label].append(value)
            print({k:round(n,4)for k,n in curr.items()})
    d=dict(n=len(names),grammar=len(gram),domains=len(domains),time=stats,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        job=os.environ['SLURM_JOB_ID'],source=sha(Path(__file__)),pins=pins())
    print('median',{k:statistics.median(x)for k,x in stats.items()})
    print(put(OUT/'profile512.json',d))
if __name__=='__main__':
    os.umask(0o077);profile()
