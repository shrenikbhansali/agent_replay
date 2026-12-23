"""Use exactly four memory cues during each eight-example practice episode."""
import sqlite3,os,sys,collections,json
import student1154 as s
from student1154 import Path,ROOT,hx,sha
def choose(seed,arm):
    lock=json.loads(s.LOCK.read_text())
    rows=s.a.read('memory',lock['jobs']['memory'])
    table={};counts=collections.Counter()
    for j in lock['common']:
        g=rows[j];ss=g['steps']
        valid=[i for i,t in enumerate(ss)if t['cmd']in t['menu']]
        records=[]
        for slot in range(8):
            i=valid[(2*slot+1)*len(valid)//16]
            t=ss[i];key=g['key']+'_'+str(slot)
            hist=[(x['cmd'],y['obs'])for x,y in zip(ss[:i],ss[1:i+1])]
            useful=t['search']and t['cmd'].startswith('go to ')and s.cue(ss[0]['obs'],hist).endswith('try '+t['cmd'][6:]+'.')
            weight={'mix':0,'show':-1,'hide':1}[arm]*int(useful)
            records.append((weight,hx([1160,seed,key]),key,i,bool(useful)))
        seen=collections.defaultdict(set)
        for k,(_,_,key,i,useful)in enumerate(sorted(records)):
            table[key]=k<4;seen[i].add(k<4)
            counts['matched']+=int(useful)
            counts['matched_shown']+=int(useful and k<4)
            counts['cue']+=int(k<4)
        counts['both']+=sum(len(v)>1 for v in seen.values())
        counts['distinct']+=len(seen)
    assert sum(table.values())==888
    return table,dict(counts)
def configure():
    import cxlearn938 as l
    original=s.dataset;pins=s.pins;cfg=s.config
    def config(args):
        assert args[2]in ('mix','hide','show')
        m,seed,_,support,n=cfg(args[:2]+['memory']+args[3:])
        return m,seed,args[2],support,n
    def dataset(tk,seed,arm):
        table,counts=choose(seed,arm)
        without,a=original(tk,seed,'memory')
        withcue,b=original(tk,seed,'visible')
        assert a['labels']==b['labels']
        enc=[]
        for xs,ys in zip(without,withcue,strict=True):
            step=[]
            for x,y in zip(xs,ys,strict=True):
                assert x[0]==y[0]and x[2:]==y[2:]
                step.append(y if table[x[0]]else x)
            enc.append(step)
        return enc,dict(a,inputs=hx(enc),stats=l.summarize(enc),counts=counts,assignment=hx(table))
    def sources(*args):
        return {**pins(*args),'src/mix1160.py':sha(Path(__file__)),'notes/1160_pre.md':sha(ROOT/'notes/1160_pre.md')}
    s.dataset=dataset;s.pins=sources;s.config=config
if __name__=='__main__':
    configure()
    if sys.argv[1]=='check':s.run(sys.argv[3:],sys.argv[2],True)
    elif sys.argv[1]=='run':s.run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
