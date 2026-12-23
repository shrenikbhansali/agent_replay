"""Keep all opening moves exactly as in random half. Reallocate the remaining cues only."""
import sqlite3,os,sys,collections,json
import mix1160 as mix
from mix1160 import s,sha,hx,ROOT,Path
choose0=mix.choose
def choose(seed,arm):
    assert arm in ('latehide','lateshow')
    baseline=choose0(seed,'mix')[0]
    lock=json.loads(s.LOCK.read_text())
    rows=s.a.read('memory',lock['jobs']['memory']);counts=collections.Counter()
    table={};fixed=[]
    for j in lock['common']:
        g=rows[j];ss=g['steps'];valid=[i for i,t in enumerate(ss)if t['cmd']in t['menu']]
        entries=[]
        for slot in range(8):
            i=valid[(2*slot+1)*len(valid)//16];t=ss[i];key=g['key']+'_'+str(slot)
            hist=[(x['cmd'],y['obs'])for x,y in zip(ss[:i],ss[1:i+1])]
            hit=bool(t['search']and s.cue(ss[0]['obs'],hist).endswith('try '+t['cmd'][6:]+'.'))
            rank=(1 if arm=='latehide'else -1)*int(hit)
            if i==0:
                rank=-2 if baseline[key]else 2
                fixed.append(key)
            entries.append((rank,hx([1160,seed,key]),key,i,hit))
        seen=collections.defaultdict(set)
        for k,(_,_,key,i,hit)in enumerate(sorted(entries)):
            table[key]=k<4;seen[i].add(k<4)
            counts['matched']+=int(hit);counts['matched_shown']+=int(hit and k<4)
            counts['cue']+=int(k<4)
        counts['both']+=sum(len(v)>1 for v in seen.values());counts['distinct']+=len(seen)
    assert sum(table.values())==888 and len(fixed)==244 and all(table[k]==baseline[k]for k in fixed)
    counts['opening_on']=sum(table[k]for k in fixed)
    counts['opening_off']=len(fixed)-counts['opening_on']
    return table,dict(counts)
def configure():
    mix.configure()
    mix.choose=choose
    pins=s.pins;config=s.config
    def cfg(args):
        assert args[2]in ('latehide','lateshow')
        m,seed,_,support,n=config(args[:2]+['mix']+args[3:])
        return m,seed,args[2],support,n
    def sources(*args):return {**pins(*args),'src/opening1164.py':sha(Path(__file__)),'notes/1164_pre.md':sha(ROOT/'notes/1164_pre.md')}
    s.config=cfg;s.pins=sources
if __name__=='__main__':
    configure()
    if sys.argv[1]=='check':s.run(sys.argv[3:],sys.argv[2],True)
    else:s.run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
