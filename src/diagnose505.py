"""Detect variation in text and reward under seeded ScienceWorld resets."""
import world505 as a
from world505 import (os,sys,Path,put,hx,sha,ROOT,OUT,json,tempfile,base,unpack)
import re,collections
def bag(s):
    return sorted(re.findall(r'\S+',s))
def lines(s):
    return sorted(v.strip()for v in s.splitlines()if v.strip())
def gather(guard,index):
    w=base.sci();data={}
    try:
        for k in index:
            t=k['t'];v=k['v']
            b=a.quick(w,t,v,guard)
            data[t]=dict(v=v,goal=b['goal'],obs=[b['initial']]+[s[1]for s in b['trace']],scores=[s[2:]for s in b['trace']])
    finally:w.close()
    return data
def grade(doc):
    out={}
    for t in doc[0]:
        obs=[d[t]['obs']for d in doc]
        one=lambda a:len(set(map(hx,a)))==1
        eq=lambda fn:[one(map(fn,arr))for arr in zip(*obs)]
        z={k:one([d[t][k]for d in doc])for k in ['goal','scores']}
        z.update(length=one([len(x)for x in obs]),texts=eq(str),lines=eq(lines),bags=eq(bag))
        out[t]=z
    return out
def run():
    g=a.pilot();x=json.loads((OUT/'science.json').read_text())
    assert x['pins']==a.pins()
    with tempfile.TemporaryDirectory()as loc:
        unpack(loc)
        index=x['items'];doc=[]
        for j in range(4):
            doc.append(gather(g,index[::1 if j<2 else -1]))
    stats=grade(doc);tags={}
    for k,v in next(iter(stats.values())).items():
        if isinstance(v,list):tags[k]=sum(all(r[k])for r in stats.values())
        else:tags[k]=sum(r[k]for r in stats.values())
    print(tags)
    print(put(OUT/'diagnosis.json',dict(php=sha(Path(__file__)),pins=a.pins(),data=doc,stats=stats,totals=tags)))
if __name__=='__main__':
    os.umask(0o077);run()
