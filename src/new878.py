"""Partition only STE training requests absent from both development panels."""
import sqlite3,sys,os,collections,itertools
import extend745 as prior
from extend745 import original,ROOT,Path,hx,put,sha,load,normal
PLAN=ROOT/'notes/878_pre.md'
OUT=ROOT/'results/program/878'
LOCK=OUT/'checked.json'
NUM={'one':368,'two':368,'end':460}
def pins():
    assert load(prior.LOCK)['pins']==prior.pins()
    assert load(original.LOCK)['pins']==original.pins()
    return {str(q.relative_to(ROOT)):sha(q)for q in (Path(__file__).resolve(),PLAN,prior.LOCK,original.LOCK,original.CERT,Path(original.__file__),Path(prior.__file__))}
def split(other=False):
    rows,cat,_=original.src.gather()
    assert hx(rows)==load(original.CERT)['data']and hx(cat)==load(original.CERT)['ids']
    assert len({normal(x['q'])for x in rows})==len({x['key']for x in rows})==len(rows)==6672
    eligible={z['key']:z for z in rows}
    past=[{x['key']for i in range(4)for x in original.fetch(t,i)}for t in ('fit','public')]+[{x['key']for x in prior.fetch('questions')}]
    assert [len(g)for g in past]==[1200,800,1169]
    used=set.union(*past)
    assert len(used)==3169 and used<eligible.keys()
    panels={k:[]for k in NUM};counts={}
    if other:
        cached=collections.defaultdict(list)
        for v in sorted(rows,key=lambda r:hx([original.SEED,r['key']])):
            if v['key']not in used:cached[v['action']].append(v)
        for k in sorted(cat,reverse=True):
            z=cached[k]
            if len(z)<26:continue
            counts[hx(k)]=cat[k]
            for i,x in enumerate(z):
                if i<26:panels['one'if i<8 else'two'if i<16 else'end'].append(x)
    else:
        for k in sorted(cat):
            seq=original.order([x for x in rows if x['action']==k])
            for segment,pool in zip([seq[:24],seq[24:40],seq[40:64]],past,strict=True):
                assert {x['key']for x in segment}=={j for j in pool if eligible[j]['action']==k}
            if len(seq)<90:continue
            counts[hx(k)]=cat[k]
            for name,u,v in [('one',64,72),('two',72,80),('end',80,90)]:panels[name].extend(seq[u:v])
    assert len(counts)==46
    new={x['key']for group in panels.values()for x in group}
    assert len(new)==1196 and not used&new and len(eligible.keys()-used-new)==2307
    assert not {normal(eligible[k]['q'])for k in new}&{normal(eligible[k]['q'])for k in used}
    files={}
    for k,group in panels.items():
        assert len(group)==NUM[k]and {hx(x['action'])for x in group}==counts.keys()
        assert set(collections.Counter(x['action']for x in group).values())=={len(group)//46}
        group=sorted(group,key=lambda r:hx(['stream878',k,r['key']]))
        files[k]=[dict(key=x['key'],q=x['q'])for x in group]
        files[k+'_truth']=[{t:x[t]for t in ('key','action','args','at')}for x in group]
    return files,counts
def questions(k):
    assert k in NUM
    p=OUT/(k+'.json')
    assert sha(p)==load(LOCK)['files'][k]
    items=load(p)
    assert len(items)==NUM[k]and all(set(x)=={'key','q'}for x in items)
    return items
def run():
    code=pins();a,n=split();b,t=split(True)
    assert code==pins()and a==b and n==t
    files={k:put(OUT/(k+'.json'),v)for k,v in a.items()}
    for k,v in b.items():
        p=OUT/(k+'.json')
        assert files[k]==sha(p)and v==load(p)
    stamp=put(LOCK,dict(job=os.environ['SLURM_JOB_ID'],files=files,tools=n,counts=NUM,pins=code))
    for k in NUM:assert questions(k)==a[k]
    print('verified',len(n),NUM,collections.Counter(n.values()),stamp,flush=True)
if __name__=='__main__':os.umask(0o077);run()
