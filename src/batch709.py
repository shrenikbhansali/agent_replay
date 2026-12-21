"""Disjoint invocation development panel, using the announced method names as the catalogue."""
import sqlite3,json,os,collections,itertools,functools,math,sys
from pathlib import Path
import inspect708 as src
from inspect708 import sha,ROOT,put,hx,normal,call,payload,write
import numpy as np
OUT=ROOT/'results/program/709'
DOC=ROOT/'notes/709_pre.md'
CERT=src.OUT/'verified.json'
LOCK=OUT/'verified.json'
SEED=14709
def load(p):return json.loads(p.read_bytes())
def pins():
    assert load(CERT)['pins']==src.pins()
    return dict(code=sha(Path(__file__)),spec=sha(DOC),data=sha(CERT))
def order(rows):
    return sorted(rows,key=lambda r:hx([SEED,r['key']]))
def select(items,i):
    n=round(.1*len(items))
    sel=np.random.RandomState(i).choice(len(items),n,replace=False)
    assert list(sel)==list(np.random.RandomState(i).permutation(len(items))[:n])
    return [items[j]for j in sel]
def split():
    rows,cat,_=src.gather()
    assert hx(rows)==load(CERT)['data']and hx(cat)==load(CERT)['ids']
    out={}
    for i in range(4):
        keys=sorted(k for k,t in cat.items()if t==i)
        p={'fit':[],'public':[],'truth':[]}
        pool=[];assess=[]
        for k in keys:
            a=order([r for r in rows if r['action']==k])
            assert len(a)>=40
            pool.extend(a[:24]);assess.extend(a[24:40])
        pool.sort(key=lambda r:r['idx'])
        assess.sort(key=lambda r:hx(['blind',r['key']]))
        for st,records in enumerate([pool,assess]):
            for r in records:
                ask=dict(key=r['key'],q=r['q'])
                gold=dict(action=r['action'],args=r['args'])
                if st:
                    p['public'].append(ask);p['truth'].append(dict(key=r['key'],**gold))
                else:p['fit'].append(dict(**ask,**gold))
        p['menu']=keys
        p['retain']=[x['key']for x in select(p['fit'],i)]
        for s,v in p.items():out[s+'/'+str(i)]=v
    items=sum((v for s,v in out.items()if s.startswith(('fit/','public/'))),[])
    assert len(items)==len({x['key']for x in items})==len({normal(x['q'])for x in items})==2000
    return out
def fetch(s,i):
    assert s in ('fit','menu','retain','public','truth')and i in range(4)
    u=s+'/'+str(i);p=OUT/(u+'.json');assert sha(p)==load(LOCK)['files'][u]
    return load(p)
@functools.lru_cache(None)
def vocab(q):return frozenset(normal(q).split())
def rank(x,choices):
    ws=vocab(x['q'])
    def score(r):
        other=vocab(r['q'])
        return -len(ws&other)/math.sqrt(len(ws)*len(other)),r['key']
    return sorted(choices,key=score)
def stats(files):
    rows=[];full=[];ret=[];counts=[];coverage=set();nprev=0
    def get(s,i):return files[s+'/'+str(i)]
    for i in range(4):
        new=get('fit',i);stored=set(get('retain',i))
        block=[x for x in new if x['key']in stored]
        assert len(block)==len(stored)
        counts.append(dict(stage=i,tools=len(get('menu',i)),new=len(new),past=len(ret),exposed=len({x['action']for x in ret}),
            history=len(full),store=len(block),stored_names=len({x['action']for x in block})))
        full.extend(new);ret.extend(block)
        fixed={call(x)for x in full}
        for q,z in zip(get('public',i),get('truth',i),strict=True):
            assert q['key']==z['key']
            same=int(call(z)in fixed);name=z['action'];nprev+=same
            counts[-1]['eval']=counts[-1].get('eval',0)+1
            for step in ('arrive','end'):
                pre=i+1 if step=='arrive'else 4
                pool=sum([get('fit',j)for j in range(pre)],[])
                keep=set(sum([get('retain',j)for j in range(pre)],[]))
                p=rank(q,pool)
                small=[x for x in p if x['key']in keep]
                assert len(keep)==len(small)
                for asset,items in [('all',p),('sample',small)]:
                    match=items[0];m=match['action']==name
                    w=vocab(q['q']);v=vocab(match['q'])
                    rows.append(dict(step=step,method=asset,key=q['key'],api=hx(name),at=i,size=len(items),
                        name=int(name.casefold()in q['q'].casefold()),repeat=same,empty=int(not z['args']),
                        overlap=len(w&v)/math.sqrt(len(w)*len(v)),same_words=int(v==w),cover=int(any(r['action']==name for r in items)),
                        correct=int(m),joint=int(call(match)==call(z))))
    assert len(rows)==3200
    return rows,counts
def main(mode):
    p=pins();files=split();rows,counts=stats(files)
    assert p==pins()
    j=os.environ['SLURM_JOB_ID']
    m=OUT/'manifest.json'
    if mode=='split':
        a={u:put(OUT/(u+'.json'),v)for u,v in files.items()}
        print('created',put(m,dict(job=j,pins=p,files=a,stats=hx(rows),counts=counts)))
    else:
        assert mode=='verify';z=load(m)
        assert z['pins']==p and z['stats']==hx(rows)and z['counts']==counts
        for u,v in files.items():
            q=OUT/(u+'.json')
            assert sha(q)==z['files'][u]and load(q)==v
        signatures=dict(summary=write(OUT/'counts.csv',counts),rows=write(OUT/'neighbors.csv',rows))
        for phase in ('arrive','end'):
            for asset in ('all','sample'):
                b=[r for r in rows if r['step']==phase and r['method']==asset]
                assert len(b)==800
                print(phase,asset,*(f"{k}={sum(r[k]for r in b)}"for k in ('name','repeat','empty','same_words','cover','correct','joint')))
        print('verified',put(LOCK,dict(**z,manifest=sha(m),checked=j,**signatures)))
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
