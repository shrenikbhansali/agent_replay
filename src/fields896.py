"""Reconstruct the complete update denominator, without reading any evaluation question."""
import sqlite3,sys,os,collections,re,math
import local845 as sweep
from local845 import ROOT,Path,hx,sha,put,load,panel,t,src,config
from schoollm import adjust
DOC=ROOT/'notes/896_pre.md'
OUT=ROOT/'results/program/896'
def path(m):return OUT/(m+'.json')
def pins(m):
    s,h=sweep.read(m)
    q=s['sig'];u=sweep.path(m)
    for p in (DOC,Path(__file__),u):
        q['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    assert h==sha(u) and q['parent']['digest']==sha(ROOT/q['parent']['path'])
    q['sweep']=h
    return q
def words(s):return frozenset(re.findall(r'\w+',s.casefold()))
def jaccard(a,b):
    a,b=words(a),words(b)
    return len(a&b)/max(1,len(a|b))
def materialize(tr,m):
    a=config(m);record,_=sweep.read(m)
    idx,table=src.cache(tr,3);sweep.check_table(table,idx)
    assert tuple(src.VIEWS)==tuple('DFRL')
    assert len(idx)==386 and sum(x['at']==3 for x in idx.values())==312
    labels,age=sweep.mapping()
    bank=src.memory(3)
    names=[x['key']for x in sorted(bank,key=lambda x:(labels.index(hx(x['action'])),x['key']))]
    assert len(names)==len(set(names))==100 and all(k in idx for k in names)
    assert all(idx[k]['key']==k and hx(idx[k]['action'])==labels[i//2]for i,k in enumerate(names))
    assert len([x for x in bank if x['at']<3])==74
    weights=collections.Counter();n=collections.Counter()
    seq=src.dispatch(3,'B')
    lens=[];sched=[];margins=[]
    for i,batch in enumerate(seq):
        q=[table[src.code(k,v)]for k,v in batch]
        target=sum(len(r[2])for r in q)
        assert all(len(r[2])==len(table[src.code(k,'D')][2])for r,(k,v)in zip(q,batch,strict=True))
        lens.append(target);lr=adjust(i,len(seq),a.lr)
        slots=collections.defaultdict(list)
        for k,v in batch:slots[k].append(v)
        assert len(slots)==8 and all(sorted(x)in (['D','L'],['F','R'])for x in slots.values())
        assert sum(idx[k]['at']!=3 for k in slots)==4
        assert target==2*sum(len(table[src.code(k,'D')][2])for k in slots)
        sched.append(tuple(k for k,_ in batch))
        margins.append(tuple(v in 'RL'for k,v in batch))
        for k in slots:n[k]+=1;weights[k]+=lr/target
    assert len(lens)==78 and sum(lens)==20388 and sum(n.values())==624
    for g in sweep.GROUPS:
        for side in 'PM':
            flip=sweep.policy(g,side)
            f=record['plans'][g][side]
            assert f['totals']['out']==sum(lens)and f['acts']==flip
            # Compare key order and the example flag, as well as every denominator.
            steps=[]
            for j,keys in enumerate(sched):
                batch=[]
                for h,k in enumerate(keys):
                    q=flip.get(hx(idx[k]['action']))
                    v=seq[j][h][1] if q is None else ('DL'if q==1 else 'FR')[int(margins[j][h])]
                    batch.append(src.code(k,v))
                assert lens[j]==sum(len(table[z][2])for z in batch)
                steps.append(batch)
            assert f['schedule']==hx(steps)
    items=[];rows=[]
    for i,k in enumerate(names):
        z=idx[k];examples=src.basic.rank(3,z['q'])
        assert len(examples)==2 and all(x['key']in names and x['key']!=k for x in examples)
        b=[table[src.code(k,v)]for v in src.VIEWS]
        assert len(set(tuple(r[2])for r in b))==1
        items.append(dict(k=k,i=i,api=i//2,release=z['at']+1,occurrences=n[k],weight=weights[k],tokens=len(b[0][2]),
                lengths=[len(r[1])for r in b],keys=[x['key']for x in examples],hits=sum(x['action']==z['action']for x in examples),
                within=jaccard(z['q'],idx[names[i^1]]['q'])))
        rows.extend(b)
    assert len(rows)==400 and sum(z['occurrences']for z in items[:74])==312
    assert all(items[2*i]['occurrences']+items[2*i+1]['occurrences']in (8,9)for i in range(37))
    assert all(t['occurrences']==1 for t in items[74:])
    between=[[sum(jaccard(idx[names[2*i+u]]['q'],idx[names[2*j+v]]['q'])for u in (0,1)for v in (0,1))/4
               for j in range(50)]for i in range(37)]
    cost=dict(n=len(rows),inputs=sum(len(x[1])for x in rows),targets=sum(len(x[2])for x in rows),
              peak=max(len(x[1])+len(x[2])for x in rows))
    return rows,dict(inputs=hx(rows),items=items,order=labels,targets=lens,between=between,cost=cost)
def contract(m):
    p=path(m);x=load(p);assert x['pins']==pins(m)
    return x,sha(p)
def run():
    ref={}
    for m in ('olmo1','olmo7'):
        sig=pins(m);tr=panel.FixedSize(t.tokenizer(m))
        rows,info=materialize(tr,m)
        tr.check();assert sig==pins(m)
        print(m,info['cost'],sum(z['hits']for z in info['items']),flush=True)
        ref[m]=dict(job=os.environ['SLURM_JOB_ID'],pins=sig,manifest=info)
    assert ref['olmo1']['manifest']==ref['olmo7']['manifest']
    for m,doc in ref.items():print(m,put(path(m),doc),flush=True)
if __name__=='__main__':os.umask(0o077);run()
