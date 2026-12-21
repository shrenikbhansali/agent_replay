"""Primitive imitation using the same games, reservoir and repeated slots as the induced-call study."""
import sqlite3,sys,time,os,collections,math,functools
import fit598 as demo
from fit598 import ROOT,Path,put,hx,sha,load,data,panel,t,NS,lang,lib,own,tokenize
OUT=ROOT/'results/program/607'
DOC=ROOT/'notes/607_pre.md'
CHOICES={'D':1,'T':1,'R':4}
def pins(m):
    own.prepare()
    v=demo.pins(m)
    for p in (Path(__file__),Path(demo.__file__),DOC,Path(data.wording.__file__)):
        v['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return v
@functools.lru_cache(None)
def archives():
    # Whole recorded games supply the available primitive decisions.
    own.prepare()
    bank,materials=data.verified();_,secure=lib.audit.verified();lookup={}
    for channel in ('initial','demo'):
        rows,refs=lib.audit.actions(channel)
        assert secure['history'][channel]==dict(histories=hx(rows),refs=refs)
        assert len(rows)==len({g['case']for g in rows})
        for q in sum(materials[channel],[]):
            g,=[u for u in rows if u['case']==q['key']]
            assert g['case']not in lookup and g['approved']and g['goal']==q['template']
            assert q['call']==lib.emit(lib.bind(g,bank))
            lookup[g['case']]=g
    assert len(lookup)==681
    return lookup,materials
def rows(tr,entry,q):
    src=entry['goal'];tag=entry['case'];history=[]
    for j,step in enumerate(entry['steps']):
        o=step['obs'];menu=step['menu']
        if not j:o=data.wording.amended(o,src,q)
        else:assert data.lessons.PREFIX not in o
        cmd=step['cmd'];key=tag+'_'+str(j)
        assert int(cmd in menu)==step['legal']
        yield key,t.question(tr,'home',q,o,menu,history),cmd
        history.append(dict(obs=o,menu=menu,cmd=cmd))
def expanded(stages,i,factor):
    new=[z['key']for z in stages[i]]
    pool=sorted([x['key']for s in stages[:i]for x in s],key=lambda k:hx([data.SEED,'previous',k]))[:256]
    assert new
    fresh=96 if pool else 128
    past=128-fresh
    out=data.draw(new,factor*fresh,i,'fresh')+data.draw(pool,factor*past,i,'replay')
    return out,dict(old=past*factor,fresh=fresh*factor,bank=len(pool))
def order(stages,i,factor,sizes,used):
    games,report=expanded(stages,i,factor)
    assert len(games)==128*factor
    slots=[]
    for key in games:
        n=sizes[key]
        occurrence=used[key];cycle,loc=divmod(occurrence,n)
        positions=sorted(range(n),key=lambda j:hx([10607,'action',key,cycle,j]))
        slots.append(key+'_'+str(positions[loc]))
        used[key]+=1
    batches=[]
    for epoch in range(2):
        permutation=sorted(range(len(games)),key=lambda j:hx([data.SEED,'order',i,epoch,j]))
        stream=[slots[j]for j in permutation]
        batches.extend(stream[j:j+8]for j in range(0,len(stream),8))
    ref,fee=data.schedule(stages,i)
    if factor==1:assert ref==[[k.split('_')[0]for k in b]for b in batches]
    else:
        assert factor==4
        base,_=expanded(stages,i,1)
        k=report['fresh']
        assert base==games[:k//factor]+games[k:k+report['old']//factor]
    assert len(batches)==32*factor and all(len(b)==8 for b in batches)
    return batches,dict(**report,games=len(set(games)),commands=len(set(slots)),slots=len(slots),lottery=hx(ref))
def table(tr,m,v):
    lookup,materials=archives()
    stages=data.training(materials,m,'T'if v=='T'else 'D')
    x=[z for batch in stages for z in batch]
    assert set(r['key']for r in x)==set(lookup)
    texts=(z for item in x for z in rows(tr,lookup[item['key']],item['q']))
    import itertools
    data_={}
    while (part:=list(itertools.islice(texts,256))):
        for record in tokenize(tr,part):
            k,p,q=record
            assert k not in data_ and len(p)<3400 and 0<len(q)<=24
            data_[k]=record
    sizes={k:len(u['steps'])for k,u in lookup.items()}
    used=collections.Counter();schedule=[];stats=[]
    for i in range(7):
        bs,rep=order(stages,i,CHOICES[v],sizes,used)
        selected=[data_[k]for b in bs for k in b]
        charge=collections.Counter()
        for batch in bs:charge.update(t.batchcost([data_[k]for k in batch]))
        stats.append(dict(**rep,steps=len(bs),order=hx(bs),inputs=sum(len(x)for j,x,y in selected),outputs=sum(len(y)for j,x,y in selected),
             padded=charge['padded'],visible=len(set(row['key']for earlier in stages[:i+1]for row in earlier))))
        schedule.append(bs)
    allsteps=[k for step in schedule for b in step for k in b]
    assert set(used)==set(lookup)
    record=dict(v=v,stages=stats,code=hx(data_),source=hx(stages),games=len(lookup),positions=len(data_),selected=len(set(allsteps)),
                charged=len(allsteps),maxinput=max(len(x)for j,x,y in data_.values()),maxoutput=max(len(y)for j,x,y in data_.values()))
    return data_,schedule,record
def run(m):
    tic=time.monotonic();sig=pins(m)
    tr=panel.FixedSize(t.tokenizer(m))
    reports={}
    for v in CHOICES:
        if v=='R':
            assert reports['D']['games']==reports['T']['games']
        x,bs,z=table(tr,m,v)
        reports[v]=z
        if v=='T':assert [s['order']for s in z['stages']]==[s['order']for s in reports['D']['stages']]
        if v=='R':assert z['code']==reports['D']['code']
        print('aligned',m,v,z['positions'],z['selected'],z['charged'],round(time.monotonic()-tic,2),flush=True)
        del x
    tr.check()
    assert sig==pins(m)
    print('verified',put(OUT/m/'audit.json',dict(job=os.environ['SLURM_JOB_ID'],model=m,pins=sig,method=reports,seconds=time.monotonic()-tic)))
def approved(tr,m,v):
    source=OUT/m/'audit.json';z=load(source)
    assert z['pins']==pins(m)and z['model']==m
    x,bs,doc=table(tr,m,v)
    assert doc==z['method'][v]
    return x,bs,doc,sha(source)
if __name__=='__main__':
    os.umask(0o077)
    for m in sys.argv[1:]:run(m)
