"""Practice copies for the household release experiment. No assessment goals or scores."""
import sqlite3,os,sys,time,collections,functools,itertools,math
import exhibit751 as ref
from exhibit751 import prev,fit,ROOT,Path,hx,sha,put,load,cold,lib,t,panel,data,cur,choose,gen,CAP
import credit773 as credit
import loss774 as loss
OUT=ROOT/'results/program/783'
DOC=ROOT/'notes/783_pre.md'
WEIGHTED='BMAUV'
ARMS=WEIGHTED+'FPD'
def config(m,s,v):
    assert v in ARMS
    a=ref.config(m,s)
    a.copy=v
    # Incoming examples are the treated part of each batch. Untreated examples use group IDs >=4.
    a.policy=v if v in WEIGHTED else 'B'
    return a
def path(m,s):return OUT/m/(s+'.json')
def pins(a):
    z=ref.pins(a);f=ref.path(a)
    assert load(f)['pins']==z
    for p in map(Path,[f,DOC,credit.__file__,loss.__file__,__file__,ref.__file__,t.__file__,loss.t.__file__]):
        z['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return z
def valid(x,b):
    norm=data.lessons.norm
    return all(y['key']!=x['key']and norm(y['q'])!=norm(x['q'])for y in b)
def move(batch,block,candidates,i,j):
    assert len(batch)==8
    key=lambda u:tuple(z['key']for z in candidates[u])
    scores=[]
    for k in batch:
        scores.append([(10*int(key(k)!=key(z))+int(k!=z)) if valid(block[k],candidates[z])else -900 for z in batch])
    assert all(scores[h][h]==0 for h in range(8))
    order=sorted(range(8),key=lambda x:hx(['house783',i,j,x]))
    @functools.lru_cache(None)
    def match(mask):
        pos=mask.bit_count()
        if pos==8:return 0,()
        value=-10000;path=()
        for a in order:
            if mask&(1<<a)or scores[pos][a]<0:continue
            suffix,tail=match(mask|(1<<a))
            if suffix+scores[pos][a]>value:
                value=suffix+scores[pos][a];path=(a,)+tail
        return value,path
    v,p=match(0);match.cache_clear()
    assert v>=0 and sorted(p)==list(range(8))
    result=[batch[j]for j in p]
    assert sorted(result)==sorted(batch)
    return result
@functools.lru_cache(None)
def base(s,i):
    assert 1<=i<=5
    choice=fit.config('olmo7',s,'VX')
    chosen,n=fit.allocation(choice,i)
    assert len(chosen)==128 and n==64 and choice.batch==8
    second={g['case']:g['second']for j in range(i+1)for g in fit.released(s,j)}
    bank,archive,new=fit.state(s,i)
    xs=[dict(x,q=second[x['key']])if b else x for x,b in chosen]
    assert all((x['at']==i)==(j>=64) for j,x in enumerate(xs))
    near=[]
    for x in xs:
        rank=choose.rank(x,[z for z in archive if valid(x,[z])],'L')
        assert len(rank)==3 and valid(x,rank)
        near.append(rank)
    rounds=[]
    for epoch in range(2):
        order=sorted(range(128),key=lambda j:hx([fit.SEED,'shuffle',i,epoch,j]))
        for start in range(0,len(order),8):
            batch=order[start:start+8]
            rounds.append((batch,move(batch,xs,near,i,len(rounds)),epoch))
    return xs,near,bank,rounds
def construct(s,i,v):
    xs,near,bank,rounds=base(s,i)
    ops=collections.Counter();steps=[];text={};marks={};reading=[];plan=[]
    for batch,p,epoch in rounds:
        sources=p if v=='P'else batch
        full=v in 'FP'or (v in WEIGHTED and epoch==1)
        step=[];row=[]
        for k,z in zip(batch,sources,strict=True):
            x=xs[k];demo=near[z]if full else []
            assert valid(x,demo)
            others=[y['key']for y in demo]
            name=hx([k,others])
            sample=(name,cold.message(x,bank,demo),x['call'])
            assert text.setdefault(name,sample)==sample
            assert marks.setdefault(name,(k,full))==(k,full)
            step.append(name);row.append(others)
            lab='incoming'if x['at']==i else'earlier'
            ops[lab+'_slots']+=1
            if full:
                ops[lab+'_reads']+=1
                ops[lab+'_change']+=int(others!=[y['key']for y in near[k]])
                ops[lab+'_copy']+=int(any(x['call']==y['call']for y in demo))
                for j,label in enumerate(('routine','item','destination')):
                    ops[lab+'_'+label]+=int(any(x['call'].split(' | ')[j]==y['call'].split(' | ')[j]for y in demo))
        steps.append(step);reading.append(sorted(row))
        plan.append([(k,xs[k]['key'],xs[k]['q'],xs[k]['call'])for k in batch])
    assert len(steps)==32 and ops['incoming_slots']==ops['earlier_slots']==128
    return text,steps,marks,hx(reading),hx(plan),dict(ops)
def prepare(tr,a,i):
    s=a.order;v=a.copy
    xs,near,bank,rounds=base(s,i)
    text,steps,marks,reading,plan,ops=construct(s,i,v)
    table=cold.encoded(tr,text.values())
    labels=sorted(bank)
    pref=dict(zip(labels,tr(labels,add_special_tokens=False).input_ids,strict=True))
    info={};exposures=collections.Counter(itertools.chain.from_iterable(steps))
    used=collections.defaultdict(dict)
    for k,(j,full)in marks.items():
        x=xs[j];y=table[k][2];prefix=pref[ref.label(x)]
        assert y[:len(prefix)]==prefix and 0<len(prefix)<len(y)and y[-1]==tr.eos_token_id
        w=credit.plan(x['key'],len(prefix),len(y),x['at']!=i,full,a.policy)
        assert len(w)==len(y)and math.isclose(sum(w),len(w))
        g=4*int(x['at']!=i)+2*int(full)
        info[k]=(w,[g+int(j>=len(prefix))for j in range(len(y))])
        if v in WEIGHTED:
            assert exposures[k]==1 and full not in used[j]
            used[j][full]=w
    if v in WEIGHTED:
        assert len(used)==128
        for p in used.values():
            assert set(p)=={True,False}
            assert all(math.isclose(u+v,2.)for u,v in zip(p[False],p[True],strict=True))
    sums=loss.classify(*loss.weights(info,list(itertools.chain.from_iterable(steps))))
    batch=[t.batchcost([table[k]for k in step])for step in steps]
    totals=collections.Counter()
    for z in batch:totals.update(z)
    assert totals['n']==256 and sum(sums['size'])==totals['out']and math.isclose(sum(sums['mass']),totals['out'])
    budget=dict(copy=v,release=i+1,inputs=totals['inp'],outputs=totals['out'],padded=totals['padded'],steps=len(steps),
        plan=plan,reading=reading,exposure=ops,features=hx(table),labels=hx([[table[k][2]for k in step]for step in steps]),
        tokens=[q['inp']for q in batch],supervision=hx(info),mass=sums['mass'],size=sums['size'],n_zero=sums['zero'])
    return table,steps,budget,info
def validate(m):
    tr=panel.FixedSize(t.tokenizer(m));tic=time.monotonic()
    evidence=[]
    for s in '123':
        a=config(m,s,'B');sig=pins(a);models,meta=prev.source(a)
        proof=load(ref.path(a));out={k:[]for k in ARMS}
        for i in range(1,6):
            rows,st,fee=fit.prepare(tr,a,i)
            assert proof['bills']['VX'][i]==fee==meta['charges']['VX'+str(i)]['budget']
            reference=[[rows[k][1:]for k in b]for b in st]
            costs={};mask={}
            for v in ARMS:
                table,steps,z,info=prepare(tr,config(m,s,v),i)
                costs[v]=z
                if v in WEIGHTED:
                    assert reference==[[table[k][1:]for k in b]for b in steps]
                    mask[v]=info
                    assert all(fee[k]==z[k]for k in ('inputs','outputs','steps','padded'))
                assert all(costs['B'][k]==z[k]for k in ('labels','plan','outputs'))
                out[v].append(z)
            for k in mask['B']:
                for x,y in (('M','A'),('U','V')):
                    assert all(abs(p+q-2)<1e-9 for p,q in zip(mask[x][k][0],mask[y][k][0],strict=True))
                for x,y in (('M','U'),('A','V')):
                    assert sorted(mask[x][k][0])==sorted(mask[y][k][0])
            for name in ('reading','tokens'):
                assert costs['F'][name]==costs['P'][name],(m,s,i,name)
            print('matched',m,s,i,costs['B']['inputs'],costs['M']['n_zero'],costs['P']['exposure'].get('incoming_change',0),
                  costs['P']['exposure'].get('earlier_change',0),round(time.monotonic()-tic,2),flush=True)
        assert pins(a)==sig
        evidence.append((path(m,s),dict(pins=sig,model=m,order=s,history=meta,budgets=out,job=os.environ['SLURM_JOB_ID'])))
    tr.check()
    for p,z in evidence:
        assert not p.exists()
        print('verified',put(p,z))
if __name__=='__main__':os.umask(0o077);validate(*sys.argv[1:])

