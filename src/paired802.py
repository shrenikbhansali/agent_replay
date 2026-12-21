"""Both contexts of every slot contribute to one weight update at the same learning rate."""
import sqlite3,os,time,sys,itertools,collections,math
import house783 as original
from house783 import ROOT,Path,hx,sha,load,put,ref,fit,prev,t,panel,lib,choose,gen,CAP,cur,credit,loss
from schoollm import adjust
DOC=ROOT/'notes/802_pre.md'
OUT=ROOT/'results/program/802'
ARMS='BMAUV'
def config(m,s,v):
    assert len(v)==1 and v in ARMS
    return original.config(m,s,v)
def path(m,s):return OUT/m/(s+'.json')
def pins(a):
    sig=original.pins(a)
    f=original.path(a.m,a.order)
    assert load(f)['pins']==sig
    for item in (f,DOC,Path(__file__),Path(original.__file__)):
        sig['files'][str(item.resolve().relative_to(ROOT))]=sha(item)
    return sig
def schedule(s,i):
    xs,near,bank,rounds=original.base(s,i)
    out=[]
    for batch,_,epoch in rounds:
        if epoch:continue
        for j in [0,4]:
            paired=[]
            for z,k in enumerate(batch[j:j+4]):
                x=hx([k,[]]);y=hx([k,[u['key']for u in near[k]]])
                paired.append((k,x,y,z%2))
            out.append(paired)
    assert len(out)==32 and sorted(k for b in out for k,x,y,w in b)==list(range(128))
    return out
def prepare(tr,a,i):
    table,previous,fee,info=original.prepare(tr,a,i)
    assert fee==load(original.path(a.m,a.order))['budgets'][a.copy][i-1]
    pairs=schedule(a.order,i)
    steps=[];summary=collections.Counter();numbers=[];checks=[]
    for j,batch in enumerate(pairs):
        keys=[q for k,d,r,b in batch for q in ((r,d)if b else(d,r))]
        assert len(set(keys))==len(keys)==8 and sum(b for k,d,r,b in batch)==2
        lr=adjust(j,len(pairs),a.lr)
        costs=t.batchcost([table[k]for k in keys]);summary.update(costs);numbers.append(costs['inp'])
        synthetic=prediction=0.
        T=costs['out']
        for k,d,r,flip in batch:
            x,y=table[d][2],table[r][2]
            assert x==y and table[d][1]!=table[r][1]
            wd,gd=info[d];wr,gr=info[r]
            assert all(q+2==z for q,z in zip(gd,gr,strict=True))
            assert all(math.isclose(u+v,2)and math.isclose((u+v)*lr/T,2*lr/T)
                       for u,v in zip(wd,wr,strict=True))
            assert math.isclose(sum(wd),len(x)) and math.isclose(sum(wr),len(y))
            # Deterministic unequal test losses allow checking the sign and both denominators.
            ld=[1.+(k+3*h)%7 for h in range(len(x))]
            lq=[1.+(2*k+4*h)%13 for h in range(len(y))]
            synthetic+=sum((v-1.)*p+(w-1.)*q for v,w,p,q in zip(wd,wr,ld,lq,strict=True))/T
            assert all((label>=4)==(k<64)for label in gd)
            m=sum(u%2==0 for u in gd);n=len(x)
            assert 0<m<n
            if k<64 or a.copy=='B':
                assert all(v==1. for v in wd+wr)
                continue
            sel=set(range(m))
            if a.copy in 'UV':
                sel={h for h,v in enumerate(wd)if (v>1 if a.copy=='U'else v<1)}
            assert len(sel)==m
            def gap(ix):
                return sum(ld[h]-lq[h]for h in ix)/len(ix)
            coefficient=1 if a.copy in 'MU' else -1
            prediction+=coefficient*min(m,n-m)*(gap(sel)-gap(set(range(n))-sel))/T
        assert abs(synthetic-prediction)<1e-10
        checks.append([T,lr,round(synthetic,10),round(prediction,10)])
        steps.append(keys)
    assert sorted(itertools.chain.from_iterable(steps))==sorted(table)==sorted(itertools.chain.from_iterable(previous))
    assert summary['n']==256 and fee['inputs']==summary['inp']and fee['outputs']==summary['out']
    updated=dict(fee,original_padded=fee['padded'],padded=summary['padded'],original_plan=fee['plan'],
                 original_labels=fee['labels'],plan=hx(pairs),tokens=numbers,order=hx(steps),checks=checks,
                 labels=hx([[table[k][2]for k in batch]for batch in steps]))
    return table,steps,updated,info
def validate(m):
    tr=panel.FixedSize(t.tokenizer(m));records=[]
    for s in '123':
        tic=time.monotonic();aa=config(m,s,'B');sig=pins(aa);_,hist=prev.source(aa)
        ref0=load(original.path(m,s));assert hist==ref0['history']
        report={v:[]for v in ARMS}
        for i in range(1,6):
            masks={}
            for a in ARMS:
                rows,batches,fee,mask=prepare(tr,config(m,s,a),i)
                report[a].append(fee);masks[a]=mask;first=report['B'][-1]
                assert all(fee[h]==first[h]for h in ('plan','labels','features','order','tokens','inputs','outputs','padded','size','steps','exposure'))
                assert [x[:2]for x in fee['checks']]==[x[:2]for x in first['checks']]
                assert [round(z,8)for z in fee['mass']]==[round(z,8)for z in ref0['budgets'][a][i-1]['mass']]
            for k in masks['B']:
                for a,b in ('MA','UV'):
                    assert all(abs(x+y-2)<1e-10 for x,y in zip(masks[a][k][0],masks[b][k][0],strict=True))
                for a,b in ('MU','AV'):
                    assert sorted(masks[a][k][0])==sorted(masks[b][k][0])
            print('paired',m,s,i,fee['inputs'],fee['original_padded'],fee['padded'],round(time.monotonic()-tic,2),flush=True)
        assert pins(aa)==sig
        records.append((path(m,s),dict(pins=sig,model=m,order=s,budgets=report,history=hist,job=os.environ['SLURM_JOB_ID'])))
    tr.check()
    for p,v in records:print(put(p,v))
if __name__=='__main__':
    os.umask(0o077)
    for name in sys.argv[1:]:validate(name)
