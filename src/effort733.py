"""Cross storage and draw counts on the frozen eight-stage SGD adaptation."""
import sqlite3,sys,os,math,collections,functools
import api689 as v
from api689 import ROOT,Path,gen,load,put,sha,hx,t,panel,state,hash_order,render,questions,tokenize,canonical,SEED,CAP
OUT=ROOT/'results/program/733'
DOC=ROOT/'notes/733_pre.md'
ARMS=('AW','MW','NW','AH','MH','NH','NF')
def config(m,o,policy):
    assert policy in ARMS
    a=v.config(m,o,policy[0])
    a.policy=policy;a.sample=policy[-1]
    return a
def pins(m):
    p=v.pins(m)
    for f in (Path(__file__),DOC):p['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return p
@functools.lru_cache(None)
def wide(o,i):
    assert 0<=i<8
    return sum([hash_order(state(o,k)[2],'fifty')[:50]for k in range(i+1)],[])
def buffer(a,i):return wide(a.order,i)if a.sample in ('F','W')else state(a.order,i)[3]
def choose(a,i):
    o=a.order;new=state(o,i)[2]
    if not i:return new,0
    mem=buffer(a,i-1)
    if a.sample=='F':past=mem
    else:
        count=len(new)if a.sample=='W'else sum(min(50,len(state(o,j)[2]))for j in range(i))
        past=[x for d in range(math.ceil(count/len(mem)))for x in hash_order(mem,'replay',i,d)][:count]
    assert all(x['at']<i for x in past)
    assert len({x['key']for x in past})==min(len(mem),len(past))
    return past+new,len(past)

def practice(tr,a,i):
    bank,seen,arrivals,mem=state(a.order,i)
    sel,old=choose(a,i)
    mem=buffer(a,i)
    table={};shown={};plan=[]
    for x in sel:
        k=x['key']
        if k not in table:
            msg,shown[k]=render(a,i,x,True)
            table[k]=(k,msg,canonical(x))
    text={}
    for r in tokenize(tr,list(table.values())):
        k,q,ans=r;assert k not in text and 0<len(q)<=3400 and 0<len(ans)<=CAP
        text[k]=r
    for epoch in range(a.passes):
        keys=[sel[j]['key']for j in sorted(range(len(sel)),key=lambda j:hx([SEED,'schedule',epoch,i,j]))]
        plan.extend([keys[t0:t0+a.batch]for t0 in range(0,len(keys),a.batch)])
    fee=collections.Counter()
    for group in plan:fee.update(t.batchcost([text[k]for k in group]))
    assert fee['n']==len(sel)*a.passes
    records=dict(stage=i+1,policy=a.policy,admitted=len(arrivals),seen=len(seen),slots=len(sel),old=old,distinct=len(table),
         declarations=len(bank),buffer=len(mem),steps=len(plan),schedule=hx(plan),targets=hx({k:r[2]for k,r in text.items()}),
         prompts=hx(table),tokens=hx(text),shown=hx(shown),registry=hx(bank),archive=hx(mem),prior=sum(x['at']<i for x in sel),
         inputs=fee['inp'],outputs=fee['out'],padded=fee['padded'],maxout=max(len(r[2])for r in text.values()),
         maxin=max(len(r[1])for r in text.values()))
    return text,plan,records
def run(m,orders):
    assert orders=='12345'
    tr=panel.FixedSize(t.tokenizer(m))
    sig=pins(m);mat={};pairs={}
    for o in orders:
        for i in range(8):
            for cell in ARMS:
                a=config(m,o,cell);text,plan,bill=practice(tr,a,i);high=a.sample in ('F','H')
                ref=v.config(m,o,'MF'if high else'M')
                q,k=choose(a,i);base,k0=v.choose(ref,i)
                assert k==k0 and q[k:]==base[k0:]
                assert bill['steps']==2*math.ceil(len(base)/8) and len(plan)==bill['steps']
                slots=[[int(j>=k)for j in sorted(range(len(q)),key=lambda j:hx([SEED,'schedule',epoch,i,j]))]for epoch in range(2)]
                assert sum(slots,[])==[int(text[key][0]in set(x['key']for x in base[k:]))for group in plan for key in group]
                if a.sample=='H':
                    baseline,count=v.choose(v.config(m,o,'M'),i)
                    assert q[:min(k,count)]==baseline[:min(k,count)]
                if a.sample=='F':assert q==base
                if i:
                    mem=buffer(a,i-1);assert set(x['key']for x in q[:k])<=set(x['key']for x in mem)
                same={f:bill[f]for f in ('archive','steps','old','distinct','schedule','targets','outputs','registry')}
                assert pairs.setdefault((o,i,a.sample),same)==same
                assert bill['maxin']+bill['maxout']<3950
                mat.setdefault(o+cell,[]).append(bill)
        print(m,o,len(mat),len(pairs),flush=True)
    tr.check()
    assert sig==pins(m)
    print('verified',put(OUT/(m+'.json'),dict(sig=sig,mat=mat,job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
