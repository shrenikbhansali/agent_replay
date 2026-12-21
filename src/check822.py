"""Brute force, replay-only synthetic calibration and exact policy interactions before agent grading."""
import sqlite3,csv,itertools,random,collections
import value821 as s
from value821 import exp,bank,np,SEED,N,SIZE,selection,run,config,orig,FIELDS
def brute():
    rng=random.Random(SEED)
    tests=0
    for n in range(1,9):
        reg={k:(1<<(k//4),int(k%4<2)<<(k//4))for k in range(4*n)}
        reg.update({4*n:(0,0),4*n+1:(0,0)})
        scores=np.zeros(1<<n,dtype=int);linear=np.zeros(n+1,dtype=np.int64)
        parts=collections.Counter()
        for _ in range(23):
            ids=list(reg);rng.shuffle(ids);ls=exp.walk(ids,reg,dict.fromkeys(ids,0.))
            def joint(z):return int(s.hx(z)[-1]in'39c14ae')
            for i in range(len(scores)):
                top=[k for k in ids if (i&reg[k][0])==reg[k][1]][:2]
                scores[i]+=joint(top);tests+=1
            for u in ls:
                val=joint(u['keys']);parts[u['mask'],u['value']]+=val;linear+=val*selection.moments(u,n)
        assert np.array_equal(scores,selection.expand(parts,n))
        order=np.random.default_rng(SEED).permutation(1<<n)
        decisions,aux=selection.choose(scores,order,n)
        first=int(order[0]);best=int(max(order,key=lambda b:scores[b]))
        assert best==decisions['joint']and first==decisions['first']and linear[0]==scores.sum()
        for j in range(n):
            bit=1<<j
            sums=[sum(z for k,z in enumerate(scores)if int(bool(k&bit))==v)for v in range(2)]
            assert sums[1]-sums[0]==aux[j]and aux[j]*2==linear[1+j]
            assert bool(decisions['marginal']&bit)==(sums[1]>sums[0]if sums[1]!=sums[0]else bool(first&bit))
            assert bool((decisions['one']^first)&bit)==bool(scores[first^bit]>scores[first])
    print('brute',tests,flush=True)
def archive():
    idx,z,receipt=exp.read();mem,_=bank.available()
    data={'routes':{},'proposals':{}}
    for k,x in mem.items():
        data['routes'][k]={}
        for j,u in enumerate([None]+idx[k]):
            code=k+str(j);data['routes'][k][str(j)]=code
            ok=u is not None and any(mem[h]['action']==x['action']for h in u['keys'])
            data['proposals'][code]=dict(text=orig.call(x)if ok else'wrong',stopped=True,special=False,inputs=40+j,outputs=13)
    result=selection.compile_policy(config('olmo7','X1'),data)
    for rule in s.RULES:
        target=z['rule']['positive'if rule=='always'else'tp']
        assert result['plans'][rule]['mean']*SIZE==target and result['direct']==0
    print('calibration',len(data['proposals']),flush=True)
def effect():
    mem,_=bank.available();_,bits=exp.layout(mem)
    rows=[]
    with (s.ROOT/'results/program/801/cases.csv').open()as f:
        for x in csv.DictReader(f):
            if x['checkpoint']!='4':continue
            a=x['api'];b,u=bits.get(a,(0,0));bit=b.bit_length()-1
            g='paired'if b else('incoming'if x['source']=='4'else'unpaired')
            rows.append(dict(key=x['key'],api=a,bit=bit,origin=int(x['source']),sign=(1 if u else -1)if b else 0,
               group=g,cluster=str(bit)if b else(a if g=='incoming'else'single'),novel=int(x['repeat']==x['empty']=='0')))
    _,proof,stamp=exp.read()
    n=len(rows);assert n==800
    levels={};arrays={}
    # Help during rehearsal makes a retrieval hit necessary. Otherwise direct always succeeds.
    for p in s.POLICIES:
        arrays[p]={}
        levels[p+'.direct']=np.zeros((n,len(FIELDS)))
        for r in s.RULES:
            block=arrays[p][r]=np.zeros((n,N+1,len(FIELDS)))
            for name in s.TYPES+('uniform',)+(('plan','opposite')if p in s.PAIRS else()):
                levels[p+'.'+r+'.'+name]=np.zeros((n,len(FIELDS)))
            if p not in s.PAIRS:continue
            z=s.signs(proof['named'][p])
            for i,x in enumerate(rows):
                j=x['bit']
                if j<0:continue
                helped=z[j]==x['sign']
                block[i,0,0]=.5 if helped else 1
                if helped:block[i,j+1,0]=x['sign']
                levels[p+'.'+r+'.plan'][i,0]=1
                levels[p+'.'+r+'.opposite'][i,0]=int(not helped)
    stats,terms=s.summary('dummy',rows,levels,arrays)
    focus={x['contrast']:x for x in stats['mechanism']if x['group']=='paired'and x['metric']=='joint'}
    for label,expect in [('interaction',1),('helped_gap',1),('unhelped_gap',0),('own',.5),
                          ('others',0),('alignment',.5),('first_order',.5),('remainder',0)]:
        x=focus['always.'+label+'.pooled']
        for k in ('value','lo','hi'):assert abs(x[k]-expect)<1e-9
    print('checked',n,{k:len(v)for k,v in stats.items()},flush=True)
if __name__=='__main__':brute();archive();effect()
