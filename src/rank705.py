"""ToolRet-style set retrieval on each cumulative EvoHarnessBench adaptation cohort."""
import sqlite3,sys,os,collections,re,math,itertools,functools
import evolve704 as agent
from evolve704 import prot,release,ROOT,Path,DS,PLAN,hx,put,sha,load
from catalogue699 import write
import numpy as np
OUT=ROOT/'results/program/705'
DOC=ROOT/'notes/705_pre.md'
KS=(5,10,16)
NAMES='names frequency neighbors fusion random'.split()
def tokens(x):return re.findall('[a-z0-9]+',re.sub('([a-z0-9])([A-Z])',r'\1 \2',x).lower())
def sim(q,x):
    a,b=set(tokens(q)),set(tokens(x))
    return len(a&b)/math.sqrt(max(1,len(a)*len(b)))
def names(q,menu):
    words=set(tokens(q))
    docs=[collections.Counter(tokens(t))for t in menu]
    df=collections.Counter(t for row in docs for t in row)
    n=len(menu);avg=sum(sum(doc.values())for doc in docs)/n
    out={}
    for t,doc in zip(menu,docs,strict=True):
        base=1.2*(.25+.75*sum(doc.values())/avg)
        out[t]=math.fsum(math.log(1+(n-df[w]+.5)/(df[w]+.5))*doc[w]*2.2/(doc[w]+base) for w in sorted(set(doc)&words))
    return out
def rank(score,*tied):
    return sorted(score,key=lambda k:tuple(-s[k]for s in [score,*tied])+(hx([10705,k]),))
def fusion(a,b):
    assert set(a)==set(b)
    x={k:1/(60+j)for j,k in enumerate(a,1)}
    return rank({k:x[k]+1/(60+j)for j,k in enumerate(b,1)})
def simple(q,menu,archive):
    relevance=names(q,menu)
    best=sorted(((sim(q,z['q']),z)for z in archive),key=lambda x:(-x[0],x[1]['key']))[:3]
    count=collections.Counter(k for z in archive for k in z['target'])
    near={t:sum(s for s,z in best if t in z['target'])for t in menu}
    a=rank(relevance);b=rank(near,relevance)
    return dict(names=a,neighbors=b,frequency=rank({t:count[t]for t in menu},relevance),fusion=fusion(a,b),random=None)
@functools.lru_cache(None)
def members(d,f):
    birth={};truth={};holdout={}
    for i in range(1,len(PLAN[d][0])+1):
        for t in release.get(d,f,i,'menu'):birth.setdefault(t,i)
        for k,names0 in release.get(d,f,i,'truth').items():
            assert k not in truth and max(birth[t]for t in names0)==i
            assert i==1 or min(birth[t]for t in names0)<i
            truth[k]=frozenset(names0);holdout[k]=i
    return birth,truth,holdout
@functools.lru_cache(None)
def ideal(r):return sum(1/math.log2(j+2)for j in range(r))
def measures(order,menu,gold,birth,at):
    n=len(menu);r=len(gold)
    assert 0<r<n and gold<=set(menu)
    if order is not None:assert len(order)==n and set(order)==set(menu)
    earlier={t for t in gold if birth[t]<at}
    incoming=gold-earlier
    assert incoming and (at==1 or earlier)
    later={t for t in menu if birth[t]>at}
    out={}
    for cutoff in KS:
        k=min(cutoff,n)
        if order is None:
            recall=k/n;full=math.comb(k,r)/math.comb(n,r)if k>=r else 0
            nDCG=r/n*ideal(k)/ideal(min(r,k));intrusion=len(later)/n
            new=recall;old=recall if earlier else 0.
        else:
            top=set(order[:k])
            recall=len(top&gold)/r;full=float(gold<=top)
            nDCG=sum(1/math.log2(j+2)for j,t in enumerate(order[:k])if t in gold)/ideal(min(r,k))
            intrusion=len(top&later)/k
            new=len(top&incoming)/len(incoming)
            old=len(top&earlier)/len(earlier)if earlier else 0.
        out.update({m+str(cutoff):float(y)for m,y in dict(recall=recall,complete=full,ndcg=nDCG,
                 intrusion=intrusion,new=new,old=old,possible=float(k>=r)).items()})
    assert all(0<=v<=1+1e-7 for v in out.values())
    return out
def test():
    assert tokens('list_API_Name findHotel')==['list','api','name','find','hotel']
    m=list('abcdef');g=set('bc');birth=dict(a=1,b=1,c=2,d=2,e=3,f=3)
    val=[measures(z,m,g,birth,2) for z in itertools.permutations(m)]
    for k,v in measures(None,m,g,birth,2).items():assert abs(sum(u[k]for u in val)/len(val)-v)<1e-10
    z=measures(list('adefbc'),m,g,birth,2)
    assert z['recall5']==.5 and z['old5']==1 and z['new5']==0 and z['complete5']==0 and z['intrusion5']==.4
def observe(b,arms):
    refs={};answers={};fees=[];pairs={}
    for c in arms:
        a=agent.config('olmo'+b,c,'01234567')
        points,receipt,z=agent.access(a)
        refs[c]=receipt
        for x in z['ledger']:
            key=x['d'],x['fold'],x['stage']
            fees.append(dict(b=b,policy=c,domain=x['d'],fold=x['fold'],stage=x['stage'],learn=x['learn_s'],time=x['total_s'],
                             **x['fee'],**{'read_'+f:v for f,v in x['read'].items()}))
            assert len(points[x['key']])==x['read']['n']
            if c in 'AMNCG':
                for f in ('steps','positions','replay','placement','history'):
                    assert pairs.setdefault((key,f),x['fee'][f])==x['fee'][f]
            if c in 'AMNCG':
                tag='old'if c in 'AMN'else 'cur'
                assert pairs.setdefault((key,tag),x['fee']['pairs'])==x['fee']['pairs']
            mode='available'if c not in 'NGZ'else 'alone'
            assert pairs.setdefault((key,mode),x['read']['code'])==x['read']['code']
            answers[c,key]=points[x['key']]
    return answers,refs,fees
def case_table(b,arms,answers):
    rows=[]
    for d in DS:
        last=len(PLAN[d][0])
        for f in (0,1):
            born,truth,age=members(d,f)
            for s in range(1,last+1):
                menu=release.get(d,f,s,'menu')
                memory=prot.memory(d,f,s)
                for z in prot.cohort(d,f,s):
                    key=z['key'];i=age[key]
                    assert i==z['stage']<=s
                    assert all(k['key']!=key and k['stage']<=s for k in memory)
                    label=truth[key]
                    orders=simple(z['q'],menu,memory)
                    for c in arms:
                        res=answers[c,(d,f,s)][key]
                        def sort(v):return rank(dict(zip(menu,res[v],strict=True)))
                        orders[c]=sort('current')
                        orders[c+'+mem']=fusion(orders[c],orders['neighbors'])
                        if s==last and i<s:orders[c+'+then']=sort('original')
                    for policy,order in orders.items():
                        vals=measures(order,menu,label,born,i)
                        rows.append(dict(b=b,domain=d,fold=f,stage=s,last=last,arrival=i,key=key,policy=policy,
                                    width=len(menu),relevant=len(label),archive=len(memory),
                                    ranking=''if order is None else ' '.join(map(str,[menu.index(t)for t in order])),**vals))
    return rows
def panels(r):
    yield 'cumulative'
    t=r['stage'];i=r['arrival']
    if t==i:
        yield 'arrival'
        if i>1:yield 'arrive_later'
    if t>i:yield 'earlier'
    if t==r['last']:
        yield 'end'
        if i<t:yield 'end_previous'
        if i>1:yield 'end_later'
def contrasts(cells):
    choices=[('M','A'),('C','M'),('M','N'),('C','G'),('C','P'),('G','N'),('M','P'),('C','A'),('B','Z'),
            ('frequency','names'),('neighbors','names'),('fusion','names'),('fusion','neighbors')]
    for v in cells:
        choices.extend([(v,'B'if v not in 'NGZ' else 'Z'),(v,'names'),(v,'fusion'),(v+'+mem',v),(v+'+mem','fusion'),(v,v+'+then')])
    return [(a,b)for a,b in choices if a!=b]
def analyze(b,arms,rows):
    metrics=[k for k in rows[0]if k[-1].isdigit()]
    assert len(metrics)==len(KS)*7
    table=collections.defaultdict(dict)
    for r in rows:
        for stage in panels(r):
            if stage!='end_previous'and r['policy'].endswith('+then'):continue
            cell=(r['domain'],r['fold'],r['stage'],r['key'])
            block=table[stage].setdefault(r['policy'],{})
            assert cell not in block
            block[cell]=r
    W=np.random.default_rng(10705).multinomial(8,[1/8]*8,size=10000)/8
    J=(1-np.eye(8))/7
    estimates=[];effects=[];detail=[]
    for stage,policies in sorted(table.items()):
        cases=sorted(policies['names'])
        if stage in ('end','arrival'):assert len(cases)==194
        if stage=='cumulative':assert len(cases)==521
        if stage in ('arrive_later','end_later'):assert len(cases)==120
        take=np.array([[d==c[0]for c in cases]for d in DS],dtype=float)
        nr=take.sum(1);assert np.all(nr>0)
        take/=nr[:,None]
        fixed=dict(model=b,panel=stage,n=len(cases),requests=len({c[-1]for c in cases}),domains=8)
        cube={}
        def pack(x):
            return {k:v for k,v in zip(metrics,x,strict=True)if not k.startswith('old')or stage in ('arrive_later','end_later')}
        for v,records in sorted(policies.items()):
            assert sorted(records)==cases
            raw=np.array([[records[key][m]for m in metrics]for key in cases])
            cube[v]=take@raw
            for j,d in enumerate(DS):detail.append(dict(**fixed,policy=v,domain=d,count=int(nr[j]),**pack(cube[v][j])))
            for method,value in [('domain',cube[v].mean(0)),('request',raw.mean(0))]:
                estimates.append(dict(**fixed,policy=v,weight=method,**pack(value)))
        for a,c in contrasts(arms):
            if not {a,c}<=set(cube):continue
            diff=cube[a]-cube[c]
            lo,hi=np.quantile(W@diff,[.025,.975],axis=0);leave=J@diff
            for j,m in enumerate(metrics):
                if m not in pack(diff.mean(0)):continue
                vec=diff[:,j]
                effects.append(dict(**fixed,contrast=a+'-'+c,metric=m,delta=vec.mean(),lo=lo[j],hi=hi[j],
                            min_drop=leave[:,j].min(),max_drop=leave[:,j].max(),wins=int((vec>0).sum()),**dict(zip(DS,vec))))
    for dataset in (estimates,detail):
        for r in dataset:
            for k in metrics:r.setdefault(k,'')
    return estimates,effects,detail
def run(b,arms):
    test()
    assert b in ('1','7')and all(v in prot.CELLS for v in arms)and len(set(arms))==len(arms)
    scores,refs,fees=observe(b,arms)
    rows=case_table(b,arms,scores)
    estimates,effects,detail=analyze(b,arms,rows)
    dest=OUT/b/(arms or 'baseline');dest.mkdir(parents=True,exist_ok=False)
    tables=dict(cases=rows,means=estimates,effects=effects,domains=detail)
    if fees:tables['fees']=fees
    z={k:write(dest/(k+'.csv'),v)for k,v in tables.items()}
    print('verified',put(dest/'verified.json',dict(job=os.environ['SLURM_JOB_ID'],refs=refs,files=z,enrollment=sha(release.LOCK),
        source={k.name:sha(k)for k in [DOC,Path(__file__),Path(agent.__file__),Path(prot.__file__),Path(release.__file__)]})))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

