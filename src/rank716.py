"""Compare neutral and directed auxiliary losses under identical live rosters."""
import sqlite3,sys,os,collections,functools,itertools,math
import rank705 as base
import rect715 as agent
from rank705 import DS,PLAN,release,ROOT,Path,hx,put,sha,load,write,prot,np,KS,rank,fusion,simple,panels,members,measures
OUT=ROOT/'results/program/716'
DOC=ROOT/'notes/714_pre.md'
def observe(b,arms):
    answers,refs,fees=base.observe(b,'MC')
    controls={(x['domain'],x['fold'],x['stage']):x for x in fees if x['policy']=='C'}
    for c in arms:
        assert c in agent.aux.STYLES
        points,h,z=agent.access(agent.config('olmo'+b,c,'01234567'))
        refs[c]=h
        for x in z['ledger']:
            key=x['d'],x['fold'],x['stage']
            row=dict(b=b,policy=c,domain=x['d'],fold=x['fold'],stage=x['stage'],learn=x['learn_s'],time=x['total_s'],
                             **x['fee'],**{'read_'+f:v for f,v in x['read'].items()})
            assert set(row)==set(controls[key])and all(v==controls[key][k]for k,v in row.items()if k not in ('time','learn','policy'))
            assert len(points[x['key']])==x['read']['n']
            assert set(points[x['key']])==set(answers['C',key])
            fees.append(row);answers[c,key]=points[x['key']]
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
                    if 'J'in arms and 'K'in arms:orders['both']=fusion(orders['J'],orders['K'])
                    for policy,order in orders.items():
                        vals=measures(order,menu,label,born,i)
                        rows.append(dict(b=b,domain=d,fold=f,stage=s,last=last,arrival=i,key=key,policy=policy,
                                    width=len(menu),relevant=len(label),archive=len(memory),
                                    ranking=''if order is None else ' '.join(map(str,[menu.index(t)for t in order])),**vals))
    return rows
def contrasts(cells):
    pairs=[('J','M'),('K','C'),('K','J'),('C','M'),('both','J'),('both','K')]
    for x in 'DRUVW':
        pairs.extend((x,y)for y in ['J','K','M','C','both'])
        if x!='D':pairs.append(('D',x))
    for x in cells:
        pairs.extend([(x+'+mem',x),(x,x+'+then'),(x,'names'),(x,'neighbors')])
    return pairs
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
    base.test()
    assert b in ('1','7')and all(v in agent.aux.STYLES for v in arms)and len(set(arms))==len(arms)
    scores,refs,fees=observe(b,arms)
    rows=case_table(b,'MC'+arms,scores)
    estimates,effects,detail=analyze(b,'MC'+arms,rows)
    dest=OUT/b/(arms or 'baseline');dest.mkdir(parents=True,exist_ok=False)
    tables=dict(cases=rows,means=estimates,effects=effects,domains=detail)
    if fees:tables['fees']=fees
    z={k:write(dest/(k+'.csv'),v)for k,v in tables.items()}
    print('verified',put(dest/'verified.json',dict(job=os.environ['SLURM_JOB_ID'],refs=refs,files=z,enrollment=sha(release.LOCK),
        source={k.name:sha(k)for k in [DOC,Path(__file__),Path(agent.__file__),Path(prot.__file__),Path(release.__file__),Path(base.__file__),Path(agent.aux.__file__)]})))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])


