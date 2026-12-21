"""406. Compare two libraries with the same ranking of historical witnesses. No new task labels."""
from control401 import init as base,read,write,sha,ROOT,index,options,render,parse,BASE,SETS,execute,partition,hand,feat,np,sys,time
from mine406 import known,D
from types import SimpleNamespace as NS
import collections,math,itertools
LABELS=('induced','manual','frequency','simple')
SCORES=('prefix','hand')
def init(s,v,k):
    a=base(s,v,k)
    a.dest=a.d/'support406'
    p=known()
    assert read(D/'verified.json')['bank']==sha(D/'bank.json')
    a.h=NS(w=a.w,body=a.body,bank=p['rules'],orig=a.orig,vh=a.vh)
    a.p.update({p.name:sha(p)for p in [D/'verified.json',ROOT/'src'/'propose406.py',ROOT/'notes'/'406_support_pre.md']})
    return a
def ordered(a):
    start=time.monotonic();idx=index(a);fixed=index(a.h)
    allp={};subset={};stats=collections.Counter()
    for l,u in enumerate(a.dev):
        parents=[a.body[k][u]['sql']for k in BASE]
        X=[parse(q)if a.orig['obs'][u]['meta'][j][0]=='ok'else None for j,q in zip(a.vh,parents)]
        candidates=[set(hand(x))for x in X]
        table=set().union(*candidates)
        actual=options(a,u,idx)
        assert [z['sql']for z in actual[:4]]==[a.body[k][u]['sql']for k in SETS['edits'][3:]if a.body[k][u]['sql']]
        manual=[z for z in options(a.h,u,fixed)if z['sql']in table]
        # Break exact ties by SQL to remove the remaining dependence on the nearest witness.
        def freq(z):
            mass=.065*math.log1p(z['dbs'])+.04*math.log(z['count'])
            return (-round(mass,9),z['sql'])
        groups=[actual,manual,sorted(actual,key=freq),sorted(manual,key=freq)]
        stats['possible']+=len(actual);stats['hand']+=len(table)
        stats['common']+=sum(x['sql']in table for x in actual)
        stats['manual_matched']+=len(manual)
        allp[u]={lab:[y['sql']for y in g[:4]]for lab,g in zip(LABELS,groups)}
        subset[u]=[q in table for q in allp[u]['induced']]
        if l%400==0:print('propose',a.s,a.variant,a.k,l,dict(stats),round(time.monotonic()-start,1),flush=True)
    return allp,subset,dict(stats)
def offer(a,picks):
    docs={k:{u:a.body[k][u]['sql']for u in a.dev}for k in BASE}
    for key,j in itertools.product(LABELS,range(4)):
        docs[key+str(j)]={u:picks[u][key][j]if len(picks[u][key])>j else None for u in a.dev}
    rec,n=execute(dict(a.w,dev=a.dev),docs)
    perf={};truth={}
    for u in a.dev:
        m,g=zip(*(rec[u][k]for k in docs))
        assert all(list(m[j])==a.public['obs'][u]['meta'][i]for j,i in enumerate(a.orig_idx))
        perf[u]=dict(eq=partition(g),meta=[list(t)for t in m])
        truth[u]=list(g)
    return docs,dict(keys=list(docs),tasks=perf,calls=n),truth
def use(a,q,perf):
    keys=list(q)
    live=list(itertools.product(LABELS,SCORES,(1,4)))
    policies={f'{lab}_{sc}_{n}':[]for lab,sc,n in live}
    for i,u in enumerate(a.dev):
        t=perf['tasks'][u]
        m=t['meta'];g=t['eq'][1];base=g[:3]
        x=a.result['base']['action'][a.n+i]
        score=np.full((len(keys),2),-np.inf)
        for j,k in enumerate(keys):
            if g[j]>=0:score[j]=a.weights@feat(a.w['work'][u]['q'],[q[k][u],m[j]])
        ref=score[:3].max(0)
        for label,sc,b in live:
            tag=f'{label}_{sc}_{b}';l=SCORES.index(sc)
            I=[keys.index(label+str(t))for t in range(b)]
            J=[j for j in I if g[j]>=0 and g[j]not in base]
            chosen=x
            if J:
                k=max(J,key=lambda j:score[j,l])
                if score[k,l]>ref[l]+a.cut+1.e-8:chosen=k
            policies[tag].append(dict(send=chosen,pool=I,extra=sum(q[keys[j]][u]is not None for j in I)))
    return policies
def design(a):
    order,cover,stats=ordered(a)
    q,p,f=offer(a,order)
    actions=use(a,q,p)
    old=read(a.d/'control401'/'public.json')
    assert read(a.d/'control401'/'complete.json')['docs']==sha(a.d/'control401'/'public.json')
    for sc,b in itertools.product(SCORES,(1,4)):
        assert actions[f'induced_{sc}_{b}']==old['choices'][f'prior_{sc}_{b}']
    return dict(orders=order,cover=cover,stats=stats,obs=p,choices=actions),f
def run(s,v,k):
    a=init(s,v,k);d=a.dest;d.mkdir(exist_ok=True)
    assert not(d/'complete.json').exists()
    start=time.monotonic()
    log,F=design(a)
    print('frozen',s,v,k,write(d/'complete.json',dict(inputs=a.p,docs=write(d/'public.json',log),
          comparison=write(d/'signatures.json',F),elapsed=time.monotonic()-start)),flush=True)
if __name__=='__main__':run(*sys.argv[1:])

