"""409. Hold all scores fixed and recompute deployment decisions after changing candidate availability."""
from propose406 import init,read,sha,write,ROOT,index,options,render,parse,BASE,execute,partition,np,feat,time,itertools,sys
from treeops import transform,exp
from types import SimpleNamespace as NS
from pathlib import Path
import subprocess,hashlib
LABELS=['all','without','others','single','manual']
def manual(x):
    if x is None or len(x.expressions)!=2:return None
    y,z=x.expressions;order=x.args.get('order')
    if not(x.args.get('group')and order and len(order.expressions)==1):return None
    if not (isinstance(y,exp.Column)and isinstance(z,exp.Alias)and isinstance(z.this,exp.Count)):return None
    new=x.copy();new.set('expressions',[y.copy()]);new.args['order'].expressions[0].set('this',z.this.copy())
    return render(new)
def configs(s,v,k):
    a=init(s,v,k);a.path=a.d/'drop409'
    a.p.update({p.name:sha(p)for p in [ROOT/'src'/'drop409.py',ROOT/'notes'/'409_dominant_pre.md']})
    a.p['support406']=sha(a.dest/'complete.json')
    a.sample=read(a.dest/'public.json')
    assert read(a.dest/'complete.json')['docs']==sha(a.dest/'public.json')
    assert a.bank[1]['kind']=='expressions+order'
    return a
def plans(a):
    n=len(a.bank)
    idx=index(a)
    base=list(range(n))
    comparison={'all':base,'without':[i for i in base if i!=1],
                'others':[i for i in base if not {'expressions','order'}<=set(a.bank[i]['kind'].split('+'))],
                'single':[1]}
    sub={g:NS(w=a.w,orig=a.orig,body=a.body,bank=[a.bank[j]for j in keys],vh=a.vh)for g,keys in comparison.items()}
    ans={};start=time.monotonic()
    for i,u in enumerate(a.dev):
        groups={}
        body=[a.body[k][u]['sql']for k in BASE]
        parents=[parse(q)if a.orig['obs'][u]['meta'][j][0]=='ok'else None for q,j in zip(body,a.vh)]
        exclude=set(body)|{render(x)for x in parents if x is not None}
        for name,m in sub.items():
            # Single traversal is unnecessary when none of the removed operators could apply.
            if name=='without'and not any(transform(x,a.bank[1]['op'])for x in parents):
                groups[name]=groups['all'];continue
            r=options(m,u,idx)
            groups[name]=[[t['sql'],comparison[name][t['rule']]]for t in r[:4]]
        assert [z[0]for z in groups['all']]==a.sample['orders'][u]['induced']
        groups['manual']=[[q,-1]for q in dict.fromkeys(manual(x)for x in parents)if q and q not in exclude]
        ans[u]=groups
        if i%400==0:print('built',a.s,a.variant,a.k,i,round(time.monotonic()-start,2),flush=True)
    return ans
def deploy(a):
    plan=plans(a)
    Q={k:{u:a.body[k][u]['sql']for u in a.dev}for k in BASE}
    for label,j in itertools.product(LABELS,range(4)):
        Q[label+str(j)]={u:plan[u][label][j][0]if j<len(plan[u][label])else None for u in a.dev}
    rec,cost=execute(dict(a.w,dev=a.dev),Q)
    slots=list(Q)
    data=[];fp=[]
    for i,u in enumerate(a.dev):
        m,f=zip(*(rec[u][n]for n in slots))
        assert all(list(m[j])==a.public['obs'][u]['meta'][k]for j,k in enumerate(a.orig_idx))
        eq=partition(f)[1]
        b=a.result['base']['action'][a.n+i]
        score=np.array([a.weights[0]@feat(a.w['work'][u]['q'],[Q[k][u],m[j]])if eq[j]>=0 else -np.inf for j,k in enumerate(slots)])
        peak=max(score[:3]);pol={}
        for l in LABELS:
            H=[slots.index(l+str(k))for k in range(4)]
            J=[j for j in H if eq[j]>=0 and eq[j]not in eq[:3]]
            chosen=max(J,key=lambda j:score[j])if J else b
            if not J or score[chosen]<=peak+a.cut+1.e-8:chosen=b
            pol[l]=dict(chosen=chosen,pool=H,extra=len(plan[u][l]))
            if l in ('single','manual'):pol[l+'first']=dict(chosen=J[0]if J else b,pool=H,extra=len(plan[u][l]))
        pick=pol['all']['chosen']
        assert pick==a.sample['choices']['induced_prefix_4'][i]['send']
        rule=plan[u]['all'][pick-3][1]if pick>=3 else -1
        data.append(dict(uid=u,base=b,methods=pol,rule=rule,available=bool(plan[u]['single'])))
        fp.append(list(f))
    return dict(calls=cost,priority=plan,committed=data),fp
def design(s,v,k):
    a=configs(s,v,k);d=a.path;d.mkdir(exist_ok=True)
    assert not (d/'complete.json').exists()
    z,f=deploy(a)
    print('frozen',s,v,k,write(d/'complete.json',dict(proof=a.p,public=write(d/'actions.json',z),
        fp=write(d/'signatures.json',f))),flush=True)
def multiple(s,v,*keys):
    for k in keys:
        assert k in ('3731','3732','3733')
        p=Path(__file__).resolve()
        subprocess.run([sys.executable,str(p),'design',s,v,k],check=True)
        subprocess.run([sys.executable,str(p.with_name('grade409.py')),s,v,k],check=True)
        print('verified',s,v,k,flush=True)
if __name__=='__main__':dict(design=design,multiple=multiple)[sys.argv[1]](*sys.argv[2:])

