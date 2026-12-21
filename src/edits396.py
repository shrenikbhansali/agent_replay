"""396. Induce executable edits using earlier approvals, then fit the new controller with old commitments."""
from mine395 import library,OUT,ROOT,read,write,sha
from treeops import parse,render,transform
import repcheck
from renew import observed,source,datafile,execute,partition,verified_archive
from contrastpanel import panel,fit,deploy,qinfo,public,NS
from refresh import normalize,text
from rep373 import OUT as REPS
import numpy as np,sys,collections,math,time,json
def path(s,v,k):return OUT/f'apply396_{s}_{v}_{k}'
BASE=list('DMG')
SETS={'base':BASE,'fourth':BASE+['X'],'top':BASE+['a0'],'edits':BASE+['a'+str(i)for i in range(4)],
      'often':BASE+['b'+str(i)for i in range(4)]}
def make(s,v,k):
    k=int(k);assert v in ('D','M')
    x=repcheck.verified(s,k)['records']
    w=public();z=observed(s);h=library()
    ids=z['probe']+z['dev']
    assert set(ids)==set(x['D.M'])
    body={m:x[v+'.'+m]for m in 'DMGX'}
    prev=REPS/f'panels_{s}_{k}'
    pub=read(prev/'public.json')
    assert sha(prev/'public.json')==read(prev/'policy.json')['data']
    sig=[pub['keys'].index(v+'.'+m)for m in BASE]
    plan=[ROOT/'src'/(p+'.py')for p in ('edits396','contrastpanel','treeops','mine395','repcheck','retune','querybasis','versiontests')]+[
        repcheck.manifest(s,k),datafile(s),OUT/'bank.json',prev/'public.json',prev/'policy.json',ROOT/'notes'/'396_select_pre.md']
    return NS(s=s,k=k,variant=v,w=w,r=z,d=path(s,v,k),body=body,panels=SETS,dep=set('ab'[j]+str(i)for i in range(4)for j in range(2)),
        orig=pub,vh=sig,bank=h['rules'],ids=ids,prev=prev,inputs={p.name:sha(p)for p in plan})
def question(q):
    return NS(words=text(q),traits=frozenset(np.flatnonzero(qinfo(q)[0])),clean=normalize(q))
def like(x,y):
    def cos(A,B):return len(A&B)/math.sqrt(max(1,len(A)*len(B)))
    return .4*cos(x.words,y.words)+.6*cos(x.traits,y.traits)
def index(a):
    v=a.w['work']
    ref={z['u']:question(v[z['u']]['q'])for r in a.bank for z in r['uses']}
    for r in a.bank:r['uids']=sorted({u['u']for u in r['uses']})
    return ref
def options(a,u,ref):
    v=a.w['work'];db=v[u]['db']
    traits=question(v[u]['q'])
    sim={t:like(traits,w)for t,w in ref.items()if v[t]['db']!=db and w.clean!=traits.clean}
    raw=a.orig['obs'][u]
    before=[a.body[k][u]['sql']for k in BASE]
    src=[parse(q)if raw['meta'][j][0]=='ok'else None for j,q in zip(a.vh,before)]
    exclude={render(t)for t in src if t is not None}|set(before)
    pool=collections.defaultdict(list)
    for j,r in enumerate(a.bank):
        keep=[t for t in r['uids']if t in sim]
        if not keep:continue
        scores=sorted([sim[t]for t in keep],reverse=True)
        n=len(set(v[t]['db']for t in keep))
        mass=scores[0]+.18*np.mean(scores[:3])+.065*math.log1p(n)
        for i,x in enumerate(src):
            out=transform(x,r['op'])
            if not out or out in exclude:continue
            pool[out].append((float(mass),i,j,n,round(scores[0],9)))
    candidates=[]
    for out,L in pool.items():
        m,i,j,n,s=max(L,key=lambda z:(z[0],-z[1],-z[2]))
        ndb=max(w[3]for w in L);parents=len({w[1]for w in L})
        candidates.append(dict(sql=out,score=round(m+.04*math.log(parents),9),parent=i,rule=j,count=parents,dbs=ndb,
                            match=s,eos=True,how='edit',out=0))
    return sorted(candidates,key=lambda z:(-z['score'],z['parent'],z['rule'],z['sql']))
def choices(a):
    t=time.monotonic();ref=index(a)
    new=sorted(a.dep);a.body.update({k:{}for k in new})
    counts=collections.Counter()
    for l,u in enumerate(a.ids):
        cand=options(a,u,ref)
        counts['all']+=len(cand);counts['nonempty']+=bool(cand)
        for tag,picks in [('a',cand),('b',[z for z in cand if z['dbs']>=2])]:
            for j in range(4):
                q=picks[j]if j<len(picks)else dict(sql=None,score=0.,parent=0,rule=-1,count=0,dbs=0,match=0.,eos=True,how='edit',out=0)
                a.body[tag+str(j)][u]=q
        if l%500==0:print('generated',l,counts,round(time.monotonic()-t,1),flush=True)
    a.keys=list(a.body)
def runexec(a):
    w,x,o=verified_archive('7',4);cal=a.r['probe'];dev=a.r['dev']
    q={k:{u:a.body[k][u]['sql']for u in a.ids}for k in a.keys}
    q['old']={u:x[w['work'][u]['actions'][j]]['sql']if j>=0 else None for u,j in zip(cal,a.r['old'])}
    q['old'].update({u:None for u in dev})
    result,cost=execute(dict(w,dev=a.ids),q)
    info={};fp={};meta={}
    for u in a.ids:
        m,b=zip(*(result[u][k]for k in q))
        fp[u]=list(b)
        info[u]=dict(meta=[list(z)for z in m],eq=partition(b))
        for i,k in enumerate('DMGX'):
            j=a.orig['keys'].index(a.variant+'.'+k)
            assert m[i]==tuple(a.orig['obs'][u]['meta'][j])
        meta[u]={h:len({q[k][u]for k in ks if q[k][u]is not None})for h,ks in SETS.items()}
    print('ran',a.s,a.variant,cost,flush=True)
    return dict(probe=cal,dev=dev,y=a.r['y'],obs=info,calls=cost,bytask=meta),fp
def select(a,r):
    res={};old=read(a.prev/'policy.json')['panels']
    for h,ks in a.panels.items():
        b=panel(a,r,h);n,m=b.n,len(ks)
        if h not in ('base','fourth'):
            extra=np.zeros((len(a.ids),m,8))
            for i,u in enumerate(a.ids):
                for j,key in enumerate(ks[3:],3):
                    v=a.body[key][u]
                    extra[i,j]=[1.,v['match'],v['score'],math.log(1+v['dbs'])/3.,v['count']/3.,*np.eye(3)[v['parent']]]
            b.z=np.concatenate([b.z,extra],axis=2)
        f=fit(b,'set')
        action=deploy(b,'set',f)
        if h=='base':
            base=action
            assert base.tolist()==old[a.variant+'_DMG']['choices']['set']
        # Use the task likelihood ratio for the new class and preserve the earlier decision otherwise.
        raw=b.z@np.array(f['w'])
        p=np.exp(np.where(b.valid,raw,-np.inf)-np.where(b.valid,raw,-1.e30).max(axis=1,keepdims=True))
        mass=(b.eq.mean(1)*p[:,None,:]).sum(-1)
        assert np.all(action==np.where(b.valid,mass,-np.inf).argmax(1))
        novel=np.array([(j>=3 and b.valid[i,j]and not b.eq[i,1,j,:3].any())for i,j in enumerate(action)])
        change=novel&(mass[np.arange(len(a.ids)),action]>1.5*mass[:,:3].max(1))
        safe=np.where(change,action,base)
        res[h]=dict(keys=ks,fit=f,action=action.tolist(),guard=safe.tolist(),novel=novel.astype(int).tolist())
        print('selected',h,len(ks),int(novel[n:].sum()),int(change[n:].sum()),flush=True)
    return res
def run(s,v,k):
    a=make(s,v,k);a.d.mkdir(exist_ok=True)
    assert not any((a.d/q).exists()for q in ('complete.json','measured.json'))
    choices(a)
    r,fp=runexec(a)
    ops={n:a.body[n]for n in sorted(a.dep)}
    docs=write(a.d/'edits.json',ops)
    obs=write(a.d/'public.json',r);priv=write(a.d/'signatures.json',fp)
    acts=write(a.d/'choices.json',select(a,r))
    print('frozen',s,v,k,write(a.d/'complete.json',dict(inputs=a.inputs,docs=docs,obs=obs,priv=priv,acts=acts)))
if __name__=='__main__':run(*sys.argv[1:])
