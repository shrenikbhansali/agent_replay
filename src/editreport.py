"""324. What reward measurements would the completed 312/321 policies have needed for attribution?"""
from interaction import table,canonical,rank,MIX,BOTH,QUAD,BITS,ROOT
from shop_world import OUT,HOME,sha,read
from factor307 import D,read as rows,write
from shop_summary import boot
import numpy as np,sys,json,itertools
def cols(bits):return 's'+''.join(map(str,bits))
def count(used,ok,vals,visit,exclusive):
    selected=[]
    for a in visit:
        if ok[a] and used[a]and a not in selected:
            selected.append(a)
            if vals[a]and exclusive:break
    return selected
def assess(actions,y,invalid=None,exclusive=False):
    t=canonical(actions)
    z,C,U,L,V=table(t)
    k=z['actions'];s=np.asarray(t)
    vals=np.array([y[t.index(j)]for j in range(k)])
    assert np.array_equal(vals[s],y)and(not exclusive or vals.sum()<=1)
    ok=np.array([actions[t.index(j)]!=invalid for j in range(k)])
    assert all(ok|(vals==0))
    mixed=MIX@y
    joint=int((BOTH@y)[0])
    assert np.array_equal(mixed,C@vals)and int((L@vals)[0])==joint
    # Test latest deployment first, then old, then the two model swaps, then the other four corners.
    visit=s[[7,0,4,3,6,5,1,2]]
    whole=count(np.ones(k,bool),ok,vals,visit,exclusive)
    limited=count(U,ok,vals,visit,exclusive)
    quad=count(V,ok,vals,visit,exclusive)
    basemix=np.zeros(k);basequad=np.zeros(k)
    basemix[limited]=vals[limited];basequad[quad]=vals[quad]
    assert np.array_equal(C@basemix,mixed)and np.array_equal(L@basequad,[joint])
    # Under pass-bit feedback a zero-coefficient plan can be correct. Its approval
    # can end the full sequence sooner than a sequence restricted to essential plans.
    for sub,must in [(limited,U),(quad,V)]:
        assert len(sub)<=int((must&ok).sum())
        if len(sub)>len(whole):
            assert exclusive and vals[whole[-1]]and not must[whole[-1]]
        assert exclusive or len(sub)<=len(whole)
    # If the all-new outcome has already been seen at service, count the extra tests separately.
    paid=ok.copy();paid[t[-1]]=False
    if exclusive and y[-1]:paid[:]=False
    extra=count(U,paid,vals,visit,exclusive)
    extraall=count(np.ones(k,bool),paid,vals,visit,exclusive)
    assert all(u in whole or exclusive for u in extra) and len(extra)<=len(extraall)+int(exclusive)*(k-1)
    return dict(**z,valid=int(ok.sum()),tried=len(whole),bill=int((U&ok).sum()),paidRank=rank(C[:,ok]),actual=len(limited),
                allExtra=len(extraall),extra=len(extra),some=int((U&ok).any()),noquery=int(not (U&ok).any()),
                qactual=len(quad),qbill=int((V&ok).sum()),qsome=int((V&ok).any()),interact=int(np.any(mixed)),
                high=int(mixed[-1]!=0),both=joint,both_abs=abs(joint),both_any=int(bool(joint)),
                model_rule=int(np.any(mixed[:2])),model_mem=int(np.any(mixed[2:4])),rule_mem=int(np.any(mixed[4:6])),
                before=y[0],after=y[7],direct=y[4]-y[0],issue=y[7]-y[4],total=y[7]-y[0],
                old_issue=y[3]-y[0],fullmove=int(t[0]!=t[-1]),revised=int(t[4]!=t[7]))
def report(tag,ref,arms,outdir,extra=None):
    uid,groups=zip(*ref)
    assert all(len(z)==len(uid)for z in arms)
    table0=[dict(arm=j,uid=u,group=g,**v)for j,arm in enumerate(arms)for (u,g),v in zip(ref,arm)]
    mat=np.asarray([[list(r.values())for r in a]for a in arms],float)
    vals=dict(zip(arms[0][0],mat.mean(0).T))
    if extra:vals.update(extra)
    tests=boot(vals,groups)
    means={k:np.mean(x)for k,x in vals.items()}
    for name,d in [('cases',table0),('tests',tests)]:
        path=outdir/('edit324_'+tag+'_'+name+'.csv')
        assert not path.exists()
        write(path,d)
    print('verified',tag,len(arms),len(uid),' '.join(f'{k}={means[k]:.4f}'for k in
         'actions valid raw rank tried bill actual some allExtra extra interact high qsome both_any direct issue total'.split()),flush=True)
    return tests
def plans(m,a):
    ref=None;arms=[]
    for s in [307,317,327]:
        key=m+'_'+a+'_U'+str(s)
        q=D/('actions324_'+key+'.json')
        card=read(q.with_suffix('.txt'))
        p=D/f'exact312_{key}_cases.csv'
        assert card['answers']==sha(p)and card['actions']==sha(q)and card['code']==sha(ROOT/'src'/'editplans.py')
        predicted=read(q)
        r=[x for x in rows(p)if x['calibration']=='main']
        if ref is None:ref=[(v['uid'],v['group'])for v in r]
        assert ref==[(v['uid'],v['group'])for v in r]and list(predicted)==[v[0]for v in ref]
        arm=[]
        for x in r:
            answers=predicted[x['uid']]
            y=np.array([int(x[cols(b)])for b in BITS])
            f=[json.dumps(v)if v[1]is not None else 'bottom'for v in answers]
            arm.append(assess(f,y,'bottom',True))
        arms.append(arm)
    return report(m+'_'+a,ref,arms,D)
def shop(jobs):
    from inspect_summary import references,check,policy,stem,cases,reports,locate,tag,lists
    ref,obs,order=references()
    Y=obs['success'].astype(int)
    match=read(HOME/'families309.json')
    assert match['streams']==sha(lists())
    own=np.array([match['pool'][u]=='A'for u,g,i in ref])
    gr=[(u,g)for u,g,i in ref]
    variants=['transfer','arrival','latest','external','stack','neural','heldstack','nomemory','omitted','local','held']
    covers={}
    for job in jobs:
        c=read(locate(job)/'args.json')
        assert c['seed']==319 and c['kind']=='binary'
        expected=reports(job)
        z=read(cases(stem(job),'policy'));p=OUT/(stem(job)+'_policy.npz')
        assert sha(p)==z['npz']and set(z['issued'])==set(expected)
        with np.load(p,allow_pickle=False)as data:
            components=np.stack([data['pred_neural'][:,1],*data['1_transfer_votes']])
            assert np.allclose(components.sum(0),data['pred_transfer'][:,1],rtol=1.e-12,atol=1.e-12)
            choices={}
            for arm in variants:
                k=policy(job,arm,'four')
                a,_,ch=check(obs,ref,order,k)
                assert np.array_equal(np.argmax(data['pred_'+arm][:,1],axis=1),ch)
                choices[arm]=ch
            name=c['size']+'x'+str(c['steps']*4)
            assert c['pool']not in covers.setdefault(name,{})
            covers[name][c['pool']]=components,choices
    _,_,rank0=check(obs,ref,order,tag('base',1));assert not rank0.any()
    _,_,fixed=check(obs,ref,order,tag('all',4))
    def win(k):return Y[np.arange(len(Y)),k]
    def combine(name):
        if name=='origin':return np.zeros((3,len(Y),4)),dict(transfer=rank0,neural=rank0)
        (a,ca),(b,cb)=[covers[name][c] for c in 'AB']
        return np.where(own[None,:,None],b,a),{k:np.where(own,cb[k],ca[k])for k in ca}
    for old,new in [('origin',k)for k in covers]+list(itertools.combinations(covers,2)):
        if old!='origin'and old.split('x')[0]!=new.split('x')[0]and old.split('x')[1]!=new.split('x')[1]:continue
        key=old+'_to_'+new
        if (OUT/f'edit324_{key}_tests.csv').exists():continue
        X,lo=combine(old);Z,hi=combine(new)
        P=(X,Z)
        choices=np.stack([np.argmax(sum(P[j][i]for i,j in enumerate(bit)),axis=1)for bit in BITS],axis=1)
        assert np.array_equal(choices[:,0],lo['transfer'])and np.array_equal(choices[:,-1],hi['transfer'])
        y=np.take_along_axis(Y,choices,1)
        a=[assess(tuple(v),w)for v,w in zip(choices,y)]
        s=win(hi['transfer']);t=win(lo['transfer']);free=win(hi['neural'])-win(lo['neural'])
        extra=dict(modelalone=free,conflict=s-t-free,vs_fixed=s-win(fixed))
        for arm in variants:
            extra['vs_'+arm]=s-win(hi[arm])
            if arm in lo:extra['diff_'+arm]=win(hi[arm])-win(lo[arm])
        out=report(key,gr,[a],OUT,extra)
        for v in out:
            if v['contrast']in ('vs_external','modelalone','total','conflict','both','vs_stack'):
                print(key,v['contrast'],*[round(v[j]*100,3)for j in ['mean','low','high']],v['better'],v['worse'],flush=True)
if __name__=='__main__':
    assert read(ROOT/'results'/'skills'/'check324.json')['program']==sha(ROOT/'src'/'interaction.py')
    if sys.argv[1]=='plans':
        for m,a in itertools.product('17','mh'):plans(m,a)
    else:shop(sys.argv[1:])

