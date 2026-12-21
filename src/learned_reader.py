"""Independent per-order verification with explicit LS and design formulas.
No calls to the acquisition policies, no information from validation.
"""
from fractions import Fraction as F
from math import isqrt
from learned_service import *


def validate_estimate(sid,band,arm,log,given,X=None):
    hist=[v for v in log if v['arm']==arm]
    paid=np.zeros((3,N),bool)
    xy=np.zeros_like(paid)
    for wave in hist:
        for slot,(idx,reply) in wave['signals'].items():
            assert len(idx)==len(set(idx.tolist())) and not paid[slot,idx].any()
            assert 0<=min(idx)<=max(idx)<N and reply.dtype==bool
            paid[slot,idx]=True;xy[slot,idx]=reply
    pointer=0
    def check(phase,a,b=()):
        nonlocal pointer
        expected={}
        if len(a):expected[0]=a
        if len(b):expected[1]=expected[2]=b
        if not expected:return
        v=hist[pointer];pointer+=1
        assert v['phase']==phase and expected.keys()==v['signals'].keys()
        for slot,idx in expected.items():
            np.testing.assert_array_equal(idx,v['signals'][slot][0])
    budget=int(paid.sum())
    assert budget<=N and given['cost']==budget and given['rounds']==len(hist)
    assert given['rule']==RULES[arm]
    assert given['cpu']>=0 and 0<=given['balance']<=1.e-6
    assert (paid[1]==paid[2]).all() and np.all(paid[0,paid[1]]&xy[0,paid[1]])
    order=np.random.default_rng([121121,2,sid]).permutation(50000)
    if X is None:X=Fmat(band)
    U=np.linalg.qr(X,mode='reduced')[0]
    d=U.shape[1]
    y=xy[0]
    Z=(y&~xy[1:]).T.astype(float)
    Z[~paid[1]]=0.
    info=given['info']
    if arm==0:
        # A different basis and least-squares solve on the repeated design.
        assert budget==N
        coins=np.random.default_rng([121121,3,sid,0])
        prob=np.sum(U**2,axis=1)
        prob/=sum(prob)
        repeats=0
        while True:
            repeated=coins.choice(50000,size=384,p=prob)
            scale=np.sqrt(384*prob[repeated])[:,None]
            M=U[repeated]/scale
            lo=float(np.linalg.svd(M,compute_uv=False)[-1]**2)
            if lo>=9/16:break
            repeats+=1
            assert repeats<1000
        assert repeats==info['repeats'] and idx_hash(repeated)==info['draws']
        selection=np.unique(repeated)
        initial=hist[0]['signals'][0][0][:384]
        np.testing.assert_array_equal(initial[:len(selection)],selection)
        if len(selection)<384:
            # Permittable ties in the leverage ordering may differ by roundoff.
            used=np.zeros(N,bool);used[selection]=True
            fill=initial[len(selection):]
            assert np.all(~used[fill])
            used[fill]=True
            assert np.all(np.diff(prob[fill])<=1e-12) and min(prob[fill])>=max(prob[~used])-1.e-12
        group=np.zeros(N,bool);group[initial]=True
        other=order[~group[order]]
        check('start',np.r_[initial,other[:16128]])
        K=int(y[initial].sum())
        remain=2*(384-K)
        fee=np.r_[0,np.cumsum(1+2*y[other[:768]])]
        stop=int(np.searchsorted(fee,remain-2))
        assert 0<=remain-fee[stop]<=2
        req=np.r_[initial,other[:stop]]
        must=req[y[req]]
        D=len(must);R=N-len(req);b=R-2*D
        core=other[stop:stop+b]
        for p in (256,1024,4096,15360):
            H=int(y[core[:p]].sum())
            if H>=64:break
        v=H+7+isqrt(4*H)
        target=F(2*b*v,p+2*v)
        base=min(x*(1<<k) for k in range(16)for x in range(8,16)if x*(1<<k)>=target)
        L=min(b-16128,3*(b-p)//4,base)
        check('extend',core[16128-stop:b-L])
        c=int(y[core[:b-L]].sum())
        def cap(count):
            J=1+int(F(53*b*count,52*(b-L)+106*count))
            if H>=9:J=max(J,count+2)
            return min((L-1)//2,J)
        J=cap(c);h=2*J;h0=2*cap(max(c-1,0))
        check('screen',core[b-L:b-h])
        early=core[:b-h]
        hits=early[y[early]]
        C=len(hits);j=min(C,J)
        ids=np.r_[must,hits if C<=J else coins.choice(hits,size=J,replace=False)]
        check('complete',core[b-h:b-2*j],ids)
        extra=core[:b-2*j]
        neg=extra[~y[extra]]
        s=L-h
        w=b-p
        t=F(h,w-h)
        delta=F((s-C+c)*w*(h-h0),s*(w-h)*(w-h0))
        q=C+t*(C-H)-delta*(c-H)
        exp=dict(K=K,r=stop,D=D,R=R,b=b,p=p,H=H,L=L,c=c,J=J,C=C,j=j,nonhits=len(neg),
              extra=h-2*j,q=[q.numerator,q.denominator],draws=idx_hash(repeated),repeats=repeats)
        assert info==exp,(info,exp)
        qtot=D+F(R,b)*q
        assert given['rank']==d
        beta=np.linalg.lstsq(M,Z[repeated]/scale,rcond=None)[0]
        pred=U@beta
        def estimate(value):
            a=value[ids[D:]].sum(0)*float(q/max(1,j))
            e=value[neg].sum(0)*float((b-q)/max(1,len(neg)))
            return value[req].sum(0)+(R/b)*(a+e)
        raw=estimate(Z)
        adjusted=pred.sum(0)+estimate(Z-pred)
    else:
        assert arm==1
        i=0;bal=N
        while bal>0:
            w=max(1,bal//3)
            a=order[i:i+w]
            check('screen',a)
            bal-=w+2*int(y[a].sum())
            i+=w
        accepted=i-int(bal<0)
        assert info==dict(admitted=accepted,screened=i)
        a=order[:accepted]
        ids=a[y[a]]
        check('verify',[],ids)
        assert len(a)+2*len(ids)<=N and budget>=N-1
        qtot=F(N*len(ids),len(a))
        M=U[a]
        beta,_,rank,sval=np.linalg.lstsq(M,Z[a],rcond=1e-5)
        assert rank==given['rank']
        lo=float((sval[-1]/sval[0])**2)
        pred=U@beta
        raw=N*Z[a].mean(0)
        adjusted=pred.sum(0)+N*(Z[a]-pred[a]).mean(0)
    assert pointer==len(hist) and len(ids)==given['j'] and idx_hash(ids)==given['idx']
    assert given['q']==[qtot.numerator,qtot.denominator]
    np.testing.assert_allclose(given['low'],lo,atol=1.e-8,rtol=1.e-8)
    np.testing.assert_allclose(given['raw'],raw,rtol=0,atol=1.e-7)
    np.testing.assert_allclose(given['estimate'],adjusted,rtol=0,atol=1.e-7)
    return float(np.max(np.abs(np.asarray(given['estimate'])-adjusted)))


def check_response(idx,y,index,meta,d):
    assert index in [0,1,2]
    assert len(idx)>0 and len(idx)==len(np.unique(idx))
    assert idx.min()>=0 and idx.max()<N
    assert y.shape==(len(idx),2) and y.dtype==np.float32 and np.isfinite(y).all()
    assert meta['n']==len(idx) and meta['slots']==((len(idx)+BLOCK-1)//BLOCK)*BLOCK
    assert meta['padded']==meta['slots']*WIDTH and meta['tokens']==int(d['length'][idx].sum())
    assert meta['seconds']>0 and meta['ties']==int(np.sum(y[:,0]==y[:,1]))
    pred=(y[:,1]>y[:,0]).astype(np.int32)
    return pred!=d['key'][idx]


def unpack(sid,band,stage,setup,d):
    root=result_file(stage,sid,band)
    info=load(root/'done.json')
    assert info['stage']==stage and root.name==f"{name(stage,sid,band)}_{info['job']}"
    assert info['signature']==digest(LAUNCH if stage=='paid' else COMMIT)
    assert load(root/'hashes.json')=={**setup['code'],PLAN.name:digest(PLAN)}
    assert all(info[k]==v for k,v in ident(sid,band).items())
    assert gpu(sid) in info['gpu_name'].lower()
    assert all(digest(root/f)==h for f,h in info['files'].items())
    log=[];profile=[];flips=[]
    active=None
    changes=[]
    seen=set()
    recordid=dict(**ident(sid,band),stage=stage,job=info['job'])
    controls={(u['arm'],u['slot']):u for u in info['controls']}
    assert len(controls)==len(info['controls'])
    for k,u in enumerate(info['events']):
        phase,arm=u['phase'],u['arm']
        assert (stage=='paid' and arm in range(2)) or (stage=='validation' and arm in [-1,-2])
        assert u['input']==f'order_{k}.npz' and u['output']==f'response_{k}.npz'
        idx=restore(root/u['input']);scores=restore(root/u['output'])
        assert idx.keys()==scores.keys()==u['timing'].keys()
        assert sum(map(len,idx.values()))==u['charge']
        signals={}
        for key,x in idx.items():
            i=int(key)
            if active!=i:
                active=i
                changes.append(i)
            meta=u['timing'][key]
            bit=check_response(x,scores[key],i,meta,d)
            signals[i]=x,bit
            profile.append(dict(**recordid,arm=arm,slot=i,phase=phase,wave=k,control=0,**meta))
            if (arm,i) not in seen:
                seen.add((arm,i))
                c=controls[arm,i]
                assert c['wave']==k
                b=restore(root/c['path'])
                np.testing.assert_array_equal(b['idx'],x[:BLOCK][::-1])
                aux={k:c[k]for k in meta}
                other=check_response(b['idx'],b['scores'],i,aux,d)
                profile.append(dict(**recordid,arm=arm,slot=i,phase=phase,wave=k,control=1,**aux))
                flips.append(dict(**recordid,arm=arm,slot=i,kind='repeat',n=len(other),
                            changes=int((bit[:BLOCK][::-1]!=other).sum()),
                            gap=float(np.max(np.abs(scores[key][:BLOCK][::-1]-b['scores'])))))
        log.append(dict(phase=phase,arm=arm,signals=signals))
    assert changes==[v['slot'] for v in info['changes']] and seen==set(controls)
    timing=dict(**recordid,peak=info['peak'],elapsed=info['elapsed'],setup=info['setup'],switches=len(changes),
                transition=sum(r['delay']for r in info['changes']),forward=sum(r['seconds']for r in profile if not r['control']),
                repeat=sum(r['seconds'] for r in profile if r['control']))
    return root,log,profile,flips,timing

