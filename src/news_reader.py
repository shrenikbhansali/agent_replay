"""Independent combinatorial replay of the 117 paid transcripts.

Does not import any of the five decision procedures. Reconstruct the
actions and rational estimates directly from the indices and paid grades.
"""
from fractions import Fraction as F
from math import isqrt
from news_service import *


def rational(z):
    val=F(z)
    return [val.numerator,val.denominator]


def estimate(sid,band,arm,log):
    perm=np.random.default_rng([117117,2,sid]).permutation(50000)
    choice=np.random.default_rng([117117,3,sid,arm])
    keep=np.zeros((3,N),bool)
    paid=np.zeros_like(keep)
    rs=[]
    for row in log:
        if row['arm']!=arm:continue
        r={}
        for i,(idx,y) in row['signals'].items():
            assert len(idx)==len(np.unique(idx)) and not paid[i,idx].any()
            keep[i,idx]=y;paid[i,idx]=True
            r[i]=idx
        rs.append([row['phase'],r])
    total=int(paid.sum())
    assert total<=N
    step=0
    def expect(phase,new=None,old=None):
        nonlocal step
        tag,values=rs[step]
        step+=1
        assert tag==phase
        desired={}
        if new is not None and len(new):desired[0]=new
        if old is not None and len(old):desired.update({1:old,2:old})
        assert set(values)==set(desired)
        for i,idx in desired.items():np.testing.assert_array_equal(idx,values[i])
    y=keep[0,perm]
    if arm==3:
        offset=hits=admitted=0
        while offset+2*hits<N:
            left=N-offset-2*hits
            end=offset+max(1,left//3)
            expect('screen',perm[offset:end])
            n=int(y[offset:end].sum())
            offset=end
            if end+2*(hits+n)>N:break
            admitted=end
            hits+=n
        chosen=perm[:admitted][y[:admitted]]
        assert len(chosen)==hits and 0<=N-total<=1
        if hits:expect('verify',old=chosen)
        q=F(hits*N,admitted)
        args=dict(screened=offset,admitted=admitted)
    elif arm==2:
        expect('pilot',perm[:16384])
        for p in [256,1024,4096,16384]:
            H=int(y[:p].sum())
            if H>=64:break
        v=H+7+isqrt(H*4)
        base=F(2*N*v,p+2*v)
        grid=sorted([i*(2**k) for k in range(16)for i in range(8,16)])
        L=min(33600,3*(N-p)//4,next(x for x in grid if x>=base))
        expect('extend',perm[16384:N-L])
        c=int(y[:N-L].sum())
        def hold(u):
            a=F(u*53,52*(N-L))
            return 2*min((L-1)//2,1+int(N*a/(1+2*a)))
        h=hold(c)
        expect('screen',perm[N-L:N-h])
        pool=perm[:N-h][y[:N-h]]
        C=len(pool)
        chosen=choice.choice(pool,h//2,replace=False) if C>h//2 else pool
        extra=h-2*len(chosen)
        expect('verify',perm[N-h:N-2*len(chosen)],chosen)
        assert total==N
        w=lambda r:F(N-p,N-p-hold(r))
        late=F(C-c,L-h)
        q=H+(C-c)*w(c)
        if c>H:q+=(c-H)*(late*w(c)+(1-late)*w(c-1))
        args=dict(p=p,H=H,L=L,c=c,h=h,C=C,extra=extra)
    elif arm==4:
        r=19400
        expect('first',perm[:r])
        c=int(y[:r].sum())
        trial=F(10*c+90+isqrt(100*c),10)
        J=min((N-r)//2,int(N*trial/(r+2*trial)))
        s=N-2*J
        if s>r:expect('extend',perm[r:s])
        hits=perm[:s][y[:s]]
        C=len(hits)
        ids=choice.choice(hits,J,replace=False)if C>J else hits
        whole=c>108
        f=(N-s-2*len(ids))//(3 if whole else 1)if c<=600 else 0
        after=perm[s:s+f]
        old=np.r_[ids,after]if whole else ids
        if len(after)or len(old):expect('finish',after,old)
        B=int(y[s:s+f].sum())
        chosen=np.r_[ids,after[y[s:s+f]]]if whole else ids
        q=F(N*(C+B),s+f)if len(chosen)else F(0)
        args=dict(initial=r,c=c,screened=s,C=C,capacity=J,extra=f,whole=int(whole))
    else:
        comp=-1
        R=N//3
        if arm==1:
            v=int(choice.integers(100))
            comp=sum(v>=u for u in [30,54,88])
            R=[38800,35200,32200,31800][comp]
        expect('first',perm[:R])
        c=int(y[:R].sum())
        if arm==1:
            if c:
                hold=int(F(10*N*c,R+2*c))+isqrt(225*c)+[35,45,40,50][comp]
                J=min((N-R)//2,hold//10)
            else:J=[3,4,5,5][comp]
            s=N-2*J
        else:
            s=R+(N-R-2*c)*R//(R+2*c)
            J=(N-s)//2
        if s!=R:expect('extend',perm[R:s])
        ids=perm[:s][y[:s]];C=len(ids)
        sel=choice.choice(ids,J,replace=False) if J<C else ids
        raw=arm==1 and c<=32
        f=max(0,N-s-2*C)//3 if raw else 0
        more=perm[s:s+f]
        check=np.r_[sel,more]
        if len(check):expect('finish',more,check)
        chosen=np.r_[sel,more[y[s:s+f]]]
        q=F(len(chosen)) if raw else F(N*C,s) if len(chosen) else F(0)
        args=dict(component=comp,initial=R,c=c,screened=s,C=C,capacity=J,extra=f)
    assert step==len(rs)
    assert paid[:,chosen].all() and keep[0,chosen].all()
    hits=(~keep[1:,chosen]).sum(1).tolist()
    return dict(rule=RULES[arm],cost=total,rounds=step,info=args,j=len(chosen),idx=idx_hash(chosen),
                q=rational(q),counts=hits,t=[rational(q*x/max(1,len(chosen)))for x in hits])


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
        assert (stage=='paid' and arm in range(5)) or (stage=='validation' and arm in [-1,-2])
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

