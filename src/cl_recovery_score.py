"""Decide from the checkpoint's own predictions and a negative reference, before scoring."""
from cl_recovery import *
from cl_catalog import grams

def margins(v):
    pk=v.max(1,keepdims=True)
    return pk[:,0]-np.sort(v,axis=1)[:,-2]
def control(v,b):
    p=softmax(v);q=softmax(b)
    m=(p+q)*.5
    jsd=.5*np.sum(p*np.log(p/m)+q*np.log(q/m),axis=1,keepdims=True)
    assert jsd.min()>=-1e-8 and jsd.max()<=np.log(2)+1e-8
    direction=np.where(p.max(1)>q.max(1),1.,-1.)[:,None]
    return dict(adacad=v+jsd*(v-b),arr=v+direction*(jsd/np.log(2))*(v-b))
def overlap(masked):
    r=[]
    for t in masked:
        _,names,_,s=inspect_prompt(t)
        text=s.split('\nCustomer: ',1)[1].rsplit('\nCase: ',1)[0]
        q=grams(text)
        r.append([2*len(q&w)/max(1,len(q)+len(w)) for w in map(grams,names)])
    return np.array(r)
def address_stats(z):
    result={}
    for kind,x,n in [('code3',z[:,:3],3),('code9',z[:,3:],9)]:
        table=DESIGN[kind]
        prob=softmax(x)
        raw=center(x)
        probcor=np.take_along_axis(prob,table[None],axis=2).mean(1)
        corr=np.take_along_axis(raw,table[None],axis=2).mean(1)
        score=estimate(kind,x)
        ps=estimate(kind,prob)
        recon=(score@basis(kind).T).reshape(-1,n,3)
        residual=center(x)-center(x).mean(1,keepdims=True)-recon
        norm=np.sqrt((residual**2).sum((1,2)))
        strength=np.sqrt((recon**2).sum((1,2)))
        suffix=str(n)
        for tag,mat in [('inv',score),('invprob',ps),('corr',corr),('prob',probcor)]:
            result[tag+suffix]=(mat.argmax(1),gap(mat))
        result['probmax'+suffix]=(probcor.argmax(1),probcor.max(1))
        result['logmax'+suffix]=(score.argmax(1),score.max(1))
        result['norm'+suffix]=(score.argmax(1),gap(score)/(1+norm))
        result['explained'+suffix]=(score.argmax(1),strength/(norm+1e-6))
    return result
def decide(info,z,lex=None):
    v=z['control'].astype(np.float64)
    assert v.shape==(H,5,3)
    direct=v.argmax(-1)
    blank=direct[:,0]
    cal=z['negative'].astype(np.float64)
    assert cal.shape==(2*Q,2,3)
    counts=3*H+2*Q
    raw=np.vstack([v[:,1:4].reshape(-1,3),cal[:,1]])
    prior=np.vstack([v[:,0].repeat(3,axis=0),cal[:,0]])
    assert raw.shape==prior.shape==(counts,3)
    vals=info['values']
    fall=prior.argmax(-1)
    n=3*H;held=slice(n,n+Q);train=slice(n+Q,None)
    out={};more={};choice={};strength={}
    def emit(method,a,calls,score=None,j=None,gate=None,cut=None):
        assert method not in out and a.shape==fall.shape and np.isin(a,[0,1,2]).all()
        p=np.c_[blank,a[:n].reshape(H,3),blank]
        assert p.shape==direct.shape
        out[method]=p
        more[method]=dict(calls=calls,cutoff=''if cut is None or not np.isfinite(cut)else float(cut),
                    cal_trigger=''if gate is None else float(gate[held].mean()),
                    apply=''if gate is None else float(gate[1:n:3].mean()),
                    ignore=''if gate is None else float(gate[2:n:3].mean()))
        if j is not None:
            assert np.array_equal(j[:n:3],j[1:n:3])
            choice[method]=j[:n:3]
        if score is not None:
            assert score.shape==(counts,) and np.isfinite(score).all()
            strength[method]=score[:n].reshape(H,3)
    def calibrated(method,action,calls,score,j=None):
        for tag,source,rate in [('',held,.10),('_05',held,.05),('_20',held,.2),('_all',held,1),('_train',train,.1)]:
            if tag and method not in ['inv3','prob3','inv9','rot','two','probrot','cadgate','lex','logmax3','corr3','logit']:continue
            cut=threshold(score[source],rate)
            gate=score>cut
            emit(method+tag,np.where(gate,action,fall),calls,score,j,gate,cut)
    emit('direct',raw.argmax(1),1)
    assert np.array_equal(out['direct'][:,:4],direct[:,:4])
    emit('original',raw.argmax(1),1)
    out['original']=direct
    emit('blank',fall,1)
    for k,r in control(raw,prior).items():emit(k,r.argmax(1),2)
    for x,k in [(.5,'cad05'),(1.,'cad'),(2.,'cad2'),(4.,'cad4')]:
        d=raw+x*(raw-prior)
        emit(k,d.argmax(1),2)
        if k=='cad':calibrated('cadgate',d.argmax(1),2,gap(d))
    calibrated('logit',raw.argmax(1),2,gap(raw))
    calibrated('delta',(raw-prior).argmax(1),2,gap(raw-prior))
    # The two-call score uses the original and a +1 rotation. A blank is a third call if needed.
    cycle=np.concatenate([raw[:,None],z['rotation'].astype(np.float64)],axis=1)
    assert cycle.shape==(counts,3,3)
    for kind,M,t in [('two',difference(cycle),3),('rot',combine(cycle),4),
                     ('probrot',combine(softmax(cycle)),4),('probtwo',difference(softmax(cycle)),3)]:
        calibrated(kind,M.argmax(1),t,gap(M))
    e=combine(softmax(cycle))
    gate=e.max(1)>1/3
    emit('fixedrot',np.where(gate,e.argmax(1),fall),4,gate=gate)
    keys=address_stats(z['code'].astype(np.float64))
    a=overlap(info['masked']) if lex is None else lex
    keys['lex']=(a.argmax(1),gap(a))
    for k,(idx,S)in keys.items():
        j=idx[info['mapping']]
        L=S[info['mapping']]
        action=vals[np.arange(counts),j]
        t=1 if k=='lex'else int(k[-1])+1
        calibrated(k,action,t,L,j)
        if k.startswith('probmax'):
            gate=L>2/3
            emit('fixed'+k[-1],np.where(gate,action,fall),t,L,j,gate,2/3)
    for k,p in out.items():
        assert np.array_equal(p[:,0],blank)
        if k!='original':assert np.array_equal(p[:,4],blank)
    assert np.array_equal(choice['inv3'],choice['inv3_all'])
    return out,more,choice,strength
