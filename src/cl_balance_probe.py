"""Directly inspect the implicit training targets on every prespecified exercise."""
from cl_alias_report import read,HIST,H,SEEDS,position,TABLE,expected
from cl_delta_report import grouped,save,DEST
from itertools import permutations
import numpy as np
from collections import defaultdict
def softmax(s):
    v=np.exp(s-s.max(-1,keepdims=True))
    return v/v.sum(-1,keepdims=True)
def analyze(block,z,col,k):
    # z n x 360 x 6 x 3, block 360 x 6 x 4
    if k=='balanced':c=block;v=z
    else:
        order=[0,1,5,3,4,2];c=block[:,order];v=z[:,:,order]
    n=len(z);nc=len(c)
    def energy(x):
        return np.take_along_axis(x,c[None],axis=-1).reshape(n,nc,2,3,4).sum(3)
    e=energy(v)
    b=energy(v-v.mean(2,keepdims=True))
    if k=='balanced':
        assert np.allclose(softmax(e),softmax(b))
    posterior=softmax(b if k=='centered'else e)
    true=col[:,None,None,None]
    target=np.take_along_axis(posterior,true,axis=-1)[...,0]
    winner=posterior.argmax(-1)
    top=posterior.max(-1)
    repeated=(posterior==top[...,None]).sum(-1)
    correct=winner==col[:,None,None]
    # q is the posterior expected target distribution for each of the 6 queries.
    q=np.repeat(posterior,3,axis=2)
    dist=sum((c[None,:,:,j,None]==np.arange(3))*q[:,:,:,j,None]for j in range(4))
    assert np.allclose(dist.sum(-1),1)
    update=dist-softmax(v)
    gold=np.broadcast_to(c[:,:,col].transpose(2,0,1),(n,nc,6))
    pred=v.argmax(-1)
    def index(t,a):return np.take_along_axis(t,a[...,None],axis=-1)[...,0]
    d=index(update,gold)-index(update,pred)
    err=pred!=gold
    def mean(w):return w.reshape(n,-1).mean(1)
    return dict(top=mean(correct),mass=mean(target),confidence=mean(top),
          tied=mean(repeated>1),expected=mean((top==target)/repeated),prior_action=mean(~err),
          wrong=mean(err),improve=mean(err&(d>1e-10)),flat=mean(err&(np.abs(d)<=1e-10)),
          worsen=mean(err&(d< -1e-10)),delta=mean(err*d))
def assess(m):
    root=DEST/('balance_probe_'+m);log=[]
    book=np.asarray(list(permutations(permutations(range(3)),4))).transpose(0,2,1)
    assert book.shape==(360,3,4)
    block=np.concatenate([book,(book+1)%3],axis=1)
    idx=position(block)
    assert np.array_equal(TABLE[idx],block)
    for s in SEEDS:
        init=[];const=[];signals=[]
        for h in HIST:
            a=read(m,s,h,'warm')[0]['B_active']
            z=read(m,s,h,'other')[0]['B_active'].astype('float64')
            col,y=expected(s,h,'B','other')
            init.append((a.argmax(2)==TABLE.T[col]).all(1))
            const.append((z.argmax(2)==y[:,None]).all(1));signals.append((z,col))
        strict=np.array(init+const).all(0)
        for h,(z,col)in enumerate(signals):
            for k in ['balanced','crossed','centered']:
                sets=[]
                for i in range(0,H,32):sets.append(analyze(block,z[i:i+32,idx],col[i:i+32],k))
                values={c:np.concatenate([a[c]for a in sets])for c in sets[0]}
                assert np.allclose(values['wrong'],sum(values[c] for c in ('improve','flat','worsen')))
                for j in range(H):log.append(dict(model=m,seed=s,h=h,idx=j,arm=k,
                    strict=int(strict[j]),constant=int(const[h][j]),initial=int(init[h][j]),**{c:w[j]for c,w in values.items()}))
        print('verified',m,s,strict.sum(),flush=True)
    save(root/'requests.csv',log)
    dest=[];splits=[];fields=list(values)
    for name,obs in [('all',log),('strict',[r for r in log if r['strict']]),('constant',[r for r in log if r['constant']])]:
        for f,g in ((dest,[]),(splits,['seed'])):
            for row in grouped(obs,['arm',*g],fields):
                assert row['wrong']>0
                f.append(dict(subset=name,**row,up_when_wrong=row['improve']/row['wrong'],
                            margin_gain=row['delta']/row['wrong'],down_when_wrong=row['worsen']/row['wrong']))
    save(root/'pooled.csv',dest);save(root/'splits.csv',splits)
    for row in dest:print(row['subset'],row['arm'],*[round(row[k],4)for k in ('top','mass','confidence','up_when_wrong','margin_gain','down_when_wrong')],flush=True)
if __name__=='__main__':
    for m in ('olmo1','olmo7'):assess(m)
