"""CPU grade controller. No model object, no free calls to withheld cases."""
from migration import *


def reference(task):
    p=folder(task)/'keys.npz'
    inp=load(BASE/'input.json')
    assert inp['plan']==digest(PLAN)
    return restore(p,inp['tasks'][task]['keys'])['y']


def errors(key,pred):
    assert len(key)==len(pred)
    return np.array([not good(z,k) for z,k in zip(pred,key)],dtype=np.int8)


def stream(task,fetch):
    z=schedule(task);seq=z['order'];tab=z['counts']
    n=SIZES[task];truth=reference(task)
    s=c=w=seen=0
    while s+WEIGHT*int(tab[c])<n:
        a=n-s-WEIGHT*int(tab[c])
        length=np.arange(1,a+1)
        fits=s+length+WEIGHT*tab[c+length]<=n
        size=max(1,int(fits.sum()))
        ix=seq[s:s+size]
        out=fetch(w,ix,s,c)
        r=int(errors(truth[ix],out).sum())
        w+=1;seen+=size
        if seen+WEIGHT*int(tab[c+r])>n:
            assert size==r==1
            break
        s=seen;c+=r
    j=int(tab[c]);spent=seen+WEIGHT*j
    assert spent<=n and s>=n//(WEIGHT+1)
    return dict(task=task,n=n,K=s,C=c,J=j,Y=seen,reject=seen-s,spent=spent,left=n-spent,waves=w)


def run(task,root):
    p=root/'waves.jsonl'
    chain=['']
    with p.open('x') as f:
        def reply(wave,ids,K,C):
            q=dict(mode='ask',wave=wave,task=task,K=K,C=C,ids=sha(ids),size=len(ids),prior=chain[0])
            s=json.dumps(q,sort_keys=True)
            f.write(s+'\n');f.flush()
            print(s,flush=True)
            r=json.loads(input())
            assert r['wave']==wave and r['ids']==q['ids'] and r['sha']==hpred(r['pred'])
            assert len(ids)==len(r['pred']) and all(isinstance(t,str) for t in r['pred'])
            chain[0]=hashlib.sha256((s+r['sha']).encode()).hexdigest()
            f.write(json.dumps(dict(wave=wave,chain=chain[0],answer=r['sha']),sort_keys=True)+'\n')
            f.flush()
            return r['pred']
        decision=stream(task,reply)
    print(json.dumps(dict(mode='stop',plan=decision,hash=digest(p))),flush=True)


if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
