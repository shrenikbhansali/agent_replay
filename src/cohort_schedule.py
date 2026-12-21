"""Standalone CPU process. Retain review labels, ask a live GPU worker for Y answers only."""
from cohort import *


def key():
    file=DEST/'keys.npz'
    assert digest(file)==load(DEST/'input.json')['keys']
    with np.load(file) as z:return z['keys']


def stream(size,panel,answers):
    """Run one 1+2Y cost policy. answers(ix,k,left,wave) only sees requested ids."""
    order=permutation(size,panel)
    admitted=seen=checked=waves=0
    left=N
    y=key()
    while left and seen<N:
        count=min(N-seen,max(1,left//3))
        ix=order[seen:seen+count]
        pred=answers(ix,seen,left,waves)
        assert pred.shape==(count,) and np.isin(pred,[0,1]).all()
        wrong=int(np.count_nonzero(pred!=y[ix]))
        seen+=count
        waves+=1
        if left<3 and wrong:
            assert count==1
            left-=1
            break
        admitted+=count
        checked+=wrong
        left-=count+2*wrong
        assert left>=0
    assert admitted>=N//3 and seen in [admitted,admitted+1] and seen+2*checked<=N
    assert left<=1
    return dict(k=admitted,Y=seen,C=checked,waves=waves,calls=seen+2*checked,left=left,reject=seen-admitted)


def run(size,panel,folder):
    transcript=folder/'waves.jsonl'
    with transcript.open('x') as f:
        digest_chain=['']
        def send(ix,seen,left,wave):
            q=dict(mode='ask',panel=panel,size=size,seen=seen,left=left,wave=wave,n=len(ix),
                   ids=vecsha(ix),prev=digest_chain[0])
            line=json.dumps(q,sort_keys=True)
            f.write(line+'\n');f.flush()
            print(line,flush=True)
            r=json.loads(input())
            pred=np.asarray(r['pred'],dtype=np.int64)
            assert vecsha(pred)==r['sha'] and r['wave']==wave and r['ids']==q['ids']
            h=hashlib.sha256((line+r['sha']).encode()).hexdigest()
            f.write(json.dumps(dict(wave=wave,hash=h,grades=r['sha']),sort_keys=True)+'\n');f.flush()
            digest_chain[0]=h
            return pred
        final=stream(size,panel,send)
    print(json.dumps(dict(mode='stop',replay=digest(transcript),plan=final)),flush=True)


if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
