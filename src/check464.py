"""Verify exact IDs and derive per-answer confidence and training-shift features."""
from archive464 import snap,dest,sha,read,write,SEEDS,ROOT,OUT
from conf464 import files,inputs,tag,args
from panelverify import tokenizer,verify_model
from pathlib import Path
import numpy as np,sys,os
def summarize(a):
    n,h,m,g,flip=a.T
    return [n.mean(),n.max(),np.quantile(n,.90),h.mean(),h.max(),m.mean(),m.min(),np.mean(m<.5)]
def check(s,jobids):
    d=dest(s)
    a=snap(s)
    ids=np.load(d/'prefix.npz')['ids'].tolist()
    full=[];proof=[];tok=tokenizer(s)
    assert len(jobids)==3
    for k,j in zip(SEEDS,jobids):
        r=ROOT/'runs'/(tag(s,k)+'_'+j)
        obj=read(r/'complete.json')
        assert obj['job']==j and read(r/'args.json')==vars(args(s,k))
        verify_model(tok,s,r,k)
        assert read(r/'hashes.json')=={p.name:sha(p)for p in files()}
        assert all(sha(r/'code'/p.name)==sha(p)for p in files())
        proof.append(dict(run=r.name,receipt=sha(r/'complete.json')))
        for v in 'DM':
            p,src,rows=inputs(s,v,k,tok)
            z=obj['arms'][v]
            assert z['proof']==src
            info={}
            for mode in ('base','current'):
                file=r/(v+'_'+mode+'.json')
                cost=z['cost'][mode]
                assert cost['digest']==sha(file)and cost['n']==len(rows)
                scores=read(file)
                assert list(scores)==[u for u,q,t in rows]
                assert set(scores)==set(ids)
                scores={u:np.array(x)for u,x in scores.items()}
                assert all(scores[u].shape==(len(t),5)for u,q,t in rows)
                total=np.concatenate(list(scores.values()))
                assert len(total)==cost['tokens']and np.all(total>=-1e-6)and np.isfinite(total).all()
                assert np.allclose(total.mean(0),cost['mean'])
                if mode=='current':assert np.mean(total[:,4])<.08
                print(s,k,v,mode,'mean nll, entropy, margin, delta, nonargmax',cost['mean'],flush=True)
                info[mode]=scores
            def feat(u):
                c=info['current'][u];b=info['base'][u]
                return [*summarize(c),*(np.array(summarize(c))-np.array(summarize(b))).tolist(),
                    np.mean(b[:,4]),np.mean(b[:,3]),np.max(b[:,3]),np.mean(b[:,0]>c[:,0])]
            full.append([feat(u) for u in ids])
    out=d/'confidence.npz'
    assert not out.exists()
    np.savez_compressed(out,ids=ids,P=full)
    print('done',write(d/'confidence.json',dict(code=sha(Path(__file__)),archive=sha(d/'archive.json'),parents=proof,digest=sha(out))))
if __name__=='__main__':check(sys.argv[1],sys.argv[2:])
