"""Describe which decisions were marked, and pair wins across fixed-count practice schedules."""
import sqlite3,sys,json,collections
import numpy as np
import report1160 as rr
import mix1160 as mm
from teacher1153 import sha,put,ROOT,Path,hx
def design(seed=115401):
    lock=json.loads(rr.s.LOCK.read_text())
    rows=rr.s.a.read('memory',lock['jobs']['memory'])
    policies={k:mm.choose(seed,k)[0]for k in ('hide','mix','show')}
    labels=[]
    for j in lock['common']:
        g=rows[j];ss=g['steps']
        valid=[i for i,t in enumerate(ss)if t['cmd']in t['menu']]
        for slot in range(8):
            i=valid[(2*slot+1)*len(valid)//16]
            t=ss[i]
            hist=[(x['cmd'],y['obs'])for x,y in zip(ss[:i],ss[1:i+1])]
            cue=rr.s.cue(ss[0]['obs'],hist)
            labels.append(dict(key=g['key']+'_'+str(slot),phase=t['phase'].split()[0],travel=t['cmd'].startswith('go to '),
                         initial=i==0,lookup=t['search'],match=t['search']and cue.endswith('try '+t['cmd'][6:]+'.')))
    assert len(labels)==1776
    result={}
    for k,mask in policies.items():
        result[k]={}
        for value in (False,True):
            part=[x for x in labels if mask[x['key']]==value]
            assert len(part)==888
            result[k]['on'if value else'off']=dict(n=len(part),**{t:sum(x[t]for x in part)for t in ('travel','initial','lookup','match')})
    return result
def run(tag):
    report=rr.summarize();meta,rows=rr.collect()
    assert set(report['runs'])==set(rows)
    ids={(r['m'],int(r['seed']),r['arm'],r['support']):j for j,r in meta.items()if r['mode']=='free'}
    by_seed={};pooled=[];unchanged=0
    for m,seed in sorted({k[:2]for k in ids}):
        js=[ids.get((m,seed,a,'none'))for a in ('hide','mix','show')]
        if not all(js):continue
        assert len({meta[j]['device']for j in js})==len({meta[j]['labels']for j in js})==1
        def read(j):
            x=json.loads((rr.s.OUT/j/'checked.json').read_text())
            return x['training']
        arms=[read(j)for j in js]
        assert len({t['stats']['out']for t in arms})==1
        assert all(t['counts']['cue']==888 for t in arms)
        mark=design(seed)
        for j,k in zip(js,('hide','mix','show')):
            blank=ids.get((m,seed,k+'blank','none'))
            if blank:
                t=read(blank)
                assert t['assignment']==read(j)['assignment']and t['labels']==read(j)['labels']
                unchanged+=1
            assert mark[k]['on']['match']==read(j)['counts']['matched_shown']
        starts=[[(t['key'],t['room'])for t in rows[j]]for j in js]
        assert starts.count(starts[0])==3
        vals=np.array([[int(t['win'])for t in rows[j]]for j in js])
        by_seed[m+'_'+str(seed)]=dict(ids=js,counts=mark,wins=vals.sum(1).tolist())
        if m=='o37':pooled.append(vals)
    # Preserve paired tasks across seeds, resampling run seeds as whole blocks.
    across={}
    if len(pooled)>=2:
        k=len(pooled);z=np.stack(pooled)
        rooms=sorted({r for _,r in starts[0]})
        assert all([t['key']for t in rows[x['ids'][0]]]==[i for i,_ in starts[0]]for x in by_seed.values())
        g=np.array([rooms.index(r)for _,r in starts[0]])
        rng=np.random.default_rng(1163)
        seedwt=rng.multinomial(k,[1/k]*k,10000)/k
        roomwt=rng.multinomial(len(rooms),[1/len(rooms)]*len(rooms),10000)[:,g]
        roomwt=roomwt/roomwt.sum(axis=1,keepdims=True)
        for label,i in [('hide_minus_mix',1),('hide_minus_show',2)]:
            diff=(z[:,0]-z[:,i])*100.
            samples=np.einsum('bs,bt,st->b',seedwt,roomwt,diff,optimize=True)
            across[label]=dict(mean=float(diff.mean()),seed_deltas=diff.mean(axis=1).tolist(),interval=np.percentile(samples,[2.5,97.5]).tolist())
    result=dict(by_seed=by_seed,pooled=across,blank_masks_checked=unchanged,source=sha(Path(__file__)),pairing=sha(Path(rr.__file__)))
    print(json.dumps(result))
    if tag:put(ROOT/'results/program/1160'/('placement_'+tag+'.json'),result)
if __name__=='__main__':run(sys.argv[1]if len(sys.argv)>1 else None)
