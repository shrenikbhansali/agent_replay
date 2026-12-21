"""417. Freeze recovery calls and exact token charges using the old probe commitments."""
import numpy as np,sys,collections
from types import SimpleNamespace as NS
from measure416 import ROOT,HOME,seeds,sha,read,write,panel
from versiontests import possibilities
DEST=HOME/'fallback417'
def dest(s,k):return DEST/f'policy_{s}_{k}.json'
def manifest(s,k):
    d=panel(s,k).parent
    return d/(f'verified413_{s}_{k}.json'if s=='13'else f'verified380_{s}.json'if k==3731 else f'verified390_{s}_{k}.json')
def source(s,k):
    d=panel(s,k)
    f=[manifest(s,k),d/'public.json',d/'policy.json',ROOT/'notes'/'417_fallback_pre.md']
    f.extend([ROOT/'src'/(a+'.py')for a in ('decide417','measure416','versiontests','solver_data')])
    return {p.name:sha(p)for p in f}
def build(s,k):
    w=manifest(s,k);d=panel(s,k);body=read(w)['records'];a=read(d/'public.json');z=read(d/'policy.json')
    assert sha(w)==a['inputs'][w.name]and a['inputs']==z['inputs']and z['data']==sha(d/'public.json')
    ids=a['probe']+a['dev'];n=len(a['probe']);keys=a['keys']
    assert len(ids)==2680 and n==1436 and len(set(ids))==len(ids)
    raw=[v+'.'+g for v in 'DM'for g in 'DMXGABCE'];idx={g:keys.index(g)for g in raw}
    take=list(idx.values())+[-1]
    eq=np.array([a['obs'][u]['eq']for u in ids])[:,:,take]
    valid=eq[:,0,:-1]>=0
    t=possibilities(eq[:n],a['y'])
    charge=np.array([[[body[g][u][q]for q in ('inp','out')]for g in raw]for u in ids])
    assert charge.min()>0
    pick={};columns={};ii=np.arange(len(ids))
    for v in 'DM':
        for g in ('DMX','DAB','MCE','DMG'):
            name=v+'_'+g
            rule=z['panels'][name]
            assert rule['keys']==[v+'.'+l for l in g]
            cols=[raw.index(b)for b in rule['keys']]
            selected=np.array(cols)[rule['choices']['set']]
            assert np.array_equal(valid[ii,selected],valid[:,cols].any(1))
            pick[name]=selected;columns[name]=cols
    for j,v in enumerate(raw):pick[v]=np.full(len(ids),j,int);columns[v]=[j]
    keep={};tuning={};test=ii>=n
    def seal(tag,choice,mask):
        assert (mask[ii,choice]).all()and tag not in keep
        assert np.all(mask.sum(1)>=3)
        assert np.all(valid[ii,choice]==(mask&valid).any(1))
        keep[tag]=dict(choice=choice[test].tolist(),q=mask[test].sum(1).tolist(),
            cost=np.einsum('nu,nui->ni',mask[test],charge[test]).tolist())
    def cascade(tag,steps):
        q=np.zeros_like(valid)
        choice=np.full(len(ids),-1,int)
        active=np.ones(len(ids),bool)
        for name in steps:
            q[np.ix_(active,columns[name])]=True
            choice[active]=pick[name][active]
            active &= ~valid[ii,pick[name]]
        seal(tag,choice,q)
    for v,other in [('D','M'),('M','D')]:
        base=v+'_DMX';tag=v+'/'
        cascade(tag+'base',[base])
        for w in (v,other):
            for g in ('DMX','DAB','MCE','DMG'):
                name=w+'_'+g
                if name!=base:cascade(tag+'panel/'+name,[base,name])
        cascade(tag+'all',[base,other+'_DMX',v+'_MCE',other+'_MCE'])
        cascade(tag+'ours',[base]+[v+'.'+g for g in 'GABCE'])
        cascade(tag+'theirs',[base]+[other+'.'+g for g in 'DMXGABCE'])
        first,second,x=columns[base]
        trigger=~valid[:,[first,second]].any(1)
        candidates=[g for g in raw if g not in (v+'.D',v+'.M')]
        measure={}
        for g in candidates:
            j=raw.index(g)
            if j!=x:cascade(tag+'extra/'+g,[base,g])
            hit=trigger[:n]
            assert np.all(t.diff[hit,x,x]==0)
            measure[g]=dict(approved=int(t.lo[hit,j].sum()),guaranteed=int(-t.diff[hit,x,j].sum()),
                  tokens=int(charge[:n][hit,j].sum()),valid=int(valid[:n][hit,j].sum()))
        def replace(suffix,g):
            idx=raw.index(g);q=np.zeros_like(valid)
            q[:,[first,second]]=True
            q[~trigger,x]=True;q[trigger,idx]=True
            assert np.all(q.sum(1)==3)
            y=np.where(trigger,idx,pick[base])
            if idx==x:assert np.array_equal(valid[ii,y],valid[ii,pick[base]])
            seal(tag+'third/'+suffix,y,q)
        for g in candidates:replace(g,g)
        tuned={}
        for label in ('approved','guaranteed'):
            g=min(measure,key=lambda h:(-measure[h][label],measure[h]['tokens'],h))
            replace(label,g);tuned[label]=g
        tuning[v]=dict(choices=tuned,score=measure,probe=int(hit.sum()),dev=int(trigger[n:].sum()))
        print('tuning',s,k,v,tuning[v]['probe'],tuning[v]['dev'],tuned,flush=True)
    return dict(inputs=source(s,k),names=raw,dev=ids[n:],tuning=tuning,agents=keep)
def run(s):
    DEST.mkdir(exist_ok=True)
    for k in seeds(s):
        p=dest(s,k);a=build(s,k)
        print('frozen',s,k,write(p,a))
if __name__=='__main__':run(sys.argv[1])
