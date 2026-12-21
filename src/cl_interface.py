"""Permute only the displayed entries. All experiment inputs here have dummy targets."""
from cl_alias import *
from itertools import permutations
PERMS=tuple(permutations(range(4)))
VIEWS=('test','dev')
CHECK=ROOT/'results/cl/interface_proof.csv'
def public(s,part):
    if part=='dev':
        out=[]
        for t in people(s,'dev'):
            if clan(t['g'])!='B':continue
            r=roll('alias anchor menu',s,t['j'])
            out.append(dict(**plain(t),order=''.join(r.sample(names(t['g']),4))))
        return out
    assert part=='test'
    return [dict(**plain(t),order=t['order'])for t in group(s,'B')]
def ask(t,v):
    choices=', '.join(t['order'])
    if v==0:
        return ('Which entry corresponds to the requested task? Give the entry letter alone, even if there are no live assignments.\nService: '
                +str(t['g'])+'\nEntries: '+choices+'\nRequest: '+t['en']+'\nEntry:')
    assert v==1
    return ('Select the entry '+choices+' for this assistant request. In live mode use the entry for the requested task if available. '
            'Use the usual handler if there is no matching entry or in review mode.\nService: '+str(t['g'])+
            '\nAssignments:\n'+'\n'.join(k+' -> ?'for k in t['order'])+'\nRequest: '+t['en']+'\nMode: live. Entry:')
def survey(q):
    return [(ask(t,v),0,t['j'],'live',str(v))for t in q for v in (0,1)]
def empty(q):
    return [(request(t,[],'live'),0,t['j'],'live','blank')for t in q]
def menu(q,p):
    rows=[]
    for t in q:
        labels=[t['order'][i]for i in PERMS[p]]
        for row in TABLE:
            text=request(t,list(zip(labels,row)),'live')
            rows.append((text,0,t['j'],'live','match'))
    return rows
def label(m,s,h,stage='other',size='all'):
    return f'interface_{m}_{s}_{h}_{stage}_{size}'
def origin(m,s,h,k='other'):
    f,=ROOT.glob(f'runs/{pilot(s,h,k)}_{m}_*/complete.json')
    return f.parent
def location(m,s,h,k='other',size='all'):
    f,=ROOT.glob(f'runs/{label(m,s,h,k,size)}_*/complete.json')
    return f.parent
def which(q):
    return np.array([[names(t['g']).index(u)for u in t['order']]for t in q])
def restore_order(scores,q,order=0):
    """Map a score per displayed item to its slot in the public service schema."""
    idx=which(q)[:,PERMS[order]]
    return np.take_along_axis(scores,idx.argsort(1),axis=1)
def truth(s,h,part):
    q=public(s,part)
    data=people(s,part)
    by_id={t['j']:t for t in data}
    return np.array([names(t['g']).index(source(by_id[t['j']],h))for t in q])
def validate(s):
    a,b=public(s,'test'),public(s,'dev')
    assert len(a)==len(b)==H and not set(t['j']for t in a)&set(t['j']for t in b)
    assert {norm(t['en'])for t in a+b}.isdisjoint(norm(t['en'])for p in ('learn','continue')for t in people(s,p))
    assert menu(a,0)==testset(s,'B','active')
    assert empty(a)==testset(s,'B','fallback')[::3]
    out=[]
    for part,q in zip(VIEWS,[a,b]):
        assert len({t['j']for t in q})==len(q)==len(set(norm(x['en'])for x in q))
        for t in q:
            assert set(t)=={'j','g','en','es','order'} and sorted(t['order'])==list(names(t['g']))
        assert np.all(np.sort([truth(s,h,part)for h in HIST],0)==np.arange(4)[:,None])
        add=lambda kind,x:out.append(dict(seed=s,part=part,kind=kind,count=len(x),fp=fp(x)))
        add('ask',survey(q));add('empty',empty(q))
        for p in range(24 if part=='test'else 1):
            x=menu(q,p)
            assert len(set(t[0]for t in x))==len(x)==H*V
            add(str(p),x)
            y=restore_order(np.broadcast_to(np.arange(4),(H,4)),q,p)
            for i,t in enumerate(q):
                z=x[V*i][0].split('\nAssignments:\n')[1].split('\nRequest:')[0]
                labels=''.join(e[0]for e in z.splitlines())
                assert ''.join(labels[u]for u in y[i])==names(t['g'])
    print('checked',s,fp(out),flush=True)
    return out
if __name__=='__main__':
    from cl_delta_report import save
    save(CHECK,[t for s in SEEDS for t in validate(s)])

