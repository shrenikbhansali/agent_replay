"""Vary the identity field or its display order after the same historical damage."""
from cl_roleplay import *
import cl_roleplay as original_roles
VARIANTS=('tsteady','tshuffle','csteady','cshuffle','tsecond','cfirst')
PROOF=POOLDIR/'single_label_hashes.csv'
def reverse(txt):
    intro,a,b,rest=txt.split('\n',3)
    assert a.startswith('Traveler: ') and b.startswith('Coordinator: ')
    return '\n'.join((intro,b,a,rest))
@lru_cache(None)
def schedule(s,k):
    assert k in VARIANTS
    rows=[]
    source=third.synthetic(s,'steady')
    t_mix=original_roles.schedule(s,'traveler')
    c_mix=original_roles.schedule(s,'coordinator')
    for a,left,right in zip(source,t_mix,c_mix):
        q,y,u,d,t=a
        assert y==left[1]==right[1]
        noise=right[2];name=noise if k.endswith('shuffle')else u
        if k in ('tsecond','cfirst'):
            prior=left if k=='tsecond'else right
            rows.append((reverse(prior[0]),*prior[1:]))
        else:
            text=with_roles(q,name if k[0]=='t'else None,name if k[0]=='c'else None)
            rows.append((text,y,name,d,t))
    return rows
@lru_cache(None)
def imagined(s):
    examples=original_roles.imagined(s)[:]
    for q in original_roles.imagined(s):
        if q['view']in ('pair','swap'):
            examples.append(dict(q,request=reverse(q['request']),view='reverse_'+q['view']))
    for q in tests(s):
        if q['view']!='flex'or q['team']!='old':continue
        u=q['user']
        for tag,x,y in [('old_t',u,None),('old_c',None,u)]:
            examples.append(dict(user=u,partner=u,view=tag,flip=q['flip'],j=q['pair'],
                options=q['options'],domain=q['domain'],request=with_roles(q['request'],x,y),
                traveler=-1,coordinator=-1))
    assert len(examples)==5120
    return examples
def runlabel(m,s,h,k):
    if k not in VARIANTS:return prior.runlabel(m,s,h,k)
    return f'fieldlabel_{m}_{s}_{h}_{k}'
def locate(m,s,h,k):
    f,=ROOT.glob(f'runs/{runlabel(m,s,h,k)}_*/complete.json')
    return f.parent
def training(s,h,k):
    return schedule(s,k)if k in VARIANTS else prior.training(s,h,k)
def proof(s,h,k):
    if k not in VARIANTS:return prior.proof(s,h,k)
    a,=[t for t in csv.DictReader(open(PROOF))if int(t['seed'])==s and t['arm']==k]
    return a
