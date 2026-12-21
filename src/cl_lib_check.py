"""CPU unit and negative controls for 139 before any model use."""
from cl_lib import *
from cl_lib_score import *
import sys
if 'tok'in sys.argv:
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models/olmo1'),local_files_only=True,trust_remote_code=False)
    def enc(x):
        return tok(x,add_special_tokens=False,return_attention_mask=False).input_ids
items=examples()
print('support',len(items),Counter((x['lib'],x['direction'],x['index']==len(x['before'])) for x in items))
assert len({tuple(a) for x in items for a in (x['before'],x['after'])})==2*len(items)
assert all(v.isidentifier()for x in items for v in x['after'])
for s in SEEDS:
    va=split(s)
    assert set(x['api']for x in va['old']).isdisjoint(x['api']for x in va['new'])
    new={x['api']:x for x in va['new']}
    prior={x['api']:x for x in va['old']}
    t={}
    print('seed',s,'old',len(prior),'new',len(new))
    for c in COHORTS:
        a=test(s,c)
        t[c]=a
        assert len(a)==len(va[c])*10
        assert all(resolve(z['text'],tuple(x['archive']))==parse(z['y'])for x in va[c]for z in a if z['key']==x['api'])
        for i in range(0,len(a),5):
            d,l,h,o,v=a[i:i+5]
            assert l['text'].replace(' | ON',' | *').replace(' | OFF',' | *')==h['text'].replace(' | ON',' | *').replace(' | OFF',' | *')
            assert sum(x!=y for x,y in zip(l['text'].splitlines(),h['text'].splitlines()))==1
            assert h['text'].replace('\nMode: live','\nMode: audit')==v['text']
        perfect=report(a,[x['y']for x in a]);assert all(z['J']==1. for z in perfect.values())
        simple=report(a,[a[5*(j//5)]['y']for j in range(len(a))])
        assert simple['known_direct']['F']==0 and simple['new_resolve']['J']==1
        assert all(z['J']==0. for z in report(a,['*']*len(a)).values())
    logs={}
    for name in PLANS:
        rows,batch=stream(s,name)
        assert len(rows)==batch*W
        logs[name]=[rows[i:i+batch] for i in range(0,len(rows),batch)]
        if name in ('blank','other','generate','warm','mixed'):
            orig=rows if name=='warm'else [z for b in logs[name]for z in b[:B]]
            held={z['text']for z in t['old'if name=='warm'else'new']if z['view']!='default'}
            assert not any(z['text']in held for z in orig)
            print(name,fp(rows)[:12],Counter(z['view']for z in orig),len({z['key']for z in orig if z['view']=='change'}))
    a=logs['warm']
    mult=lambda z:Counter(fp(x)for block in z for x in block)
    for name in PLANS[1:]:
        assert all(all(x['key']in new for x in block[:B])for block in logs[name])
        assert mult([block[B:B*2]for block in logs[name]])==mult(a)
    n_drop=hits=0;keys=set()
    for p,q,m,g,u,v in zip(*(logs[name]for name in PLANS[1:])):
        assert p[B:]==q[B:]==m[B:]==g[B:2*B]==u[B:2*B]==v[B:2*B]
        assert q==g[:2*B]==u[:2*B]==v[:2*B] and v[2*B:]==q[:2]
        for w,z in zip(p[:B],q[:B]):
            assert w['y']==z['y'] and w['edition']==z['edition']and w['role']==z['role']and w['key']==z['key']
            assert not parse_question(w['text'])[2]
            assert all(c[0]in prior for c in parse_question(z['text'])[2])
        for w,z in zip(g[2*B:],u[2*B:]):
            assert w['text']==z['text']and w['y']!=z['y']
            x=new[w['key']]
            assert resolve(w['text'],parse(z['y']))==parse(w['y'])
            if len(parse(z['y']))>len(parse(w['y'])):n_drop+=1
            if parse(w['y'])==tuple(x['live']):
                hits+=1;keys.add(w['key']);assert x['direction']=='drop'
    print('audit accidental overlap',n_drop,hits,len(keys),'of',sum(x['direction']=='drop'for x in new.values()))
    if 'tok'in sys.argv:
        uniq=list({(x['text'],x['y'])for m in logs.values()for b in m for x in b}|{(x['text'],x['y'])for b in t.values()for x in b})
        prompts,answers=zip(*uniq)
        pp=enc(list(prompts));aa=enc([' '+v for v in answers]);both=enc([x+' '+y for x,y in uniq])
        assert all(p+a==b and tok.eos_token_id not in b for p,a,b in zip(pp,aa,both))
        assert max(map(len,aa))<96
        print('tokenization verified',len(uniq),max(map(len,pp)),max(map(len,aa))+1,max(map(len,both)))
print('pass')

