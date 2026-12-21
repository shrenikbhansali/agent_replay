"""Independent validation of the entire replay log against archive and update semantics."""
from cl_consolidate import *
from cl_delta_report import save,DEST
import re
def same_tokens(s):
    from transformers import AutoTokenizer
    # Both OLMo model sizes are checked against the actual strings before any model is used.
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/s),local_files_only=True,trust_remote_code=False)
    def encoder(strings):
        return tok(strings,add_special_tokens=False,return_attention_mask=False).input_ids
    def checker(a,b,k):
        assert len(a)==len(b)
        n=0;d=0
        for j in range(0,len(a),1000):
            aa=a[j:j+1000];bb=b[j:j+1000]
            select=[(x,y)for x,y in zip(aa,bb)if x[0]!=y[0]]
            if select:
                p,q=[encoder([x[w][0]for x in select])for w in (0,1)]
                for u,v in zip(p,q):
                    n+=1;d+=int(sorted(u)!=sorted(v))
        print('tokens',s,k,n,'changed',d,'different token multisets',flush=True)
        if k in ('swap','fixed','few','order'):assert d==0
    return checker

def exercise(s):
    db=records()
    assert len(db)==256 and len(set(v['key']for v in db.values()))==256
    names={subject_q(x):x for x in db.values()}
    assert len(names)==256
    vals={norm(b)for x in db.values()for b in x['values']}
    assert len(vals)==768
    future={norm(x['values'][2])for x in db.values()}
    fragments={w for x in db.values()for w in [x['key'],*x['values'][:2],subject_q(x)]}
    fragments.update(INSTRUCTIONS)
    fragments.update(REL.values())
    fragments.update(['is','(none)','Question','Reports','Mode','current','archive','Answer'])
    assert not any(' '+a+' 'in ' '+norm(b)+' 'for a in future for b in fragments)
    print('validated',s,fp(tests(s)),len(tests(s)))
    order,few=schedule(s)
    assert sorted(order)==list(range(N))and len(few)==N//8
    orig=stream(s,'warm');comp=stream(s,'literal')
    check=Counter(x for x,y in orig)
    assert check==Counter(x for x,y in comp)
    assert len(orig)==N*B and len(tests(s))==15*len(db)
    skills=[];caps=Counter()
    for k in ('warm',*ARMS):
        rows=stream(s,k)
        counts=Counter()
        for t in range(N):
            a,b=t*B,(t+1)*B
            j=t if k=='warm'else order[t]
            old=orig[B*j:B*(j+1)]
            literal=comp[a:b]
            items=rows[a:b]
            assert len(items)==B
            if k in ('swap','literal','order','fixed','few','remove'):
                assert Counter(x[1]for x in items)==Counter(x[1]for x in literal)
            if k in ('warm','freeze'):assert old==items
            if k in ('swap','fixed','order','literal','few'):
                assert sum(w!=v for(w,_),(v,_)in zip(items,literal))==(8 if k in ('swap','fixed','order')or(k=='few'and j in few)else 0)
            if k=='few'and j not in few:assert items==literal
            qs=Counter()
            for rank,((text,y),(text0,y0))in enumerate(zip(items,old)):
                q,m,r,w=parse(text)
                q0,m0,r0,w0=parse(text0)
                assert text==prompt(q,m,r,w)
                assert(q,m,w)==(q0,m0,w0)
                x=names[q];o,c,e=x['values'];h=x['key']
                matches={a:v for g,a,v in r}
                prior={a:v for g,a,v in r0}
                assert y0==(o if m=='archive'else prior.get(h,o))
                if h not in prior:assert r==r0
                if r:assert all(g==x['category']and a in keydict and keydict[a]['category']==g for g,a,v in r)
                if r0 and h in prior:
                    assert prior[h]==c
                    if k in ('swap','fixed','order','few'):
                        assert set(prior)==set(matches)
                        assert sorted(prior.values())==sorted(matches.values())
                    if k=='order':assert dict(prior)==matches
                    if k=='remove':assert not matches
                    if k in ('swap','fixed','corpus')or(k=='few'and j in few):
                        assert all(matches[a]!=prior[a]for a in prior)
                    if k=='corpus':assert not set(matches.values())&set(prior.values())
                    if k=='rollback':assert matches[h]==o
                    if k=='future':assert matches[h]==e
                    if m=='current' and y!=c and k=='few':caps[h]+=1
                current=o if k in ('warm','freeze')else c
                goal=o if m=='archive'else matches.get(h,current)
                if goal!=y:assert k=='fixed'and h in matches and m=='current'and y==c
                if m=='current' and y!=current:counts['informative']+=1
                if m=='current' and y!=c:counts['different']+=1
                counts['invalid']+=int(goal!=y)
                counts['texts']+=int(text!=text0)
                counts['labels']+=int(y!=y0)
                if k!='future':
                    assert norm(y)not in future and not any(v in evalues for v in matches.values())
                qs[q]+=1
            assert len(qs)==4 and set(qs.values())=={5}
        assert counts['invalid']==(4*N if k=='fixed'else 0)
        assert counts['informative']==dict(swap=4096,corpus=4096,warm=4096,freeze=4096,rollback=4096,future=4096,few=512).get(k,0)
        skills.append(dict(seed=s,method=k,sha=fp(rows),**{q:counts[q]for q in ('informative','different','invalid','texts','labels')}))
        print('ok',s,k,list(skills[-1].values())[3:],flush=True)
    print('few',s,Counter(caps[h]for h in keydict))
    past=set(orig)
    for j in range(0,len(tests(s)),15):
        v=tests(s)[j:j+15];i=v[0]['i'];x=db[i]
        o,c,e=x['values'];h=x['key']
        assert(v[0]['text'],v[0]['y'])in past and v[0]['y']==c
        for part in (v[1:8],v[8:]):
            assert [r['view']for r in part]==list(VIEWS)
            d=[]
            for r0 in part:
                q,m,r,w=parse(r0['text'])
                assert q==subject_q(x) and x['key']in q
                matches={a:v for g,a,v in r};d.append(matches)
                assert r0['y']==(o if m=='archive'else matches.get(h,c))
                if m=='current'and r0['view']in ('listed','edited','twin'):
                    assert list(matches)[r0['slot']]==h
                found=[k for k in matches if ' '+norm(k)+' 'in' '+norm(q)+' ']
                assert found==([h]if h in matches else [])
            assert d[2][h]==c and d[3][h]==e and d[5]==d[3]
            assert h not in d[4]
            assert list(d[2])==list(d[3])==list(d[6])
            assert all(d[2][k]==d[3][k]for k in d[3]if k!=h)
            assert sorted(d[3].values())==sorted(d[6].values()) and all(d[3][k]!=d[6][k]for k in d[3])
    return skills
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:
        for m in sys.argv[1:]:
            verify=same_tokens(m)
            for s in SEEDS:
                a=stream(s,'literal')
                for k in ('swap','order'):verify(a,stream(s,k),k)
    else:
        keydict={v['key']:v for v in records().values()}
        evalues={v['values'][2] for v in records().values()}
        rows=[]
        for s in SEEDS:
            rows+=exercise(s)
            save(DEST/'consolidate_check.csv',rows)
        print('complete',len(rows))
