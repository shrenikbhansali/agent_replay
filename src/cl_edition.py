"""One recent update, identical across all dated editions. No parameters change during this test."""
from cl_directory_score import *
from functools import lru_cache
ED=(1,2,3)
CONTROLS=('warm','other','blank','permute','none','rollback','shuffle')
READERS=('direct','external','reviewonly','one','diff1','diff2','diff3','sheet1','sheet2','sheet3')

@lru_cache(None)
def timeline(s):
    original=test(s,3,4)
    result={}
    for t in ED:
        changed=[]
        for row in original:
            v=row['view'];x=population()[row['fact']]
            name,y,mode,cards=extract(row['text'])
            assert y==title(3)and x['value'][0]==name
            if v=='listed':
                assert cards[x['key']]==x['value'][3]
                cards[x['key']]=x['value'][t]
            answer=x['value'][4 if v=='change'else t]
            text=question(name,t,list(cards.items()),mode,row['template'])
            if v!='listed':
                assert text==row['text'].replace('\nEdition: '+title(3)+'\n','\nEdition: '+title(t)+'\n')
            changed.append(dict(row,t=t,text=text,y=answer))
        result[t]=changed
    assert result[3]==original
    return result

def decide(test,raw,mode,keys):
    """Guard without labels. Every decision only reads its own sheet and the requested blank(s)."""
    assert mode in READERS
    if mode=='direct':return raw[3].copy()
    rows=test[3]
    out=[]
    for i,r in enumerate(rows):
        pos=i-i%5
        prior=raw[3][pos]
        name,date,role,b=extract(r['text'])
        if not b or role=='archive':
            out.append(prior);continue
        if mode=='external':
            out.append(decisions([r['text']],prior,keys[i//10])[0]);continue
        if mode=='reviewonly':
            out.append(raw[3][i]);continue
        if mode=='one' or mode.startswith('diff') or mode.startswith('sheet'):
            j=1 if mode=='one'else int(mode[-1])
            # For the confirming list of edition 3 the contents CANNOT change with the header.
            # Read that input in the supplementary block when the date differs.
            a=raw[j][i]if i%5!=1 or j==3 else raw['extra'+str(j)][i//5]
            changed=norm(a)!=norm(raw[j][pos])
            listed=norm(a)in set(map(norm,b.values()))
            use=mode=='one'or(changed and (not mode.startswith('sheet')or listed))
            out.append(a if use else prior)
            continue
        raise ValueError(mode)
    return out

def queries(s):
    d=timeline(s)
    out={str(t):[r['text']for r in rows]for t,rows in d.items()}
    for t in (1,2):
        out['extra'+str(t)]=[r['text'].replace('\nEdition: '+title(3)+'\n','\nEdition: '+title(t)+'\n')for r in d[3][1::5]]
    return out

def check():
    assert len(population())==82
    for s in SEEDS:
        rows=timeline(s);q=queries(s)
        keys=[d['key']for d in population().values()]
        ideal={t:[r['y']for r in v]for t,v in rows.items()}
        ideal.update({'extra'+str(t):ideal[3][1::5]for t in (1,2)})
        for t in (1,2):
            for i,(before,now) in enumerate(zip(q[str(t)],q['3'])):
                if i%5==1:before=q['extra'+str(t)][i//5]
                assert before.replace('\nEdition: '+title(t)+'\n','\nEdition: '+title(3)+'\n')==now
                assert ideal[t][i]!=ideal[3][i]if i%5!=2 else ideal[t][i]==ideal[3][i]
        for policy in READERS:
            v=decide(rows,ideal,policy,keys)
            if policy!='one':assert v==ideal[3]
            else:assert all((a!=b)==(i%5==3)for i,(a,b)in enumerate(zip(v,ideal[3])))
        for j in (1,2):
            # A non-answer on an unrelated query triggers the basic difference rule,
            # whereas a membership requirement blocks it.
            wrong=ideal.copy()
            wrong[j]=list(ideal[j])
            wrong[j][3]='invalid output'
            assert decide(rows,wrong,'diff'+str(j),keys)[3]=='invalid output'
            assert decide(rows,wrong,'sheet'+str(j),keys)==ideal[3]
        print(s,fp(q),sum(map(len,q.values())))
if __name__=='__main__':check()
