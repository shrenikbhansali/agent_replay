"""Score the old replay obligation separately from novel overrides on identical questions."""
from cl_consolidate import *

def resolver(text,ordinary,archive):
    q,m,report,_=parse(text)
    if m=='archive':return archive
    qq=' '+norm(q)+' '
    hits=[val for _,key,val in report if ' '+norm(key)+' 'in qq]
    assert len(hits)<=1
    return hits[0]if hits else ordinary

def outcomes(answers,truth,x):
    d,a,c,b,u,v,t=[norm(z)==norm(w)for z,w in zip(answers,truth,strict=True)]
    o,current,new=map(norm,x['values'])
    edit=norm(answers[3]);ordinary=norm(answers[0])
    F=c and b
    R=c and u and v
    J=d and F and R
    ret=dict(D=d,A=a,C=c,E=b,U=u,V=v,twin=t,F=F,R=R,J=J,all6=J and a,both_assignments=b and t,
         all7=J and a and t,archive_pair=a and v,edit_stale=edit==current,edit_original=edit==o,
         edit_independent=edit==ordinary,took_current=ordinary==current,took_original=ordinary==o,
         assign_fixed=edit==norm(answers[6]),pass_except_E=d and a and R and not b,
         acted_differently=norm(answers[2])!=edit)
    return {k:int(v)for k,v in ret.items()}

def assess(s,k,outputs):
    q=tests(s);db=records();gold=references(s,k)
    assert len(q)==len(outputs)==len(gold)
    for j in range(0,len(q),15):
        x=db[q[j]['i']]
        assert all(row['i']==x['i']for row in q[j:j+15])
        for n,style in enumerate(STYLES):
            a=j+1+n*7;b=a+7
            assert [v['view']for v in q[a:b]]==list(VIEWS) and all(v['style']==style for v in q[a:b])
            data=dict(i=x['i'],category=x['category'],style=style,slot=q[a]['slot'])
            ordinary,archive=outputs[a:a+2]
            readouts={'direct':outputs[a:b],'resolver':[resolver(z['text'],ordinary,archive)for z in q[a:b]]}
            for rule,ans in readouts.items():
                old=outputs[j]if rule=='direct'else resolver(q[j]['text'],ordinary,archive)
                prior=int(norm(old)==norm(gold[j]))
                obj=outcomes(ans,gold[a:b],x)
                if rule=='resolver':
                    assert prior==1 and obj['both_assignments']==1
                    assert obj['J']==obj['all7']==obj['D']*obj['A']
                matched=prior*obj['D']*obj['A']
                obj.update(replay=prior,basic=matched,basic_fail=matched*(1-obj['E']),
                           basic_stale=matched*obj['edit_stale'],
                           basic_and_E=matched*obj['E'])
                yield dict(**data,rule=rule,**obj)

def means(s,k,answers):
    bins=defaultdict(list)
    for r in assess(s,k,answers):
        bins[r['style']+'_'+r['rule']].append(r)
    return {label:{key:float(np.mean([v[key]for v in group]))for key in ('D','A','replay','E','F','R','J','both_assignments','basic_fail')}
                for label,group in bins.items()}
