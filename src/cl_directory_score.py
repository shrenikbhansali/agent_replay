"""All registered responses, actual changes, and the two external resolvers."""
from cl_directory import *

SCORES=('D','listed','edited','other','review','F','R','J','switch','stale','review_live','default_wrong_unchanged')
def learned_lookup(s,stage,k):
    idx={};stored={}
    for t in range(1,stage+1):
        for x in plain(s,t,k):
            name,year,mode,cards=extract(x['text'])
            if mode=='key':
                assert idx.setdefault(name,x['y'])==x['y']
            elif not cards:assert stored.setdefault((year,name),x['y'])==x['y']
    assert len(idx)==82 and len(stored)==stage*82
    return idx,stored
def decisions(texts,prior,post):
    out=[]
    for text in texts:
        _,_,mode,cards=extract(text)
        g={norm(k):v for k,v in cards.items()}
        assert len(g)==len(cards)
        out.append(g.get(norm(post),prior)if mode=='live'else prior)
    return out
def scores(pred,truth):
    a,b,c,o,v=map(norm,pred)
    l,e=norm(truth[0]),norm(truth[2])
    assert l!=e
    d=a==l;listed=b==l;edited=c==e;other=o==l;review=v==l
    f=listed and edited;r=listed and other and review
    return dict(zip(SCORES,map(int,(d,listed,edited,other,review,f,r,d and f and r,b!=c,c==l,v==e,a==b==c and not d)),strict=True))
def items(rows,words,keys,memory=None):
    assert len(words)==len(rows)==10*len(keys)
    for i in range(0,len(rows),5):
        part=rows[i:i+5]
        text=[x['text']for x in part]
        truth=[x['y']for x in part]
        assert [z['view']for z in part]==list(VIEWS)
        name,year,_,_=extract(text[0])
        x=part[0]
        gold=population()[x['fact']]['key']
        modelkey=keys[i//10]
        w=words[i:i+5]
        systems=dict(direct=w,external=decisions(text,w[0],modelkey),goldkey=decisions(text,w[0],gold))
        if memory is not None:
            idx,stored=memory
            systems['log']=decisions(text,stored.get((year,name),''),idx[name])
        for typ,v in systems.items():
            score=scores(v,truth)
            if typ=='goldkey':assert score['J']==score['D']
            if typ=='log'and(year,name)in memory[1]:assert score['J']==1
            if typ=='external'and norm(modelkey)==norm(gold):assert score['J']==score['D']
            yield dict(fact=x['fact'],style=x['style'],system=typ,key_match=int(norm(gold)==norm(modelkey)),**score)
def report(rows,words,keys):
    a=defaultdict(list)
    for x in items(rows,words,keys):a[x['style']+'_'+x['system']].append(x)
    return {k:{m:float(np.mean([x[m]for x in group]))for m in ('key_match',*SCORES)}for k,group in a.items()}
def short(rec):
    return [round(100*rec['familiar_direct'][m],1)for m in ('key_match','D','F','R','J','edited')]+[round(100*rec['familiar_external']['J'],1)]

