"""Full-corpus retrieval on the supplied personal agent requests. No external APIs."""
from cl_dolphin_audit import panel,tests,NAMES,OUT,META,PIN
from cl_delta import ROOT,sha
from cl_delta_report import DEST,save,grouped
from collections import Counter,defaultdict
import json,re,unicodedata,math
import numpy as np
RANKDIR=DEST/'dolphin_rank'
CUTOFFS=(1,3,5,8,10,16,32,64)
def tokenize(value):
    return re.findall(r'[a-z0-9]+',unicodedata.normalize('NFKC',value).casefold())
def fields(name):
    facts,msg=panel(name)
    ids=sorted(msg)
    records=[msg[k]for k in ids]
    # Unannotated user message text and original requests for retrieval.
    test=tests(name)
    queries=[row['test']for row in test]
    items=[row['id']for row in test]
    assert len(set(items))==len(queries)==200
    return ids,records,items,queries
def evaluate(name,alg,ids,items,ranking,logs):
    n=len(ids)
    assert ranking.shape==(200,n)
    assert np.all(np.sort(ranking,axis=1)==np.arange(n))
    facts,_=panel(name)
    for i,t in enumerate(tests(name)):
        assert t['id']==items[i]
        ref={j for k in t['load_bearing_facts']for j in facts[k]['source_session_ids']}
        selected=[j for j in ids if j in ref]
        assert selected and len(ref)==len(selected)
        order=np.empty(n,dtype=int);order[ranking[i]]=np.arange(1,n+1)
        ranks=sorted(int(order[ids.index(a)])for a in selected)
        d=dict(method=alg,person=name,case=items[i],sources=len(ranks),mrr=1/ranks[0],
            first=ranks[0],last=ranks[-1])
        for k in CUTOFFS:
            d[f'hit{k}']=int(ranks[0]<=k)
            d[f'all{k}']=int(ranks[-1]<=k)
            d[f'recall{k}']=sum(a<=k for a in ranks)/len(ranks)
        logs.append(d)
def report(logs,label):
    keys=['mrr']+[a+str(b)for b in CUTOFFS for a in ('hit','recall','all')]
    for suffix,group in [('cases',[]),('persona',['method','person']),('mean',['method'])]:
        rows=list(grouped(logs,group,keys))if group else logs
        save(RANKDIR/(label+'_'+suffix+'.csv'),rows)
        if group:
            for r in rows:
                print(r['method'],r.get('person','all'),*[round(100*r[t],2)for t in ['mrr','hit1','hit5','hit8','hit16','recall16','all16','hit64']])
def bm25(doc,qs):
    n=len(doc);lengths=[len(row)for row in doc];avg=np.mean(lengths)
    posts=defaultdict(list)
    for j,words in enumerate(doc):
        for word,ct in Counter(words).items():
            posts[word].append((j,2.5*ct/(ct+1.5*(.25+.75*len(words)/avg))))
    score=np.zeros((len(qs),n))
    for i,words in enumerate(qs):
        for word,ct in Counter(words).items():
            group=posts.get(word,())
            if not group:continue
            factor=ct*math.log1p((n-len(group)+.5)/(len(group)+.5))
            for j,b in group:score[i,j]+=factor*b
    for i in (0,9,72):
        for j in (1,17,203,score[i].argmax()):
            count=Counter(doc[j]);adjust=1.5*(.25+.75*len(doc[j])/avg)
            val=sum(math.log((n+1)/(len(posts[w])+.5))*count[w]*2.5/(count[w]+adjust)for w in qs[i] if w in count)
            assert abs(score[i,j]-val)<1e-6
    return score
def lexical():
    from sklearn.feature_extraction.text import TfidfVectorizer
    RANKDIR.mkdir(exist_ok=True)
    arrays={};logs=[]
    for name in NAMES:
        ids,docs,items,queries=fields(name)
        raw=list(map(tokenize,docs));q=list(map(tokenize,queries))
        print(name,'unique',len(set(docs)),len(ids),'length quintiles',np.percentile(list(map(len,raw)),[0,25,50,75,95,99,100]))
        vec=TfidfVectorizer(tokenizer=tokenize,lowercase=False,ngram_range=(1,2),token_pattern=None,sublinear_tf=True)
        dx=vec.fit_transform(docs);qx=vec.transform(queries)
        for alg,score in [('bm25',bm25(raw,q)),('tfidf',(qx@dx.T).toarray())]:
            ranking=np.argsort(-score,axis=1,kind='stable')
            evaluate(name,alg,ids,items,ranking,logs)
            arrays[name+'_'+alg]=ranking.astype(np.int16)
    f=RANKDIR/'lexical.npz';np.savez_compressed(f,**arrays)
    report(logs,'lexical')
    print('verified',len(logs),sha(f))
if __name__=='__main__':lexical()
