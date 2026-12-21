"""Challenge memory interpretations by predicting the earlier reply without the question."""
from cl_horizon import *
from cl_delta_report import save,DEST,grouped
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import scipy.sparse as sp
def format_counts(t):
    return [len(t),len(t.split()),len(t.splitlines()),sum(w.isupper() for w in t),
                sum(w.isdigit() for w in t),sum(not w.isascii() for w in t),
                sum(w.isspace() for w in t),*map(t.count,list('*#-+_,.:!?\'"=<>;()[]%/')+[chr(96),'\n\n','**','---','  ','://','...'])]
def gen(x):return x['user'].split('/')[0]
def margin(x):return ((x>0)+.5*(x==0))
def obtain(tr,te,mode):
    def texts(a):return [x[k]for k in ('old','new','foil')for x in a]
    t=texts(tr);n=len(tr)
    if mode in ('char','word'):
        f=TfidfVectorizer(analyzer=mode,ngram_range=(3,5)if mode=='char'else(1,2),min_df=2,sublinear_tf=True)
        f.fit(t[:2*n])
        process=lambda a:f.transform(texts(a))
    else:
        def encode(x):return np.array([format_counts(y) for y in x])
        f=StandardScaler(with_mean=False).fit(encode(t[:2*n]))
        process=lambda a:sp.csr_matrix(f.transform(encode(texts(a))))
    u=process(tr);v=process(te);m=len(te)
    d=u[:n]-u[n:2*n]
    alg=LogisticRegression(C=1,fit_intercept=False,solver='liblinear',max_iter=500)
    alg.fit(sp.vstack((d,-d)),np.repeat([1,0],n))
    assert alg.n_iter_.max()<500
    a=alg.decision_function(v)
    return [a[:m]-a[k*m:(k+1)*m] for k in (1,2)]
def audit():
    results=[]
    for seed in SEEDS:
        d=partition(seed)
        sources=sorted({gen(x)for x in d['old']})
        assert not set(x['user']for x in d['old'])&set(x['user']for x in d['new'])
        print(seed,Counter(gen(x)for x in d['new']))
        for excl in ['all',*(sources if len(sources)>1 else [])]:
            tr=[x['first']for x in d['old']if gen(x)!=excl]
            te=[(h,variant,gen(x),x['user'])for variant in ('first','extra')for x in d['new']
                             if (excl=='all'or gen(x)==excl)and(h:=x[variant])]
            target=[x[0]for x in te]
            if min(len(tr),len(te))<30:continue
            size=np.array([[len(h[k])for h in target]for k in ('old','new','foil')])
            outputs={k:obtain(tr,target,k)for k in ('char','word','format')}
            outputs['short']=[size[1]-size[0],size[2]-size[0]]
            for i,k in enumerate(['new','foil']):
                for v in ('first','extra'):
                    use=np.array([x[1]==v for x in te])
                    if use.sum()<1:continue
                    results.append(dict(seed=seed,test=excl,variant=v,against=k,ntrain=len(tr),ntest=use.sum(),
                            nu=len(set(z[3]for z,ok in zip(te,use)if ok)),old_chars=size[0,use].mean(),
                            target_chars=size[i+1,use].mean(),**{m:margin(y[i][use]).mean()for m,y in outputs.items()}))
    out=DEST/'personal'
    save(out/'style.csv',results)
    means=list(grouped(results,['test','variant','against'],['ntest','old_chars','target_chars','word','char','format','short'],True))
    save(out/'style_means.csv',means)
    for r in means:
        if r['against']=='new'or r['test']=='all':
            print(r['test'],r['variant'],r['against'],round(r['ntest']),round(r['old_chars']),round(r['target_chars']),
                     *(round(100*r[k],1) for k in ('word','char','format','short')))
if __name__=='__main__':audit()
