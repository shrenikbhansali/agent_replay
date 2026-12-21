"""Build four panels, with all text processing local to the cluster."""
from wili import *
import csv,zipfile,itertools,sys
import scipy.sparse as sp
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
from sklearn.preprocessing import normalize
import stats_io as io


def lines(z,name):
    out=z.read(name).decode('utf-8').split('\n')
    if not out[-1]:out.pop()
    return [s.rstrip('\r') for s in out]


def key(s):
    return hashlib.sha256(s.encode('utf8')).hexdigest()


def charspace(train,codes,strings):
    vectorizer=HashingVectorizer(norm=None,alternate_sign=False,analyzer='char',ngram_range=(3,3),
        lowercase=True,n_features=2**18,dtype=np.float32)
    tf=TfidfTransformer(sublinear_tf=True)
    z=tf.fit_transform(vectorizer.transform(train))
    loc={tag:i for i,tag in enumerate(strings)}
    proj=sp.csr_matrix((np.ones(len(codes),dtype=np.float32),([loc[t] for t in codes],np.arange(len(codes)))),
                        shape=(len(strings),len(codes)))
    means=normalize(proj@z)
    cos=(means@means.T).toarray()
    candidates=sorted((-float(cos[i,j]),a,b) for i,a in enumerate(strings) for j,b in enumerate(strings) if i<j)
    opts={};members=[]
    rest=set(strings)
    for neg,a,b in candidates:
        if a in rest and b in rest:
            opts[a]=[b];opts[b]=[a];rest.difference_update([a,b])
            members.append([a,b,-neg])
            if len(rest)==3:break
    assert len(rest)==3
    for a in sorted(rest):opts[a]=sorted(rest-{a})
    assert set(opts)==set(strings)
    print('paired',len(members),'triple',sorted(rest),'median',np.median([x[2] for x in members]))
    return opts,members,vectorizer,tf,means


def main():
    protocol()
    with zipfile.ZipFile(ARCHIVE) as z:
        meta=list(csv.DictReader(lines(z,'labels.csv'),delimiter=';'))
        train,codes=lines(z,'x_train.txt'),lines(z,'y_train.txt')
        test,truth=lines(z,'x_test.txt'),lines(z,'y_test.txt')
    names={v['Label']:v['English'].strip() for v in meta}
    tags=sorted(names)
    print('rows',len(train),len(codes),len(test),len(truth),len(tags),flush=True)
    assert set(tags)==set(codes)==set(truth)
    assert len(tags)==len(set(names.values()))==235
    assert len(train)==len(codes)==len(test)==len(truth)==TOTAL
    trainkey={key(text) for text in train}
    testkey={key(text) for text in test}
    print('exact duplicates',len(train)-len(trainkey),len(test)-len(testkey),'overlap',len(trainkey&testkey))
    rng=np.random.default_rng([SEED,0])
    where=np.full(TOTAL,-1,dtype=int)
    truth=np.array(truth)
    for tag in tags:
        ix=rng.permutation(np.where(truth==tag)[0])
        assert len(ix)==500
        where[ix]=np.repeat(np.arange(len(TASKS)),125)
    assert min(where)>=0
    close,pairs,vectorizer,tf,means=charspace(train,codes,tags)
    rec=BASE/'choices.json'
    stamp(rec,dict(choices=close,pairs=pairs,names=names))
    raw=BASE/'inputs.jsonl.gz'
    rows=[];ids=[];keys=[];masks=[];meta_rows=[];past=set()
    labidx={t:i for i,t in enumerate(tags)}
    with gzip.open(raw,'xt',encoding='utf8',compresslevel=3) as f:
        for i,task in enumerate(TASKS):
            rng=np.random.default_rng([SEED,1,i])
            seq=np.flatnonzero(where==i)
            assert len(seq)==N
            start=len(ids)
            for pos in seq:
                t=truth[pos]
                if i==0:
                    labels=['English','Another language']
                    correct=int(t!='eng')
                    slots=['eng']
                else:
                    if i==2:
                        alt=close[t]
                        j=int(rng.integers(len(alt)))
                        slots=[t,alt[j]]
                    else:
                        target=labidx[t]
                        draws=rng.choice(len(tags)-1,size=1 if i==1 else 7,replace=False)
                        slots=[t]+[tags[int(k)+int(k>=target)] for k in draws]
                    rng.shuffle(slots)
                    labels=[names[q] for q in slots]
                    correct=slots.index(t)
                assert len(labels) in [2,8] and len(set(labels))==len(labels)
                ids.append(int(pos));keys.append(correct)
                masks.append([labidx[j] for j in slots]+[-1]*(8-len(slots)))
                print(json.dumps([len(ids)-1,test[pos],labels],ensure_ascii=False),file=f)
            split=[key(test[v]) for v in seq]
            counts=np.bincount(keys[start:],minlength=8)
            row=dict(task=i,name=task,n=len(split),unique=len(set(split)),duplicate=len(split)-len(set(split)),
                     train_overlap=sum(k in trainkey for k in split),earlier_overlap=sum(k in past for k in split),
                     always_majority_error=1-max(counts)/N,**{k:int(v) for k,v in zip(LETTERS,counts)})
            print(row);meta_rows.append(row);past.update(split)
        cal=np.random.default_rng([SEED,2]).permutation(len(train))
        chosen=[]
        for pos in cal:
            if key(train[pos]) in testkey:continue
            print(json.dumps([TOTAL+len(chosen),train[pos],['English','Another language']],ensure_ascii=False),file=f)
            chosen.append(int(pos))
            if len(chosen)==CAL:break
        assert len(chosen)==CAL
    assert len(set(ids))==len(keys)==TOTAL
    labels=BASE/'keys.npz'
    with labels.open('xb') as f:
        np.savez(f,y=np.array(keys,np.int16),id=np.array(ids),options=np.array(masks,np.int16),
            lang=truth[ids],cal=np.asarray(chosen))
    io.write('wili/source.csv',meta_rows)
    info=dict(plan=digest(NOTE),archive=digest(ARCHIVE),code=digest(__file__),settings=digest(ROOT/'src/wili.py'),
        inputs=digest(raw),choices=digest(rec),keys=digest(labels),info=meta_rows,train=len(train),test=len(test),
        sklearn=sklearn.__version__,train_dup=len(train)-len(trainkey),cross=len(trainkey&testkey),test_dup=len(test)-len(testkey))
    print('sealed',stamp(BASE/'inputs.json',info),flush=True)
    # Separate retrospective covariates. Classifier has no access to any LM outputs.
    indices=np.asarray(masks)
    values=[]
    for start in range(0,TOTAL,4096):
        v=tf.transform(vectorizer.transform(test[p] for p in ids[start:start+4096]))
        values.append((v@means.T).toarray())
    scores=np.vstack(values)
    pred=[];margin=[];grade_gap=[];conf=[]
    keys=np.asarray(keys)
    for t in range(4):
        sl=table(t)
        opts=indices[sl]
        if t==0:
            a=scores[sl,labidx['eng']]
            other=np.delete(scores[sl],labidx['eng'],axis=1)
            z=np.column_stack([a,other.max(axis=1)])
        else:
            z=np.take_along_axis(scores[sl],opts,axis=1)
            z[opts<0]=-np.inf
        pred.extend(np.argmax(z,axis=1))
        best=np.sort(z,axis=1)[:,-2:]
        margin.extend(best[:,1]-best[:,0]);conf.extend(best[:,1])
        tmp=z.copy()
        tmp[np.arange(N),keys[sl]]=-np.inf
        grade_gap.extend(z[np.arange(N),keys[sl]]-tmp.max(axis=1))
    proxy=BASE/'proxy.npz'
    assert len(pred)==TOTAL and np.isfinite(margin).all() and np.isfinite(grade_gap).all()
    with proxy.open('xb') as f:np.savez(f,pred=pred,margin=margin,conf=conf,gap=grade_gap)
    print('proxy',stamp(BASE/'proxy.json',dict(keys=digest(labels),file=digest(proxy),source=digest(__file__))))


if __name__=='__main__':main()
