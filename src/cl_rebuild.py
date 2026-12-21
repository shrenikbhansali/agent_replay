"""Table induction from one reader's current actions. Never reads historical examples or evaluation labels."""
from itertools import permutations
import json
import numpy as np

CANDIDATE=np.array(list(permutations(range(4))),dtype=int)
ROW=np.arange(4)
def centered(z):
    return z-z.mean(-1,keepdims=True)
def normalized(z):
    z=centered(np.asarray(z,dtype='float64'))
    return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)
def utility(weight):
    assert weight.shape==(4,4)and np.isfinite(weight).all()
    return np.round(weight[ROW[None],CANDIDATE].sum(1),9)
def choose(score,unique=True):
    if unique:return CANDIDATE[utility(score).argmax()].copy()
    return np.round(score,9).argmax(1)
def prior(weight):
    w=centered(np.asarray(weight,dtype=np.float64))
    w=w/max(float(np.sqrt(np.sum(w**2,axis=1).mean())),1e-12)
    u=2*utility(w)
    y=np.exp(u-u.max())
    return .95*y/y.sum()+.05/24
def fit(items,tasks,evidence,n):
    assert evidence.shape==(len(items),4)
    index={t:[i for i,u in enumerate(items)if u==t][:n]for t in tasks}
    assert len(index)==4 and all(len(v)==n for v in index.values())
    mat=np.vstack([evidence[index[t]].mean(0)for t in tasks])
    return mat
def export(service,tasks,names,key):
    assert len(set(tasks))==len(set(names))==len(key)==4
    assert all(0<=int(i)<4 for i in key)
    record=dict(service=int(service),entries={task:names[int(i)]for task,i in zip(tasks,key)})
    return json.dumps(record,sort_keys=True,separators=(',',':'),ensure_ascii=False)
class Policy:
    def __init__(self,manifest):
        data=json.loads(manifest)
        assert set(data)=={'service','entries'}
        self.service=data['service'];self.entries=data['entries']
        assert len(self.entries)==4 and all(isinstance(x,str)and len(x)==1 for x in self.entries.values())
    def act(self,service,task,mode,board,default):
        if self.service!=service or mode!='live':return default
        return board.get(self.entries[task],default)
def task_classifier(dev_text,dev_labels,dev_states,test_text,test_states):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    from sklearn.preprocessing import normalize
    from scipy.sparse import hstack
    assert len(dev_text)==len(dev_labels)==len(dev_states)
    assert len(test_text)==len(test_states)
    families=[TfidfVectorizer(analyzer=a,ngram_range=n,lowercase=True,sublinear_tf=True)
              for a,n in [('word',(1,2)),('char_wb',(3,5))]]
    tr=normalize(hstack([v.fit_transform(dev_text)for v in families]))
    te=normalize(hstack([v.transform(test_text)for v in families]))
    def svm(x,y):
        return LinearSVC(C=1,max_iter=10000,random_state=0).fit(x,dev_labels).predict(y)
    pred={'words':svm(tr,te)}
    avg=dev_states.mean(0,dtype=np.float64)
    tr=normalize(dev_states-avg);te=normalize(test_states-avg)
    pred['state']=svm(tr,te)
    known=sorted(set(dev_labels))
    means=normalize(np.stack([tr[dev_labels==topic].mean(0)for topic in known]))
    pred['centroid']=np.array(known)[(te@means.T).argmax(1)]
    return pred
class Survivor:
    """Update via a single bit. Scores of other models and private labels are never observed."""
    def __init__(self,weights):
        w=np.asarray(weights,dtype=float)
        assert w.shape==(24,)and w.min()>=0 and abs(w.sum()-1.)<1e-8
        self.w=w.copy()
        self.previous=None
        self.mistakes=0
        self.turn=0
        self.revisions=0
    def decide(self,task_index,board):
        assert self.previous is None and 0<=task_index<4
        assert board.shape==(4,)and min(board)>=0 and max(board)<3
        actions=board[CANDIDATE[:,task_index]]
        vote=np.bincount(actions,weights=self.w,minlength=3)
        chosen=int(vote.argmax())
        assert vote[chosen]+1e-12>=self.w.sum()/3
        self.previous=actions==chosen
        return chosen
    def feedback(self,ok):
        assert self.previous is not None
        old=self.w.argmax()
        z=self.w.sum()
        self.w[self.previous!=bool(ok)]=0.
        assert self.w.sum()>0
        if not ok:
            self.mistakes+=1
            assert self.w.sum()<=z*(2/3)+1e-12
        self.turn+=1
        self.revisions+=int(self.w.argmax()!=old)
        self.previous=None
    def status(self):
        return dict(errors=self.mistakes,revision=self.revisions,
                    size=int(np.count_nonzero(self.w)),remaining=float(self.w.sum()),choice=int(self.w.argmax()))
def play(task,menu,true,prior_weights,trace=False):
    """Simulator owns targets. Agent sees only schema, public task, menu and one success bit."""
    policy=Survivor(prior_weights)
    trueid,=np.flatnonzero((CANDIDATE==true).all(1))
    assert len(task)==len(menu)and prior_weights[trueid]>0
    fixed=CANDIDATE[prior_weights.argmax()]
    until=0 if np.count_nonzero(prior_weights)==1 else None
    misses=0;log=[];summary={}
    for t,(i,board)in enumerate(zip(task,menu),1):
        picked=policy.decide(i,board)
        right=board[true[i]]
        ok=picked==right
        misses+=int(board[fixed[i]]!=right)
        before=policy.w.argmax()
        policy.feedback(ok)
        assert policy.w[trueid]>0
        if trace:log.append(dict(t=t,task=int(i),menu=board.tolist(),action=picked,ok=int(ok),before=int(before),**policy.status()))
        if until is None and np.count_nonzero(policy.w)==1:until=t
        if t in (1,2,4,8,16,32,64,128):summary['mistakes'+str(t)]=policy.mistakes
        if until is not None and not trace:
            late=menu[t:]
            rows=np.arange(len(late))
            misses+=int((late[rows,fixed[task[t:]]]!=late[rows,true[task[t:]]]).sum())
            for a in (1,2,4,8,16,32,64,128):
                if t<a<=len(task):summary['mistakes'+str(a)]=policy.mistakes
            break
    lim=np.log(1/prior_weights[trueid])/np.log(1.5)
    assert policy.mistakes<=lim+1e-8
    state=policy.status()
    outcome=dict(mistakes=policy.mistakes,static_errors=misses,first=1-summary['mistakes1'],
              turns=len(task)if until is None else until,identified=int(until is not None),
              n_active=state['size'],revisions=policy.revisions,prior_true=float(prior_weights[trueid]),
              bound=float(lim),max_correct=int(state['choice']==trueid),**summary)
    return outcome,log
def test():
    rng=np.random.default_rng(171)
    q=np.tile(np.arange(4),32)
    menu=rng.integers(3,size=(128,4))
    for col in CANDIDATE:
        strength=np.eye(4)[col]
        assert np.all(choose(strength)==col)
        assert np.all(choose(np.tile(7.,(4,4)))==np.arange(4))
        pol=Policy(export(2,('a','b','c','d'),"JKLM",col))
        for i,c in enumerate(col):
            assert pol.act(2,'abcd'[i],'live',dict(zip('JKLM',range(4))),-1)==c
            assert pol.act(2,'abcd'[i],'review',dict(zip('JKLM',range(4))),-1)==-1
        for mat in [np.zeros((4,4)),strength,-strength,rng.normal(size=(4,4))]:
            w=prior(mat)
            assert w.min()>=1/480 and w.sum()<1.0000001
            for _ in range(2):
                rng.shuffle(q)
                x,_=play(q,menu,col,w)
                y,trace=play(q,menu,col,w,True)
                assert x==y and len(trace)==128
        if col[0]==0:
            print('checked',col,flush=True)
    print('All 24 permutations verified under 4 prior families, feedback and exact execution.')
if __name__=='__main__':test()
