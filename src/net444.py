"""Net service predictions after the pilot concludes and before any pending grades."""
from choose434 import ROOT,DIR,PRIMARY,prepare,group,name,file,key,storepath,sha,read,write,csvfile,proof,np
from split432 import SIZES,SEEDS
from service443 import score,rollout,fixed,Fraction
import os
FOLDER=DIR/'net444'
LOCK=FOLDER/'declared.json'
def pins():
    p=DIR/'elected.json';q=read(p)
    assert q['files']==proof()and q['csv']==sha(DIR/'decisions.csv')
    for s in SIZES:
        for k in SEEDS:assert q['hashes'][name(s,k,'all')]==sha(storepath(s,k,'all'))
    return {z.name:sha(z)for z in [p,ROOT/'notes'/'444_net_pre.md',ROOT/'src'/'net444.py',ROOT/'src'/'service443.py']}
def info(s,k):
    g=group(s,k,'all')
    z=read(file(s,k,'all'))['panels'][PRIMARY]
    scores,order,types,J,votes=prepare(g,z,False)
    dep=read(storepath(s,k,'all'))
    actions=dict(pilot=0,positive=int(sum(scores[J]>0)))
    for mode in ('line','flat'):
        r=dep[key(PRIMARY,mode)]
        switches=r['summary']['n']
        assert np.array_equal(np.isin(J,r['switch']),np.arange(len(J))<switches)
        assert sum(votes[:switches])==r['summary']['raw']
        actions[mode+'_raw']=switches
        actions[mode]=switches*r['summary']['affirm']
    return g,J,votes,actions
def predict(s,k):
    g,J,votes,actions=info(s,k)
    idx=np.where(g.idx<0,2,g.idx)
    out=[]
    for method,length in actions.items():
        z=score(idx,g.y,J,length)
        assert z['votes']==sum(votes[:length]) and z['D']==len(votes)
        out.append(dict(s=s,seed=k,policy=method,**z,
            lower_three=z['total']-rollout(len(J),Fraction(1,60)),
            lower_fixed=z['total']-fixed(len(J),length)if method in ('pilot','positive')else None))
    return out
def run():
    os.umask(0o077)
    checks=pins();FOLDER.mkdir(exist_ok=True)
    rows=[]
    for s in SIZES:
        for k in SEEDS:
            r=predict(s,k);rows.extend(r)
            x=next(t for t in r if t['policy']=='line')
            print('pending',s,k,x['pilot'],x['votes'],x['total'],x['lower'],flush=True)
    csvfile(FOLDER/'predictions.csv',rows)
    print('declared',write(LOCK,dict(inputs=checks,csv=sha(FOLDER/'predictions.csv'),rows=rows)))
if __name__=='__main__':run()
