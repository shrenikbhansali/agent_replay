"""HELM Lite: scope of eligible generators from the published metadata."""
from math import comb
import numpy as np
from rank2 import helm_panel as p,helm_assess as h
from rank2.expansion import token
from rank2.menu import offsets
from rank2.mt_eval import choose

N=31
K=10
RESTRICTED=np.array([m.partition('_')[0] in {'01-ai','meta','mistralai','tiiuae'} for m in p.h.MODELS])
assert RESTRICTED.shape==(N,) and RESTRICTED.sum()==K
TAGS=sorted(h.TAGS)
BANDS={'all':TAGS,'rm':p.REWARDS,'direct':p.DIRECT}

def fit(a,b,k,seq):
    # Frozen order for tiebreaks. Refit offsets separately using only the eligible roster.
    allowed=seq[RESTRICTED[seq]]
    rosters=dict(C=allowed,F=seq,top=seq[:K])
    vals={};pred={};slopes={}
    for tag in TAGS:
        for name,menu in rosters.items():
            base=name+'/'+tag
            train=a.scores[k][tag][:,menu]
            target=b.scores[k][tag][:,menu]
            vals[base]=menu[train.argmax(1)]
            pred[base]=menu[target.argmax(1)]
            if name!='top':
                left,s=offsets(train,train,a.y[k[0]][:,menu],a.w)
                right,t=offsets(train,target,a.y[k[0]][:,menu],a.w)
                assert s==t
                slopes[base]=s
                vals[base+'_offset']=menu[left.argmax(1)]
                pred[base+'_offset']=menu[right.argmax(1)]
    for name,menu in rosters.items():
        vals[name+'/H']=np.full(len(a.index),menu[0])
        pred[name+'/H']=np.full(len(b.index),menu[0])
    return vals,pred,slopes

def selection(a,actions,origin,tags):
    y=a.y[origin];i=np.arange(len(y))
    def best(roster):
        avg=[a.w@y[i,actions[roster+'/'+j]] for j in tags]
        return tags[int(choose(np.array(avg)))]
    return dict(C=best('C'),F=best('F'))

def rows(side,k,act,seq,choices):
    y=side.y[k[0]]
    i=np.arange(len(y));r={key:y[i,x] for key,x in act.items()}
    # Conditional rank probabilities use the same global priority for ties.
    w=np.array([comb(N-a-1,K-1)/comb(N,K) if N-a>=K else 0. for a in range(N)])
    assert abs(w.sum()-1)<1.e-13
    for tag in TAGS:
        order=seq[np.argsort(-side.scores[k][tag][:,seq],kind='stable',axis=1)]
        r['random/'+tag]=np.take_along_axis(y,order,axis=1)@w
        r['admit/'+tag]=r['F/'+tag]-r['C/'+tag]
        r['admit_offset/'+tag]=r['F/'+tag+'_offset']-r['C/'+tag+'_offset']
    r['admit/H']=r['F/H']-r['C/H']
    for menu,ix in [('C',seq[RESTRICTED[seq]]),('F',seq),('top',seq[:K])]:
        r[menu+'/oracle']=y[:,ix].max(1)
    for field,tags in BANDS.items():
        c=choices[field]['C'];f=choices[field]['F']
        cc,cf,fc,ff=[r[menu+'/'+tag] for menu in 'CF' for tag in (c,f)]
        v=(cc+ff)/2;u=(cf+fc)/2;d=fc-cc
        z=dict(C=cc,F=fc,adapt=ff,admission=d,reselect=ff-fc,reselect_before=cf-cc,
               net=ff-cc,matched=v,crossed=u,match_gain=v-u,
               changed=(act['C/'+c]!=act['F/'+c]).astype(float),
               wins=np.maximum(0,d),loss=np.maximum(0,-d),old_fixed=v-(cc+fc)/2,
               new_fixed=v-(cf+ff)/2,admit_top=fc-r['top/'+c],
               admit_random=fc-r['random/'+c],admit_minus_top=r['top/'+c]-cc,
               reselect_abs=np.abs(ff-fc),admission_abs=np.abs(d))
        assert np.allclose(z['admission']+z['reselect'],z['net'])
        assert np.allclose(2*z['match_gain'],z['reselect']-z['reselect_before'])
        for j in tags:z['vs_'+j]=v-(r['C/'+j]+r['F/'+j])/2
        r.update({field+'/'+name:v for name,v in z.items()})
    return r

def plan(a,b,primary):
    assert b.grades is None
    detail={};actions={};sel={}
    for k in p.SUITES:
        seq=np.asarray(primary['selection'][k[0]]['order'])
        train,target,slopes=fit(a,b,k,seq)
        if k[1]=='q':
            sel[k[0]]={field:selection(a,train,k[0],tags) for field,tags in BANDS.items()}
        out=rows(a,k,train,seq,sel[k[0]])
        detail[k]=dict(slopes=slopes,actions={t:token(v) for t,v in target.items()},
                 predicted={name:float(100*a.w@v) for name,v in out.items()})
        actions[k]=(target,seq)
    return dict(choices=sel,views=detail,restricted=np.flatnonzero(RESTRICTED).tolist()),actions

def readout(b,meta,data,w,d,intersection):
    views={}
    for k,(act,seq) in data.items():
        assert meta['views'][k]['actions']=={t:token(v) for t,v in act.items()}
        out=rows(b,k,act,seq,meta['choices'][k[0]])
        assert set(out)==set(meta['views'][k]['predicted'])
        stats=h.columns(out,w,d)
        worst={field:intersection({j:out[field+'/vs_'+j] for j in tags},w,d)
               for field,tags in BANDS.items()}
        for field in worst:
            assert worst[field]['point']<=stats[field+'/match_gain']['point']/2+1.e-8
        views[k]=dict(all=stats,worst=worst)
    return views
