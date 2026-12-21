"""389. Controlled memory experiments. No access to the unsubmitted verdicts."""
from streams import ROOT,HOME,read,write,sha,public,init,block,order,start,memory,assemble,apply,refit,trainrows,NS,uniform,serve,reduce_panel
from streams import args as earlier
import numpy as np
OUT=HOME/'teaching381'/'rare389'
ARMS=('separate','nested','blend')
def args(s,arm,seed):
    a=earlier(s,'paired',seed)
    assert arm in ARMS
    a.arm=arm
    return a
def take(a,r,U,obs,choice,judge,redirect=True):
    assert a.arm in ARMS and a.M<=a.W
    log=[];W=[];rescue=[];backup=[[],[]];feedback=[]
    for k,u in enumerate(order(a,r,U)):
        b=obs[u];s=choice[u]['inc']
        g=reduce_panel(b['eq'],s if s>=0 else None)
        assert s==g.inc
        if not g.m:
            log.append(dict(uid=u,m=0,send=-1,virtual=-1,grade=None,review=False,skip=False,live=[]))
            continue
        p=serve(g,a.alpha)
        q=uniform(a.seed,'virtual',u)
        j=min(g.m-1,int(np.searchsorted(p.cumsum(),q,side='right')))
        openW=len(W)<a.W
        openM=a.arm=='separate'and len(rescue)<a.M
        live=[bool(openW or (i!=0 and openM))for i in range(g.m)]
        skip=bool(redirect and j!=0 and not live[j])
        action=g.rep[0 if skip else j]
        y=int(judge(u,action));assert y in (0,1)
        if j==0:
            assert action==s
            feedback.append(dict(uid=u,obs=b,action=s,bit=y))
        if not skip and y and live[j]and uniform(a.seed,'approve',u)*p[j]<a.alpha:
            e=(k,u,b['docs'][action]['sql'])
            assert e[-1] is not None
            if openW:W.append(e)
            if j!=0:
                if len(rescue)<a.M:rescue.append(e)
            elif a.arm=='blend':
                assert openW
                backup[int(g.slot[0]==0)].append(e)
        log.append(dict(uid=u,m=g.m,send=action,virtual=g.rep[j],grade=y,review=j==0,skip=skip,live=live))
    M=(rescue+backup[0]+backup[1])[:a.M]
    assert len(W)<=a.W and len(M)<=a.M
    if a.arm!='separate':assert set(M)<=set(W)
    if a.arm=='blend':assert len(M)==min(a.M,len(W))
    def out(L):return [[u,t]for k,u,t in sorted(L)]
    return NS(W=out(W),M=out(M),H=feedback,log=log)
