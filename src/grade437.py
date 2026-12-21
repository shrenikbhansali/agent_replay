"""Grade the fixed ALFWorld deployments. Never read these grades to fit a policy."""
from trial437 import *
from choose437 import inputs,decisions,marks,votes
from execute437 import sealed,boards,output,index
from collections import defaultdict,Counter
import csv
def pwrite(p,records):
    import io
    z=io.StringIO()
    f=csv.DictWriter(z,list(records[0]),lineterminator='\n')
    f.writeheader();f.writerows(records)
    blob=z.getvalue().encode()
    if p.exists():assert blob==p.read_bytes()
    else:p.write_bytes(blob)
    return sha(p)
def verify():
    q,t,A,ledger=inputs()
    x=read(SELECTED)
    assert x['inputs']==ledger and x['order']==sha(SCORES)and x['code']==marks()
    assert x['records']==decisions(q,t,A)
    m=sealed()
    assert m['sessions']==[sha(output(i))for i in range(N)]
    raw=boards()
    for r,a in enumerate(A):
        assert release(r)=={u:raw[u][b]for u,b in zip(q['trial'],a)if b<POST and raw[u][b]['status']['win']}
    ids=t['ids']
    Y=np.asarray([[int(z['status']['win'])for z in raw[u]]for u in ids],int)
    expense=np.asarray([[int(z['status']['commands'])for z in raw[u]]for u in ids],int)
    keys=index()
    rooms=[keys[u]['scene']for u in ids]
    n=len(q['trial']);assert not set(rooms[:n])&set(rooms[n:])
    assert len(set(rooms[:n]))==68 and len(set(rooms[n:]))==22
    return NS(q=q,ids=ids,n=n,rooms=rooms,A=np.asarray(A),Y=Y,cost=expense,orders=t['ranking'],dec=x['records'])
def stats(x,r,m,d):
    ref=m['ref'];a=x.A[r];n=x.n
    done=a!=POST;pend=~done;rows=np.arange(n);allrows=np.arange(len(x.ids))
    yt=x.Y[:n];ct=x.cost[:n];future=x.Y[n:]
    jobs=int(done.sum());k=int(pend.sum())
    paid=int(yt[done,a[done]].sum())
    fees=int(ct[done,a[done]].sum())
    refsolved=int(yt[pend,ref].sum())
    ids=list(range(n))
    options=np.array(m['alt'])
    aliases=np.asarray(m['alias'],bool)
    # Exact prescreened aliases are observationally equivalent under the common seed.
    assert (x.Y[aliases,ref]==x.Y[aliases,options[aliases]]).all()
    assert (x.cost[aliases,ref]==x.cost[aliases,options[aliases]]).all()
    order=np.array(m['trial'],int);dev=np.array(m['dev'],int)
    change=pend[order]*(yt[order,options[order]]-yt[order,ref])
    oracle=int(np.r_[0,np.cumsum(change)].max())
    result=[];hold={}
    def grade(tag,policy,info=None):
        b=policy[:n];sel=policy[n:]
        ret=yt[rows,b]
        submit=np.where(done,a,b)
        win=yt[rows,submit]
        delta=(ret-yt[:,ref])*pend
        gain=int(delta.sum());count=int(((b!=ref)&pend).sum());attempted=int(win.sum())
        assert attempted==paid+refsolved+gain
        u=np.arange(len(sel))
        transfer=future[u,sel]
        hold[tag]=transfer
        vals=dict(r=r,ref=LABEL[ref],policy=tag,attempted=jobs,winners=paid,remaining=k,
            helped=int((delta>0).sum()),hurt=int((delta<0).sum()),changed=count,reference_pending=refsolved,
            served_pending=int(ret[pend].sum()),gain=gain,oracle=oracle,service=attempted,
            service_rate=attempted/n,commands=int(ct[rows,submit].sum()),pilot_commands=fees,
            old=int((b[pend]==0).sum()),joint=int((b[pend]==1).sum()),dense=int((b[pend]==2).sum()),
            transfers=int(transfer.sum()),transfer=float(transfer.mean()),transfer_commands=int(x.cost[n:][u,sel].sum()),
            transfer_changed=int((sel!=ref).sum()),delta_transfer=float((transfer-future[:,ref]).mean()),
            population='',k='',votes='',cost='',lower='',p='',affirm='',family='',proposed='',counterfactual_gain='')
        if info is not None:
            iz=order[:info['k']]
            g=int(change[:info['k']].sum())
            assert count in (0,info['proposed'])
            assert int(sum(pend[iz]))==info['proposed']
            assert info['votes']==int(sum((a[iz]==ref).astype(int)-(a[iz]==options[iz]).astype(int)))
            assert gain in (0,g)and gain<=oracle
            vals.update(population=info['n'],counterfactual_gain=g,**{key:info[key]for key in
                ['k','votes','cost','lower','p','affirm','family','proposed']})
        result.append(vals)
    def route(info,allow=True):
        ans=np.full(len(x.ids),ref)
        if allow:
            idx=np.r_[order[:info['k']],dev[:info['dev_k']]]
            ans[idx]=options[idx]
        return ans
    for j,label in enumerate(LABEL):
        grade(label,np.full(len(x.ids),j))
    for info in d['records']:
        tag=info['method']
        if tag=='never':continue
        if tag in ('all','positive'):grade(tag,route(info),info)
        else:
            grade(tag,route(info,info['affirm']),info)
            grade(tag+'_uncorrected',route(info),info)
            grade(tag+'_family',route(info,info['family']),info)
    assert len(result)==len(hold)==11
    return result,hold
def summarize(x,rows,transfer):
    g=np.array(x.rooms[x.n:]);rooms=sorted(set(g.tolist()))
    B=np.equal.outer(rooms,g).astype(float)
    counts=np.random.default_rng(437).multinomial(len(rooms),np.full(len(rooms),1/len(rooms)),10000)
    den=counts@B.sum(1)
    avg={key:np.stack(v).mean(0)for key,v in transfer.items()}
    z=[]
    for (ref,tag),y in avg.items():
        t=[a for a in rows if a['ref']==ref and a['policy']==tag]
        assert len(t)==len(REPS)and np.allclose(y.mean(),np.mean([a['transfer']for a in t]))
        output=dict(ref=ref,policy=tag)
        for key in ('remaining','changed','gain','oracle','service','service_rate','commands','transfer','delta_transfer',
                    'transfer_changed','helped','hurt','k','affirm','family','proposed','counterfactual_gain'):
            a=[r[key]for r in t if r[key]!='']
            output[key]=float(np.mean(a))if a else ''
        for key in ('gain','service','delta_transfer'):
            vals=[r[key]for r in t];output['min_'+key]=float(min(vals));output['max_'+key]=float(max(vals))
        for key,y0 in [('direct',np.zeros_like(y))]+[(p,avg[ref,p])for p in LABEL]:
            # Paired transfer comparison, averaged across assignments before room bootstrap.
            contrast=y-y0
            boot=counts@(B@contrast)/den
            lo,hi=np.quantile(boot,[.025,.975])
            output[key+'_mean']=float(contrast.mean());output[key+'_low']=float(lo);output[key+'_high']=float(hi)
        z.append(output)
    return z
def run():
    x=verify()
    allrows=[];transfer=defaultdict(list)
    for d in x.dec:
        r=d['r'];ref=d['ref']
        m=next(m for m in x.orders[r]['choices']if m['ref']==ref)
        draws,dev=stats(x,r,m,d)
        allrows.extend(draws)
        for tag,values in dev.items():transfer[LABEL[ref],tag].append(values)
    summary=summarize(x,allrows,transfer)
    n=x.n
    direct=[]
    for split,I in [('queue',slice(None,n)),('dev',slice(n,None))]:
        for j,name in enumerate(LABEL):
            y=x.Y[I,j]
            direct.append(dict(population=split,policy=name,tasks=len(y),wins=int(y.sum()),rate=float(y.mean()),
                commands=int(x.cost[I,j].sum()),versus_old=int((y-x.Y[I,0]).sum()),versus_busy=int((y-x.Y[I,2]).sum())))
    a=pwrite(BASE/'outcomes.csv',allrows)
    b=pwrite(BASE/'summary.csv',summary);c=pwrite(BASE/'direct.csv',direct)
    for q in direct:print('fixed',q,flush=True)
    for q in summary:
        print('policy',q['ref'],q['policy'],*[round(q[p],4)if q[p]!=''else None for p in
               ['affirm','gain','oracle','service','transfer','delta_transfer','changed']],flush=True)
    print('done',write(GRADE,dict(choices=sha(SELECTED),code=sha(ROOT/'src'/'grade437.py'),
        draws=a,summary=b,direct=c,cached=dict(attempts=int(x.Y.size),commands=int(x.cost.sum())))),flush=True)
if __name__=='__main__':
    os.umask(0o077);run()
