"""403. Private sensitivity audit. Nothing in this module is imported by any learner."""
from skills399 import table,ROOT,OUT,read,write,sha,np,csvfile,dump
from quality398 import cache,folder,SETS
from thin403 import copies,dbpath,RATES
from draftexec import solve,fixed,selftest,SRC,OUT as RAW
from queryoracle import lookup,checks
import tempfile,collections,sys,re,itertools,zipfile,json,time,sqlite3
L=1+len(RATES)
def replay(s,v,k):
    a=cache(s,v,k);ids=a.ids[a.n:]
    uid,base,h=table(s,v,k)
    assert [t for t,_ in uid]==ids
    z=read(folder(a)/'learned.json')
    assert z['inputs']==a.proof and z['which']=='edits'
    q=SETS['edits']+['X']
    docs=[[a.body[m][u]['sql']for m in q]for u in ids]
    choices={'base':np.array(a.result['base']['action'][a.n:]),
             'fourth':np.array([q.index(SETS['fourth'][j])for j in a.result['fourth']['action'][a.n:]]),
             'joint':np.array(z['actions']['joint_gate']), 'prefix':np.array(z['actions']['prefix_gate'])}
    return uid,base,h,docs,choices
def effects(y,choice,valid):
    idx=np.arange(len(y))
    out={key:y[idx,j]for key,j in choice.items()}
    B=out['base']
    out['base_coverage']=y[:,:3].max(1)
    out['edits_coverage']=y[:,:7].max(1)
    out['access']=out['edits_coverage']-out['base_coverage']
    out['fourth_coverage']=y[:,[0,1,2,7]].max(1)
    for key in ['joint','prefix']:
        val=out[key]
        for t,v in dict(gain=val-B,fix=val*(1-B),harm=(1-val)*B,overfourth=val-out['fourth'],
                        outside=val*(1-out['base_coverage'])).items():
            out[key+'_gate_'+t]=v
        assert np.array_equal(out[key+'_gate_fix'],out[key+'_gate_outside'])
        assert np.all(out[key+'_gate_fix']<=out['access'])
    out['unscorable']=1-valid.astype(int)
    return out
def assemble(s):
    uid=None;proof={};docs=[];choices=[];names=[];before=[]
    for k,v in itertools.product((3731,3732,3733),'DM'):
        z,b,h,Q,j=replay(s,v,k)
        if uid is None:uid=z
        assert uid==z
        names.append((v,k));proof[v+str(k)]=h;docs.append(Q);choices.append(j);before.append(b)
        print('input',s,v,k,flush=True)
    return uid,proof,names,before,docs,choices
def rerun(d,uid,docs):
    # Reference outcomes are completely private, including the order flag.
    gold=read(RAW/'answers_train.json')
    old,_=lookup('7',4)
    by=collections.defaultdict(list)
    for i,(u,g)in enumerate(uid):by[g].append((i,u))
    assert len(by)==28 and len(uid)==1244
    ok=np.zeros((L,len(uid)),bool);y=np.zeros((len(docs),L,len(uid),8),np.int8)
    info=[];start=time.monotonic()
    with zipfile.ZipFile(SRC)as z:
        meta={b['db_id']:b for b in json.loads(z.read('spider_data/tables.json'))}
        fp={v['db']:v['sha']for v in read(RAW/'inventory_train.json')}
        for db in sorted(by):
            for entry,c in copies(db,z.read(dbpath(db)),fp[db],meta[db]):
                b=entry['copy'];calls=0;copy=fixed(c)
                for i,u in by[db]:
                    q=gold[u]['query']
                    j=int(not re.search(r'\border\s+by\b',q,re.I))
                    t=solve(c,q)[1]
                    if b==0:assert old[u]==(None if t is None else [j,t[j]])
                    if t is None:continue
                    ok[b,i]=True
                    cache={}
                    for a,Q in enumerate(docs):
                        for h,p in enumerate(Q[i]):
                            if p is None:continue
                            if p not in cache:
                                g=solve(c,p)[1]
                                cache[p]=g is not None and g[j]==t[j]
                                calls+=1
                            y[a,b,i,h]=cache[p]
                info.append(dict(**entry,drafts=calls,questions=len(by[db]),valid=sum(int(ok[b,i])for i,u in by[db])))
                copy.close()
            print('panel',db,len(by[db]),round(time.monotonic()-start,2),flush=True)
    csvfile(d/'copies.csv',info)
    return ok,y
def run(s):
    d=OUT/f'robust403_{s}';d.mkdir(exist_ok=True)
    assert not (d/'manifest.json').exists()
    selftest()
    uid,proof,names,before,docs,choices=assemble(s)
    ok,p=rerun(d,uid,docs)
    db=np.array([t for _,t in uid]);M={};seeds=[];cases=[]
    for i,(v,k)in enumerate(names):
        raw=p[i,0].astype(int)
        stable=raw*np.all((p[i]>0)|(~ok[:,:,None]),axis=0)
        strict=p[i].min(0).astype(int)
        assert np.all(strict<=stable)and np.all(stable<=raw)
        ans={}
        for c,t in [('original',raw),('stable',stable),('strict',strict)]:
            fx=effects(t,choices[i],ok[0]if c=='original'else ok.all(0))
            if c=='original':
                for f,y in fx.items():
                    key=f+'_gate_chosen'if f in ('joint','prefix')else f
                    if key in before[i]:assert np.array_equal(y,before[i][key]),(v,k,key)
            ans.update({c+'_'+f:y for f,y in fx.items()})
            seeds.append(dict(size=s,train=v,seed=k,test=c,**{a:int(t.sum())for a,t in fx.items()}))
            print('seed',s,v,k,c,*[int(fx[t].sum())for t in ('base','fourth','access','joint','joint_gate_fix','joint_gate_harm','unscorable')],flush=True)
        for f in fx:ans['change_'+f]=ans['stable_'+f]-ans['original_'+f]
        for j,(u,g) in enumerate(uid):cases.append(dict(s=s,v=v,k=k,uid=u,db=g,**{a:int(t[j])for a,t in ans.items()}))
        M[v,k]=ans
    csvfile(d/'seeds.csv',seeds)
    csvfile(d/'cases.csv',cases)
    for label,ks in [('pilot',[3731]),('repeats',[3732,3733]),('all',[3731,3732,3733])]:
        z={v+'_'+f:np.mean([M[v,k][f]for k in ks],0)for v in 'DM'for f in ans}
        z.update({'M-D_'+f:z['M_'+f]-z['D_'+f]for f in ans})
        res=dump(d,label,db,np.ones(len(db),bool),z)
        for v in ('D','M'):
            print('gain',s,label,v,*[round(res[v+'_stable_joint_gate_gain'][k]*100,3)for k in ('mean','low','high')],flush=True)
    code=[ROOT/'src'/(t+'.py')for t in ('robust403','thin403','skills399','draftexec','sql_guard')]+[ROOT/'notes'/'403_databases_pre.md']
    print('frozen',s,write(d/'manifest.json',dict(input=proof,code={p.name:sha(p)for p in code},
        private=checks('7',4),sqlite=sqlite3.sqlite_version,files={p.name:sha(p)for p in d.glob('*.csv')})))
if __name__=='__main__':run(sys.argv[1])

