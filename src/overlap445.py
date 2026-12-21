"""Why does rotating trained versions help under some procedures? Decompose on fixed dev data."""
import csv,itertools,sys,numpy as np
from seed440 import ROOT,read,write,sha,seeds,previous,ARCH,key,NAMES
import seed440,seed442
from score420 import folder
from pool420 import bands,SEEDS
from repsummary import readraw,records,dump,csvfile
OUT=ROOT/'results/skills/dependence445'
def get(s,tool):
    mod=seed442 if tool else seed440
    c=mod.path(s);d=mod.HERE/f'grade{s}';base=d/'complete.json';b=read(base)
    if tool: assert b['decisions']==sha(c)
    else: assert b['choices']==sha(c)
    assert b['output'if tool else'results']['all.csv']==sha(d/'all.csv')
    controls={t['contrast']:float(t['mean'])for t in records(d/'all.csv')if t.get('area','both')=='both'}
    x=read(c)['calls'if tool else 'config']
    y={};ref=None;h={}
    for i,k in enumerate(SEEDS if tool else seeds(s)):
        if tool:
            q=folder(s,k)
            assert b['parent'][str(k)]==sha(q/'complete.json')
            h[k]=read(q/'complete.json')['output']['cases.csv']
            rows=records(q/'cases.csv')
            ids=[(t['uid'],t['group'])for t in rows]
            table={v+'.'+l:np.array([int(r[v+'.'+l])for r in rows])for v in 'DM'for l in set(''.join(ARCH))}
        else:
            a,_,_=previous(s,k);q=a.d
            assert b['parents'][i]==sha(q/'scores.json')
            h[k]=read(q/'scores.json')['files']['cases.csv']
            ids,tags,A=readraw(q);table=dict(zip(tags,A.T))
        assert h[k]==sha(q/'cases.csv')
        if ref is None:ref=ids
        assert ids==ref
        for v,z in table.items():
            if len(v)==3 and v[1]=='.' and v[0]in 'DM':
                y[v[0]+str(i),v[2]]=z.astype(int)
                assert np.isin(z,[0,1]).all()
    return x,ref,y,controls,dict(controls=sha(base),assign=sha(c),inputs=h)
def run(s,tool):
    x,ref,y,O,h=get(s,tool)
    n=len(ref);ii=np.arange(n)
    prefix=('tool'if tool else'sql')+s
    D=OUT/prefix;D.mkdir(parents=True,exist_ok=True);assert not(D/'complete.json').exists()
    out={};info=[]
    for g in ARCH:
        cases=[]
        for i,j in itertools.permutations('012',2):
            a={};m={}
            left={v:y[v+i,g[0]]for v in 'DM'}
            right={v:np.maximum(y[v+j,g[1]],y[v+j,g[2]])for v in 'DM'}
            for u,v in itertools.product('DM',repeat=2):
                z=x[g][key(u+i,v+j)]['choices']
                b=np.stack([left[u],y[v+j,g[1]],y[v+j,g[2]]],axis=1)
                pick={c:b[ii,z[r][-n:]]for c,r in (('chosen','set'),('vote','vote'))}
                vals=dict(union=b.max(1),double=left[u]*right[v],single=b.mean(1),**pick)
                vals['miss']=vals['union']-pick['chosen']
                m[u+v]=vals
                for r,t in vals.items():a[u+v+'_'+r]=t
            for p in m['DD']:
                a[p]=.5*(m['DM'][p]+m['MD'][p]-m['DD'][p]-m['MM'][p])
                a['direction_'+p]=m['DM'][p]-m['MD'][p]
            L=left['D']-left['M'];R=right['D']-right['M']
            a.update(L=L,R=R,posD=(L==1)&(R==1),posM=(L==-1)&(R==-1),
                     negDM=(L==1)&(R==-1),negMD=(L==-1)&(R==1),informative=(L*R!=0))
            a['positive']=(L*R==1);a['negative']=(L*R==-1)
            assert np.allclose(a['single'],0) and np.allclose(a['double'],-a['union'])
            assert np.allclose(a['union'],.5*L*R) and np.allclose(a['chosen'],a['union']-a['miss'])
            cases.append(a)
            info.append(dict(model=prefix,procedure=g,left=i,right=j,**{k:v.mean()for k,v in a.items()}))
        for p in a:
            out[g+'_'+p]=np.mean([r[p]for r in cases],axis=0)
            if p in ('union','chosen','single','miss','vote'):
                assert np.isclose(out[g+'_'+p].mean(),O[g+'_context_apart_'+p])
        # Separate what is predictable by independent task identities from training interactions on the same task.
        bad=np.mean([r['L'].mean()*r['R'].mean()for r in cases])*.5
        print('pair',prefix,g,*[round(100*out[g+'_'+k].mean(),3)for k in ('posD','posM','negDM','negMD','union','chosen')],round(100*bad,3))
    for a,b in [('MCE','DMX'),('DAB','DMX'),('MCE','DAB')]:
        for p in ('union','chosen','vote','miss','positive','negative'):
            out[a+'-'+b+'_'+p]=out[a+'_'+p]-out[b+'_'+p]
    if tool:
        summary=bands(ref,out);csvfile(D/'all.csv',summary)
        t={r['contrast']:r for r in summary if r['area']=='both'}
    else:t=dump(D,'all',np.array([g for u,g in ref]),np.ones(n,bool),out)
    csvfile(D/'perpair.csv',info)
    for name in ('MCE-DMX_chosen','MCE-DMX_union','DAB-DMX_chosen','DMX_direction_chosen'):
        print('diff',prefix,name,*[round(100*t[name][p],3)for p in ('mean','low','high')])
    print('verified',prefix,write(D/'complete.json',dict(source=sha(ROOT/'src'/'overlap445.py'),parent=h,output={f.name:sha(f)for f in D.glob('*.csv')})))
if __name__=='__main__':
    for s,t in [('1',True),('7',True),('7',False),('1',False),('13',False)]:
        run(s,t)
