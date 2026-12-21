"""Age-oriented contrast in game completions. Preserve repeated rooms throughout both deployment axes."""
import sqlite3,os,sys,itertools,collections
import rate858 as grade
from rate858 import ROOT,Path,load,sha,hx,put,sheet,write,ARMS,FIELDS,view,FORMS,design
import complete787 as paired
from complete787 import np
OUT=ROOT/'results/program/859'
input_rows=view(paired.input_rows,grade=grade,ARMS=ARMS)
def arrange(tables):
    keys=sorted(tables);baseline=[tables[k]['BF']for k in keys]
    ids=sorted({x['room']for x in baseline})
    assert len(ids)==55
    rid=np.array([ids.index(x['room'])for x in baseline],int)
    cube=np.empty((len(keys),len(ARMS),2,len(FIELDS)),float)
    for r,key in enumerate(keys):
        tag=baseline[r]['model'][0]
        same={}
        for j,v in enumerate(ARMS):
            x=tables[key][v]
            assert all(x[u]==baseline[r][u]for u in ('case','room','goal','incoming','taught','stored','family','order','release','arrival'))
            cube[r,j]=[[float(x[w+'_'+u])for u in FIELDS]for w in paired.VIEWS]
            for h in paired.VIEWS:
                k=(h,v[1]if tag=='A'else 'both')
                assert same.setdefault(k,x[h+'_inputs'])==x[h+'_inputs']
    blocks={k:np.array([i for i,u in enumerate(keys)if u[:2]==k])for k in sorted({u[:2]for u in keys})}
    assert all(len(h)==84*i for (s,i),h in blocks.items())
    return keys,baseline,ids,rid,blocks,cube
def plan():
    out={}
    for path,l,r in [('full','X','Y'),('one','P','Q')]:
        base={l+'F':-.25,l+'L':.25,r+'F':.25,r+'L':-.25}
        out[path+'_J']=base
        out[path+'_halfJ']={k:v/2 for k,v in base.items()}
        for f in FORMS:
            out[path+'_delta'+f]={l+f:1,r+f:-1}
        out[path+'_mean']={l+'F':.5,l+'L':.5,r+'F':-.5,r+'L':-.5}
        out['B-'+path]={'BF':.5,'BL':.5,l+'F':-.25,l+'L':-.25,r+'F':-.25,r+'L':-.25}
    out['full-one']={**out['full_halfJ'],**{k:-u for k,u in out['one_halfJ'].items()}}
    for arm in design.ARMS:
        out[arm+'_L-F']={arm+'L':1,arm+'F':-1}
    assert all(sum(t.values())==0 and set(t)<=set(ARMS)for t in out.values())
    return out
def diff(row,x,y):
    # Independent direct computation matching the replay sign of incoming skills.
    plus=(row[x+'F','D']+row[x+'L','R']+row[y+'F','R']+row[y+'L','D'])/4
    minus=(row[x+'F','R']+row[x+'L','D']+row[y+'F','D']+row[y+'L','R'])/4
    return plus,minus
def analyze(m,orders,tables):
    z=view(paired.analyze,ARMS=ARMS,arrange=arrange,plan=plan)(m,orders,tables)
    index={(r['group'],r['metric'],r['contrast'],r['view']):r for r in z['effects']}
    totals=collections.defaultdict(list)
    for name,groupcol in [('means',()),('byorder',('order',)),('release',('order','release'))]:
        keys=(*groupcol,'group')
        groups=collections.defaultdict(list)
        for r in z[name]:groups[tuple(r[f]for f in keys)].append(r)
        for key,rows in sorted(groups.items()):
            group=key[-1]
            if group not in ('incoming','earlier','incoming_novel','earlier_novel'):continue
            assert len(rows)==len(ARMS)*2
            for target in paired.TARGETS:
                vals={(r['arm'],r['view']):r[target] for r in rows}
                for path,x,y in [('full','X','Y'),('one','P','Q')]:
                    a,b=diff(vals,x,y);actual=a-b
                    if name=='means':
                        expect=index[group,target,path+'_J','R-D']['value']
                        assert abs(actual-expect)<1e-10
                    if 'earlier'in group:a,b=b,a
                    row=dict(model=m,order=rows[0].get('order',orders),release=rows[0].get('release','all'),
                             group=group,metric=target,comparison=path,match=a,conflict=b,value=a-b,
                             B=np.mean([vals['B'+v,h]for v in FORMS for h in paired.VIEWS]),
                             fixed=(a+b)/2)
                    z['orientation'].append(row)
                    if group in ('incoming','earlier'):
                        totals[name,key[:-1],target,path].append(row)
    for (name,k,target,path),rows in totals.items():
        assert len(rows)==2 and {r['group']for r in rows}=={'incoming','earlier'}
        meta={f:rows[0][f]for f in ('model','order','release','metric','comparison')}
        row=dict(**meta,**{c:np.mean([r[c]for r in rows])for c in ('match','conflict','value','B','fixed')})
        row.update(lo='',hi='')
        if name=='means':
            r=index['incoming-earlier',target,path+'_halfJ','R-D']
            assert abs(row['value']-r['value'])<1e-10
            row.update(lo=r['lo'],hi=r['hi'])
        assert abs(row['match']-row['conflict']-row['value'])<1e-10
        z['paired'].append(dict(level=name,**row))
    return z
main=view(paired.main,analyze=analyze,input_rows=input_rows,OUT=OUT,__file__=__file__)
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
