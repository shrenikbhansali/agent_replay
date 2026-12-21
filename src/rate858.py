"""Score both forms and both views after certified actions and trajectories exist."""
import sqlite3,sys,os
import enact857 as paths
from enact857 import copies,design,ref,prev,fit,ROOT,Path,hx,sha,put,load,lib,choose,cur,ARMS,FORMS,view
import mark786 as prior
from mark786 import sheet,write,FIELDS
OUT=ROOT/'results/program/858'
def dest(m,s):return OUT/m/s
def pins(m,s):
    sig=paths.pin(paths.config(m,s,'12345'))
    for p in map(Path,[__file__,paths.__file__,prior.__file__]):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def process(m,s,k,check,desc,arrived):
    i=int(k)
    _,_,bank,mem,near,index=ref.material(s,i)
    archive={x['key']:x for x in mem}
    forms={tuple(lib.label(lib.bind(z,bank)))for j in range(i+1)for z in fit.released(s,j)if lib.bind(z,bank)}
    saved={tuple(lib.label(lib.decode(z['call'],bank)))for z in mem}
    assert saved<=forms
    table=check['lines'];trials=check['plans'][k]
    tasks=ref.entries(s,i);assert len(tasks)==84*(i+1)
    routes={}
    for f in FORMS:
        _,routes[f],library,idx=design.episodes(m,s,i,f)
        assert library==bank and index==idx
    rows=[]
    for x in tasks:
        u=x['case'];y=desc[u]
        target=lib.audit.triple(y);incoming=int(arrived[u]==i)
        assert arrived[u]<=i and u not in archive
        demos=[archive[z]for z in near[u]]
        assert len(demos)==3
        base=dict(model=m,order=s,release=i+1,case=u,room=y['room'],family=y['family'],arrival=arrived[u]+1,
                  incoming=incoming,goal=hx(target),taught=int(target in forms),stored=int(target in saved))
        for v,f in ARMS:
            row=dict(**base,arm=v+f)
            for w in ref.VIEWS:
                pred=table[v][k][f][routes[f][u][w]]
                code=trials[v+f+w][u]
                p=check['slots'][code]['form']
                assert code==hx([k,u,p])and lib.emit(p)==pred['text']
                game=check['outcomes'][code]
                assert game['case']==u and game['mission']==hx(x['q'])and game['steps']==len(game['path'])<=50
                yes=game['win'];steps=game['steps'];limit=int(game['reason']=='limit')
                assert not limit or steps==50
                op,o,l=[int(a==b)for a,b in zip(target,lib.label(p),strict=True)]
                exact=op*o*l
                metrics=dict(win=yes,at15=int(yes and steps<=15),routine=op,item=o,place=l,joint=exact,
                    steps=steps,limit=limit,invalid=game['invalid'],inputs=pred['inputs'],outputs=pred['outputs'],
                    copied=int(any(z['call']==pred['text']for z in demos)),missed=exact*(1-yes),falsewin=(1-exact)*yes)
                assert list(metrics)==FIELDS
                row.update({w+'_'+key:val for key,val in metrics.items()})
                row[w+'_path']=code
            rows.append(row)
    return rows
def grade(m,s,parts):
    assert ''.join(parts)=='12345'
    groups={h:paths.checked(paths.config(m,s,h))for h in parts}
    _,desc=lib.audit.enrolled()
    arrived={x['case']:j for j in range(6)for x in prev.public(s,j)[32:]}
    assert len(arrived)==504
    rows=[];fees=[];sources={};receipts={}
    for h,g in groups.items():
        receipts[h]=g['stamp']
        for k in h:
            i=int(k);rows.extend(process(m,s,k,g,desc,arrived))
            sources[k]=g['counts'][k]
            for v in design.ARMS:
                bill=g['models'][v]['bills'][i-1]
                b=bill['train']
                cost={j:b[j]for j in ('inputs','outputs','padded','n_zero','steps')}
                for f in FORMS:
                    cost.update({f+'_'+j:t for j,t in bill['serve'][f].items()if j not in ('index','reads')})
                fees.append(dict(model=m,order=s,release=i+1,arm=v,start=bill['start'],end=bill['after'],**cost))
    assert len(rows)==1680*len(ARMS) and len(fees)==5*len(design.ARMS)
    assert len({(x['case'],x['release'],x['arm'])for x in rows})==len(rows)
    print('paths',sources,flush=True)
    return dict(cases=rows,fees=fees),dict(verified=receipts,reuse=sources)
main=view(prior.main,pins=pins,grade=grade,dest=dest)
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
