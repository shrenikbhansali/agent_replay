"""Align confirmed outcomes on same games. Only this step has access to scoring labels."""
import sqlite3,sys,os,collections,functools
import paths785 as paths
import answer752 as source
from paths785 import copies,design,ref,prev,fit,ROOT,Path,hx,sha,put,load,lib,choose,cur,ARMS,prior
from trend564 import sheet,write
OUT=ROOT/'results/program/786'
FIELDS='win at15 routine item place joint steps limit invalid inputs outputs copied missed falsewin'.split()
def dest(m,s):return OUT/m/s
def pins(m,s):
    sig=paths.pin(paths.config(m,s,'12345'))
    for p in map(Path,[__file__,paths.__file__,source.__file__]):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def process(m,s,k,check,previous,desc,arrived):
    i=int(k)
    messages,routes,bank,mem,near,index=ref.material(s,i)
    archive={x['key']:x for x in mem}
    forms={tuple(lib.label(lib.bind(z,bank)))for j in range(i+1)for z in fit.released(s,j)if lib.bind(z,bank)}
    saved={tuple(lib.label(lib.decode(z['call'],bank)))for z in mem}
    assert saved<=forms
    table=check['lines'];trials=check['plans'][k]
    tasks=ref.entries(s,i);assert len(tasks)==84*(i+1)
    rows=[];repeat=[]
    for x in tasks:
        u=x['case'];y=desc[u]
        target=lib.audit.triple(y);incoming=int(arrived[u]==i)
        assert arrived[u]<=i and u not in archive
        demos=[archive[z]for z in near[u]]
        assert len(demos)==3
        base=dict(model=m,order=s,release=i+1,case=u,room=y['room'],family=y['family'],arrival=arrived[u]+1,
                  incoming=incoming,goal=hx(target),taught=int(target in forms),stored=int(target in saved))
        for v in ARMS:
            row=dict(**base,arm=v)
            for w in ref.VIEWS:
                pred=table[v][k][routes[u][w]]
                old=previous[source.slot(i,'after')][routes[u][w]]
                assert (old['inputs'],old['digest'])==(pred['inputs'],pred['digest'])
                code=trials[v+w][u]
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
                if v=='B':
                    prev_id=hx([k,u,lib.decode(old['text'],bank)])
                    repeat.append(dict(order=s,release=i+1,case=u,view=w,same=int(old['text']==pred['text']),old_path=prev_id,path=code))
            rows.append(row)
    return rows,repeat
def grade(m,s,parts):
    assert ''.join(parts)=='12345'
    a=ref.config(m,s)
    # Run and verify both the interaction and the repeat check before accessing labels.
    groups={h:paths.checked(paths.config(m,s,h))for h in parts}
    previous,meta,receipt=source.access(a)
    _,desc=lib.audit.enrolled()
    arrived={x['case']:j for j in range(6)for x in prev.public(s,j)[32:]}
    assert len(arrived)==504
    rows=[];repeat=[];fees=[];sources={};receipts={}
    for h,g in groups.items():
        receipts[h]=g['stamp']
        for k in h:
            i=int(k)
            items,check=process(m,s,k,g,previous,desc,arrived)
            rows.extend(items);repeat.extend(check)
            record=g['counts'][k]
            sources[k]=record
            for v in ARMS:
                bill=g['models'][v]['bills'][i-1]
                b=bill['train']
                cost={j:b[j]for j in ('inputs','outputs','padded','n_zero','steps')}
                for label in ('incoming','earlier'):
                    for col in ('slots','reads','routine','item','destination','change','copy'):
                        key=label+'_'+col;cost[key]=b['exposure'].get(key,0)
                fees.append(dict(model=m,order=s,release=i+1,arm=v,start=bill['start'],end=bill['after'],
                    original=bill['original'],identical=int(bill['same']),**cost,
                    **{'eval_'+j:t for j,t in bill['serve'].items()if j not in ('index','reads')}))
    assert len(rows)==1680*len(ARMS)and len(repeat)==3360 and len(fees)==5*len(ARMS)
    assert len({(x['case'],x['release'],x['arm'])for x in rows})==len(rows)
    print('paths',sources,'repeat inputs',len(repeat),'identical',sum(x['same']for x in repeat),
          'adapters',sum(x['identical']for x in fees if x['arm']=='B'),flush=True)
    return dict(cases=rows,fees=fees,repeat=repeat),dict(verified=receipts,reuse=sources,repeat=receipt)
def main(m,s,*parts):
    before=pins(m,s);tables,history=grade(m,s,parts)
    assert pins(m,s)==before
    loc=dest(m,s);loc.mkdir(exist_ok=False,parents=True)
    files={k:write(loc/(k+'.csv'),v)for k,v in tables.items()}
    print('verified',put(loc/'checked.json',dict(model=m,order=s,job=os.environ['SLURM_JOB_ID'],pins=before,history=history,files=files)))
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
