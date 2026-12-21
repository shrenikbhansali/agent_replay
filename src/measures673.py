"""Score 288 pre-exposure decisions inside each stream and 504 disjoint endpoints."""
import sqlite3,os,sys,collections,itertools
import play672 as run
import trend564 as trend
from play672 import fit,lib,ROOT,Path,hx,sha,put,load
from trend564 import write,np
OUT=ROOT/'results/program/673'
METRICS='joint routine item place inputs outputs seen stored selfread composition verbatim copy correct_demo win at15 steps invalid falsewin missed'.split()
def score(code):
    info,paths,record=run.checked(code)
    _,desc=lib.audit.enrolled()
    norm=lib.audit.lessons.norm
    rows=[]
    first={};strings=set()
    for i,batch in enumerate(info['qs']):
        seen,bank,mem,new=fit.prefix(code,i)
        by={x['key']:x for x in mem}
        for x in fit.source.release(code,'train',i):first.setdefault(x['case'],i)
        assert set(seen)==set(first)
        strings.update(norm(x['q'])for x in new)
        valid={tuple(lib.label(p))for x in seen.values()if(p:=lib.bind(x,bank))}
        for x in batch:
            u=x['case'];k=x['key'];correct=lib.audit.triple(desc[u])
            familiar=int(u in seen)
            status='new'if i%4==3 else 'repeat'if familiar else 'first'
            assert status!='new'or not familiar
            ver=int(norm(x['q'])in strings)
            for arm in run.ARMS:
                table=info['tables'][arm][i]
                choice=table['routes'][k]
                assert choice['seen']==familiar and choice['stored']==int(u in by)
                for tag in 'OLH':
                    assigned=choice['routes'][tag]
                    cited=assigned['cited'];examples=[by[q]for q in cited]
                    assert len(examples)==len(set(cited))==3*(tag!='O')
                    assert tag=='L'or u not in cited
                    response=table['proposals'][assigned['prompt']]
                    call=response['text'];form=lib.decode(call,bank)
                    pred=lib.label(form);f,a,b=[int(x==y)for x,y in zip(pred,correct,strict=True)]
                    entry=info['routes'][arm][k][tag];path=paths[entry]
                    assert path['case']==u and path['mission']==hx(x['q'])and info['calls'][entry]['form']==form
                    win=path['win'];n=path['steps']
                    if tag=='H'and u not in choice['routes']['L']['cited']:
                        assert assigned==choice['routes']['L']and entry==info['routes'][arm][k]['L']
                    rows.append(dict(stream=code,order=code[0],layout=code[1],size=arm[0],practice=arm[1],read=tag,
                        request=k,case=u,event=i+1,block=i//4+1,within=i%4+1,status=status,goal=hx(correct),
                        room=desc[u]['room'],role=correct[0],family=desc[u]['family'],call=call,joint=f*a*b,routine=f,item=a,place=b,
                        age=i+1-first[u]if familiar else 0,inputs=response['inputs'],outputs=response['outputs'],
                        seen=familiar,stored=choice['stored'],selfread=int(u in cited),composition=int(correct in valid),
                        verbatim=ver,copy=int(any(q['call']==call for q in examples)),
                        correct_demo=int(any(tuple(lib.label(lib.decode(q['call'],bank)))==correct for q in examples)),
                        win=win,at15=int(win and n<=15),steps=n,invalid=path['invalid'],falsewin=win*(1-f*a*b),missed=f*a*b*(1-win)))
    assert len(rows)==792*12
    return rows,record
def summarize(code,rows):
    out=[];effects=[]
    for b in ('1','7'):
        cells=collections.defaultdict(lambda:collections.defaultdict(dict))
        for r in rows:
            if r['size']!=b:continue
            for group in ([r['status']] if r['status']=='new'else [r['status'],'stream']):
                arm=r['practice']+r['read']
                assert r['request']not in cells[group][arm]
                cells[group][arm][r['request']]=r
        for group,table in cells.items():
            ids=sorted(table['MO'])
            rooms=[table['MO'][k]['room']for k in ids]
            w,_=trend.plan(rooms,10673)
            base=dict(stream=code,group=group,size=b,n=len(ids),trials=len(set(table['MO'][k]['case']for k in ids)),rooms=len(set(rooms)))
            results={}
            for arm,by in table.items():
                assert sorted(by)==ids
                val=np.array([[by[k][f]for f in METRICS]for k in ids])
                out.append(dict(**base,arm=arm,**dict(zip(METRICS,map(int,val.sum(0))))))
                results[arm]=val[:,METRICS.index('win')]
            contrasts={'LL-MO':results['LL']-results['MO'],'LL-ML':results['LL']-results['ML'],
              'LO-MO':results['LO']-results['MO']}
            for p in 'ML':
                for x,y in ('LO','LH','HO'):contrasts[p+x+'-'+p+y]=results[p+x]-results[p+y]
            contrasts['interaction']=contrasts['LL-LO']-contrasts['ML-MO']
            mat=np.stack(list(contrasts.values()),axis=1)
            lo,hi=np.quantile(w@mat,[.025,.975],axis=0)
            for j,(name,d)in enumerate(contrasts.items()):
                effects.append(dict(**base,contrast=name,estimate=d.mean(),lo=lo[j],hi=hi[j],up=int((d>0).sum()),down=int((d<0).sum())))
            print(group,base,{k:int(x.sum())for k,x in results.items()},flush=True)
    return dict(cases=rows,summary=out,effects=effects)
def main(code):
    rows,digest=score(code)
    docs=summarize(code,rows)
    loc=OUT/code;loc.mkdir(exist_ok=False,parents=True)
    print('verified',put(loc/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],game=digest,resamples=trend.K,
        files={k:write(loc/(k+'.csv'),v)for k,v in docs.items()},
        code={p.name:sha(p)for p in map(Path,[__file__,run.__file__,trend.__file__])})))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
