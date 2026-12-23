"""WebShop ablation. Supply a recommendation derived only from already-visible listing text."""
import sqlite3,os,sys,json
from pathlib import Path
import purchase1159 as p
from purchase1159 import ROOT,sha,sh,hx,put
OUT=ROOT/'results/program/1162'
def advice(q,items):
    raw=[dict(rank=x['rank'],price=x['price'][:50],title=x['title'][:210])for x in items]
    assert [i['rank']for i in raw]==list(range(10))
    return max(range(10),key=lambda i:sh.w.lex(q,'open',raw[i]))
def configure():
    p.OUT=OUT;p.VIEWS=('direct','advice','inspect')
    orig=p.prompt;old=p.pins
    def prompt(q,items,previews,view):
        if view!='advice':return orig(q,items,previews,view)
        msgs=orig(q,items,previews,'inspect')
        body=msgs[-1]['content'];assert body.endswith('\nListing number:')
        extra='\nThe shopping assistant suggests listing '+str(advice(q,items))+'.'
        msgs[-1]['content']=body.removesuffix('\nListing number:')+extra+'\nListing number:'
        return msgs
    def pins(m):
        return {**old(m),'src/evidence1162.py':sha(Path(__file__)),'notes/1162_pre.md':sha(ROOT/'notes/1162_pre.md')}
    p.prompt=prompt;p.pins=pins
def report(ck,jobs):
    outpath=OUT/'purchases'
    info=p.read(outpath/jobs[0]/'complete.json')
    model,designs,files,picks=ck.selections(list(info['files']))
    assert files==info['files']
    ck.analyze(jobs)
    demonstration=[r for k in ('bank','development')for r in p.records(k)if r['same']]
    good=sum(sh.w.click(x['items'][advice(x['goal'],x['items'])]['key'])==x['target']for x in demonstration)
    rows=p.records('probe')
    vote=[advice(x['goal'],x['items'])for x in rows]
    obedience={k:[int(sum(z[:,j]==vote))for j in range(3)]for k,z in picks.items()}
    print('agreement',good,len(demonstration),obedience)
    put(OUT/('votes_'+model[0]+'_'+jobs[0]+'.json'),dict(train=len(demonstration),matched=good,
        probe=len(vote),votes=hx(vote),views=p.VIEWS,agreement=obedience))
if __name__=='__main__':
    configure()
    if sys.argv[1]=='run':p.main(os.environ['SLURM_JOB_ID'],sys.argv[2:],False)
    elif sys.argv[1]=='check':p.main(sys.argv[2],sys.argv[3:],True)
    else:
        import checkout1159 as ck
        ck.OUT=OUT
        if sys.argv[1]=='report':report(ck,sys.argv[2:])
        else:
            assert sys.argv[1]=='buy'
            ck.main(sys.argv[4:],int(sys.argv[2]),int(sys.argv[3]))
