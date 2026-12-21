"""Only the time limit changes. Reconstruct the prior 12-step histories exactly."""
import sqlite3,os,time,sys,collections
import collect548 as src
from collect548 import verified,frame,core,hx,load,sha,put,ROOT,Path,json
DOC=ROOT/'notes/563_pre.md'
DEST=ROOT/'results/program/563'
def play(keys,old):
    assert core.LIMIT['grid']==12
    before=core.LIMIT['grid'];core.LIMIT['grid']=50
    results=[]
    try:
        with src.live('grid',keys)as env:
            for start,group in core.slices(keys,'grid'):
                rows=core.batch(env,group,'T',[],None,None,None)
                for k,z in zip(group,rows):
                    assert z['case']==hx(k)
                    base=old[z['case']]
                    assert base['first']==z['first'] and base['mission']==z['mission']
                    assert z['path'][:12]==base['path']
                    if base['end']:assert base==z
                    assert not base['win']or base['end']
                    assert z['end']or len(z['path'])==50
                    results.append(z)
                print('batch',start+len(group),flush=True)
    finally:core.LIMIT['grid']=before
    return results
def run():
    verified.prepare();tic=time.monotonic()
    src.history('grid')
    cover=ROOT/'results/program/562'
    meta=load(cover/'checked.json')
    assert meta['changes']==sha(cover/'exposures.json')and meta['records']==sha(cover/'attributes.json')
    exams=load(cover/'exposures.json')
    attrs=load(cover/'attributes.json')['grid']
    [a]=[z for z in exams if z['d']=='grid'and z['target']=='probe'and z['order']=='I'and z['condition']=='approved'and z['after']==0]
    missing={attrs[u]['level']for u in a['info']['level']['held']}
    assert len(missing)==4
    path=src.folder('grid','T','I')
    keys=frame.requests('grid')
    old={g['case']:g for g in map(json.loads,(path/'paths.jsonl').read_text().splitlines())}
    assert len(keys)==len(old)==672
    histories=play(keys,old)
    digest=put(DEST/'games.json',histories)
    assert digest==hx(play(keys,old))
    sheet=[]
    for k,z in zip(keys,histories):
        u=k[0]
        for cap in (12,20,30,50):
            seg=z['path'][:cap]
            won=int(z['win']and len(z['path'])<=cap)
            if cap==12:assert old[z['case']]['win']==won
            sheet.append(dict(id=z['case'],level=u,cap=cap,wins=won,commands=len(seg),
                              native=sum(v['native']for v in seg),init_absent=int(u in missing)))
    out=[]
    for cap in (12,20,30,50):
        items=[r for r in sheet if r['cap']==cap]
        lost=sorted({r['level']for r in items}-{r['level']for r in items if r['wins']})
        z=dict(cap=cap,n=len(items),no_examples=lost,absent_wins=sum(r['wins']*r['init_absent']for r in items),
              **{k:sum(r[k]for r in items)for k in ('commands','native','wins','init_absent')})
        print(z,flush=True);out.append(z)
    print('done',put(DEST/'audit.json',dict(job=os.environ['SLURM_JOB_ID'],doc=sha(DOC),code=sha(Path(__file__)),
         exposure=sha(cover/'checked.json'),base=sha(path/'verified.json'),games=digest,totals=out,
         rows=put(DEST/'rows.json',sheet),time=time.monotonic()-tic)))
if __name__=='__main__':
    os.umask(0o077);run()
