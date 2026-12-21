"""Round-trip a menu-following fixture on previously released source games, no target actions."""
import sqlite3,os,time,collections
import placement584 as script
from placement584 import ROOT,Path,sha,hx,put,load,board,frame,grid,core,deploy,panel,t,json,interface,BUNDLES,data,practice
OUT=ROOT/'results/program/585'
def dummy(token):
    def call(req,i):
        out={}
        for k,(s,cap)in req.items():
            items=s.rsplit('\nAvailable actions: ',1)[1].split('\nMission: ',1)[0].split(' | ')
            cmd=min(items,key=lambda a:hx([i,s,a]))
            raw=token.encode(cmd,add_special_tokens=False)+[token.eos_token_id]
            assert len(raw)<=cap
            prompt=core.prepare(token,s)
            out[k]=(dict(seq=raw,tokens=len(prompt),padded=len(prompt),decwidth=len(raw),digest=hx(prompt)),cmd)
        return out
    return call
def run():
    tic=time.monotonic()
    with interface.session():
        m='olmo7';doc,pack=data.access()
        ids=script.pins(m)
        tok=panel.FixedSize(t.tokenizer(m))
        tall=collections.Counter()
        with grid.world()as (guard,cls):
            for u,v,ev in [(0,'D','C'),(0,'C','D'),(3,'D','C'),(6,'C','D')]:
                obj,wp=script.state(doc,pack,None,None,u,'0')
                ks=data.keys(doc,u);keys=[x for x in ks[ev]if x not in ks[v]]
                assert len(keys)==20 and not set(keys)&set(ks['test'])
                for h,j in [(v,v),(v,'0'),('0',v),('0','0')]:
                    q=script.router(obj,h,j,False)
                    rows=interface.execute(interface.Session(guard,cls,doc),keys,q,tok,dummy(tok))
                    q=script.router(obj,h,j,True)
                    again=interface.execute(interface.Session(guard,cls,doc,True),keys,q,tok,panel.validation.recorded(tok,rows))
                    assert hx(again)==hx(rows)
                    for k,r in zip(keys,again):
                        z=script.annotate(k,r,q,u)
                        for attr in ('queries','calls','automated','case_actions','lookups','invalid'):
                            tall[attr]+=z[attr]
                        assert h!='0'or z['automated']==z['case_actions']
                        assert j!='0'or not z['lookups']and not z['case_actions']
                        tall['games']+=1
                print('verified',u,v,len(keys),round(time.monotonic()-tic,1),flush=True)
        tok.check()
        assert tall['invalid']==0 and tall['automated']>tall['case_actions']>0 and tall['games']==320
        assert script.pins(m)==ids
        OUT.mkdir(parents=True,exist_ok=False)
        print('done',tall,put(OUT/'check.json',dict(job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),pins=ids,
                     count=tall,seconds=time.monotonic()-tic)))
if __name__=='__main__':
    os.umask(0o077);run()
