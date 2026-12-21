"""SentencePiece inserts a start-of-text marker on isolated suffixes. Use contextual continuations for these only."""
import sqlite3,os
from types import SimpleNamespace
import input863 as base
from input863 import ROOT,Path,sha,load,put,hx,panel,t,stream,loc,adapter
class Continuations:
    def __init__(self,tok):self.tok=tok
    def __getattr__(self,k):return getattr(self.tok,k)
    def __call__(self,texts,**kwargs):
        if texts!=[' {',' {}',' {"']:return self.tok(texts,**kwargs)
        whole=self.tok(['tool'+s for s in texts],**kwargs).input_ids
        lead=self.tok(['tool'],**kwargs).input_ids[0]
        assert all(row[:len(lead)]==lead for row in whole)
        rest=[row[len(lead):]for row in whole]
        isolated=self.tok(texts,**kwargs).input_ids
        assert all(x==[28705]+r for x,r in zip(isolated,rest,strict=True))
        return SimpleNamespace(input_ids=rest)
def inputs(tok,kind):return base.inputs(Continuations(tok),kind)
def pins(m):
    assert m=='zd'
    sig=base.pins(m)
    sig['files'][str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
    return sig
def run(m='zd'):
    sig=pins(m);tok=panel.FixedSize(t.tokenizer(m))
    info={h:inputs(tok,h)[-1]for h in 'OA'};tok.check()
    models={h:{v:adapter(m,h,v)for v in stream.CELLS}for h in ('O1','A1')}
    assert all(len({a['adapter']for a in z.values()})==7 for z in models.values())
    assert pins(m)==sig
    print('verified',m,info['O']['fee'],info['A']['fee'],put(loc(m),dict(job=os.environ['SLURM_JOB_ID'],sig=sig,info=info,models=models)))
if __name__=='__main__':os.umask(0o077);run()
