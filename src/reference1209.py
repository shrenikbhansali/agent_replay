"""Explain unscorable official references without changing the frozen evaluator."""
import os,sqlite3,collections
from pathlib import Path
import native1209 as e
from bxproof import sha,load,freeze
class Observe:
    def __init__(self,db):
        self.db=db
        self.issue=None
    def __getattr__(self,k):return getattr(self.db,k)
    def execute(self,*args,**kwargs):
        try:return self.db.execute(*args,**kwargs)
        except sqlite3.Error as exc:
            msg=str(exc).lower()
            kinds=['not authorized','syntax error','no such column','no such table','no such function',
                   'interrupted','misuse of','ambiguous column','prohibited','unrecognized token']
            self.issue=next((v for v in kinds if v in msg),'other')
            raise
def main():
    e.cpu();e.gate()
    confirm=load(e.PROOF)
    assert sha(e.PRIVATE)==confirm['private']and sha(e.PUBLIC)==confirm['public']
    private=load(e.PRIVATE);public=load(e.PUBLIC)
    counts={}
    for corpus in e.N:
        requests=public[corpus]['goals'];answers=private[corpus]['answers'];error=collections.Counter()
        with e.archive(corpus)as z:
            for dbname,ids in e.groups(requests):
                failed=[answers[requests[i]['id']]for i in ids if answers[requests[i]['id']]['status']!='ok']
                if not failed:continue
                with e.connect(z,corpus,dbname)as (db,sig):
                    assert sig==private[corpus]['hashes'][dbname]
                    for rec in failed:
                        obs=Observe(db)
                        status,rows=e.execute(obs,rec['query'])
                        assert status==rec['status']and rows is None
                        error[status+'_'+str(obs.issue or 'readout')]+=1
        assert sum(error.values())==e.N[corpus]-confirm['summary'][corpus]['references']['ok']
        counts[corpus]=dict(error)
    print(counts,flush=True)
    card=dict(issues=counts,proof=sha(e.PROOF),code=sha(Path(__file__)),evaluator=sha(Path(e.__file__)),
              job=os.environ['SLURM_JOB_ID'])
    freeze(e.OUT/'references.json',card)
if __name__=='__main__':
    os.umask(0o077)
    main()
