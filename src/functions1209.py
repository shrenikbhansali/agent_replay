"""Count denied SQLite operations on unscorable references without executing denied operations."""
import os,sqlite3,collections,re
from pathlib import Path
from reference1209 import e,Observe,sha,load,freeze
class Inspect(Observe):
    def set_authorizer(self,fn):
        if fn is None:return self.db.set_authorizer(fn)
        def log(op,x,y,db,via):
            status=fn(op,x,y,db,via)
            if status==sqlite3.SQLITE_DENY:
                if op==sqlite3.SQLITE_FUNCTION and re.fullmatch('[A-Za-z_0-9]{1,24}',y or ''):
                    self.reason='function_'+y.lower()
                else:self.reason='operation_'+str(op)
            return status
        self.reason=None
        self.db.set_authorizer(log)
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
                failed=[answers[requests[i]['id']]for i in ids if answers[requests[i]['id']]['status']=='invalid']
                if not failed:continue
                with e.connect(z,corpus,dbname)as (db,sig):
                    assert sig==private[corpus]['hashes'][dbname]
                    for rec in failed:
                        obs=Inspect(db)
                        status,rows=e.execute(obs,rec['query'])
                        assert status==rec['status']and rows is None and obs.reason
                        error[obs.reason]+=1
        assert sum(error.values())==confirm['summary'][corpus]['references'].get('invalid',0)
        counts[corpus]=dict(error)
    print(counts,flush=True)
    card=dict(issues=counts,proof=sha(e.PROOF),code=sha(Path(__file__)),parent=sha(e.ROOT/'src/reference1209.py'),
              evaluator=sha(Path(e.__file__)),job=os.environ['SLURM_JOB_ID'])
    freeze(e.OUT/'denials.json',card)
if __name__=='__main__':
    os.umask(0o077)
    main()
