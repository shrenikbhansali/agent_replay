"""Audit only deployed aliases and supported history, against original and renamed read-only copies."""
from board484 import OUT,DOC,load,original,read,write,sha,Path
from alias484 import deploy
from install480 import board,SRC,assignments,worlds
from catalog480 import slots,rename
from draftexec import solve,selftest
from collections import Counter
import os,zipfile
CHECK=OUT/'verified.json'
def sources():
    return {q.name:sha(q)for q in (Path(__file__),DOC,Path(__file__).with_name('install480.py'),Path(__file__).with_name('sql_guard.py'))}
def verified():
    v=read(CHECK);assert v['files']==sources()
    return v
def audit():
    selftest();u=load();s=original();v,g,x,inst=board()
    assert set(inst)==set(u['mappings']) and sha(SRC)==v['table']
    counts=Counter()
    with zipfile.ZipFile(SRC)as z:
        for db,pair in inst.items():
            maps=u['mappings'][db]['maps']
            real=[{k:m[a] for k,a in assignment.items()}for assignment,m in zip(assignments(pair),maps)]
            assert real[0]==real[1]
            option=dict(pair=pair['pair'],table=pair['table'])
            with worlds(z,db,option)as (old,a,b):
                # A separate copy with the compiler's emitted names in their actual physical positions.
                from install480 import extract,connect,bounded,fixed,changes,stored_objects
                import tempfile
                with tempfile.TemporaryDirectory()as path:
                    p,_=extract(z,db,Path(path));dest=Path(path)/'renamed.db'
                    changes(p,dest,pair['table'],real[0])
                    c=bounded(connect(dest));d=fixed(c)
                    try:
                        for j,conn in enumerate((a,b)):
                            for key,(q,stmt)in zip(s['source'][db]['ids'],s['source'][db]['examples'][j]):
                                staged=rename(stmt,maps[j]);back,status=deploy(staged,maps[j])
                                assert status=='translated'and back==stmt
                                fp=solve(conn,back)[1]
                                assert fp is not None and fp==solve(old,x['approved'][key])[1]==solve(c,staged)[1]
                                counts['checked']+=1
                            for ali in maps[j].values():
                                assert deploy("SELECT '"+ali+"'",maps[j])==("SELECT '"+ali+"'",'unchanged')
                            assert deploy('SELECT field_a',maps[j])==(None,'opaque')
                        counts['db']+=1
                    finally:c.close();d.close();stored_objects.cache_clear()
    print('verified',counts,write(CHECK,dict(files=sources(),counts=counts)))
if __name__=='__main__':
    os.umask(0o077);audit()
