"""Curator. No description of the next batch in the released teacher files."""
import sqlite3,os,sys,itertools,collections,functools
import arrival669 as audit
from arrival669 import ROOT,Path,hx,sha,put,load,lib,cur,lessons
OUT=ROOT/'results/program/670'
LOCK=OUT/'verified.json'
DOC=ROOT/'notes/670_pre.md'
CODES=[x+y for x in '45'for y in 'DGS']
def pins():
    return {str(p.resolve().relative_to(ROOT)):sha(p)for p in
       (Path(__file__),Path(audit.__file__),Path(cur.__file__),Path(lib.__file__),audit.LOCK,audit.DOC,DOC,cur.LOCK)}
def public(q,obs,menu,u,i):
    return dict(q=q,obs=obs,menu=menu,case=u,key=hx([10670,u,i]))
def layout(code):
    seq=audit.order(code);pub={};rec={};seen=set();sigs={}
    for h,(f,turns)in enumerate(seq):
        cases={r['case']:r for r in cur.release('train'+str(f))}
        test=cur.release('public'+str(f))[32:]
        assert len(cases)==32 and len(test)==84 and not {z['case']for z in test}&set(cases)
        tests=[public(x['q'],x['obs'],x['menu'],x['case'],0)for x in test]
        for b in range(4):
            i=h*4+b
            obs=[];demo=[]
            for u,j in turns[b*16:b*16+16]:
                g=cases[u];q=g['q'if j==0 else'second']
                s=g['steps'][0];opening=cur.wording.amended(s['obs'],g['q'],q)
                x=public(q,opening,s['menu'],u,j)
                assert x['key']not in seen;seen.add(x['key'])
                obs.append(x)
                steps=[dict(s,obs=opening)]+g['steps'][1:]
                demo.append(dict(case=u,key=x['key'],q=q,steps=steps,approved=g['approved']))
            pub[i]=obs;rec[i]=demo
        pub[str(h)+'n']=tests
    assert len(seen)==384 and len(pub)==30
    return pub,rec
def run():
    stamp=pins();proof={};reports={}
    for name in CODES:
        pub,rec=layout(name);visited={};previous=0;assigned=0;slots=0;later=0
        for i,games in rec.items():
            seen=set(visited)
            previous+=sum(g['case']in seen for g in games)
            for g in games:visited.setdefault(g['case'],g)
            bank=lib.learn(list(visited.values()))
            assert len(bank)==1+i//4
            assigned+=sum(g['approved']for g in games)
            count=sum(bool(lib.bind(g,bank))for g in games)
            assert count>=8
            slots+=count
            if i%4==3:
                later+=len(pub[str(i//4)+'n'])
            else:
                assert not set(z['key']for z in pub[i+1])&set(g['key']for s in range(i+1)for g in rec[s])
        assert assigned==382 and slots==376 and len(visited)==192 and later==504
        reports[name]=dict(incoming=assigned,eligible=slots,seen=previous,new=later)
        print('checked',name,reports[name],flush=True)
        proof[name]={}
        for kind,bank in [('read',pub),('train',rec)]:
            for k,rows in bank.items():
                key=kind+str(k)
                proof[name][key]=put(OUT/name/(key+'.json'),rows)
    assert pins()==stamp
    print('verified',put(LOCK,dict(pins=stamp,files=proof,summary=reports,job=os.environ['SLURM_JOB_ID'])))
@functools.lru_cache(None)
def release(code,kind,ix):
    assert code in CODES and kind in ('read','train')
    ref=kind+str(ix);p=OUT/code/(ref+'.json')
    assert sha(p)==load(LOCK)['files'][code][ref]
    return load(p)
if __name__=='__main__':
    os.umask(0o077);run()
