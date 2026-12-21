"""Summarize the fixed set of 612 routine interventions by original history."""
import sqlite3,os,collections,sys
import alternate612 as trials
from alternate612 import ROOT,Path,put,sha,hx,lib,load
from audit514 import write
OUT=ROOT/'results/program/613'
def summarize(rows):
    refs={z['demo']for z in rows};assert len(refs)==1
    case,={z['case']for z in rows};ref,=refs
    codes={r['code']:r for r in rows}
    assert len({x['first']for x in rows})==len({x['mission']for x in rows})==1
    assert len(rows)==len(codes)==6
    wins=[r for r in rows if r['win']]
    refrow=codes[ref];other=[]
    for name,row in sorted(codes.items()):
        executed=sum(y['legal']and y['cmd'].split()[0]in ('take','move','heat','cool','clean','use')for y in row['path'])
        assert executed<=len(name.split())
        other.append(dict(case=case,reference=ref,action=name,same=int(name==ref),
           winner=row['win'],shortened=int(row['win'] and executed<len(name.split())),
           identical=int(row['path']==refrow['path']),steps=row['steps'],invalid=row['invalid'],cause=row['reason']))
    different=[x for x in other if x['winner']and not x['same']]
    def choose(fn):
        return int(bool(wins)and min(wins,key=fn)['code']==ref)
    q=dict(case=case,reference=ref,ref_success=refrow['win'],solvable=int(len(wins)>0),successes=len(wins),
           extra=len(different),multiple=int(len(wins)>1),
           identical=sum(r['identical']for r in different),shortened=sum(r['shortened']for r in different),
           any_alternative=int(bool(different)),other_path=int(any(not x['identical']for x in different)),
           uniform_correct=(refrow['win']/max(len(wins),1)),least_program=choose(lambda x:(len(x['code'].split()),x['code'])),
           least_commands=choose(lambda x:(x['steps'],len(x['code'].split()),x['code'])))
    return q,other
def main():
    bank=lib.verified()
    docs=[];by=collections.defaultdict(list);full=[];cells=[]
    for i in ('0','1'):
        rows,stamp=trials.approved(i);docs.append(stamp)
        for row in rows:by[row['case']].append(row)
    assert len(by)==563
    for k,rows in by.items():
        assert {x['code']for x in rows}==set(bank)
        z,others=summarize(rows);full.append(z);cells.extend(others)
    summary=[];panels=[]
    for name in ('all',*sorted(bank)):
        sub=[z for z in full if name in ('all',z['reference'])]
        summary.append(dict(name=name,n=len(sub),**{x:sum(z[x]for z in sub)for x in list(sub[0])[2:]}))
        for code in sorted(bank):
            q=[u for u in cells if name in ('all',u['reference'])and code==u['action']]
            panels.append(dict(name=name,action=code,n=len(q),**{x:sum(u[x]for u in q)for x in ('winner','shortened','identical','steps','invalid')}))
    OUT.mkdir(parents=True,exist_ok=False)
    packs={'per_game':full,'interventions':cells,'results':summary,'matrix':panels}
    print('verified',put(OUT/'checked.json',dict(sources=docs,job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),
          files={k:write(OUT/(k+'.csv'),v)for k,v in packs.items()})))
if __name__=='__main__':
    os.umask(0o077);main()
