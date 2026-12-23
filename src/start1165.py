"""The three location heuristics on shared initial public observations, with no actor."""
import sqlite3,os,sys,json,re
from pathlib import Path
import student1154 as s
from trace499 import ROOT,sha,hx,put
OUT=ROOT/'results/program/1165'
def main():
    games=s.h.panels()['probe'];assert len(games)==120
    before=[]
    with s.h.pool(3,games) as env:
        for t in range(0,120,40):
            states=env.reset(games[t:t+40])
            for i,(intro,menu,done) in states.items():
                assert not done
                info=s.h.extract(intro)
                assert info['target'] and info['places']
                event=dict(goal=info['goal'],item=info['target'],options=info['places'])
                starts={}
                for mode in ('memory','hash','human'):
                    place=s.a.select(mode,event,s.table())
                    action='go to '+place
                    assert action in menu
                    if mode=='memory':assert s.cue(intro,[]).endswith('try '+place+'.')
                    starts[mode]=[hx(action),hx(s.h.noun(place))]
                before.append(dict(key=hx(games[t+i]),before=hx(states[i]),starts=starts))
    assert len(set(x['key']for x in before))==120
    j=os.environ['SLURM_JOB_ID']
    out=dict(job=j,starts=before,code=sha(Path(__file__)),plan=sha(ROOT/'notes/1165_pre.md'),
             memory=sha(s.a.BANK),helper=sha(Path(s.__file__)),collector=sha(Path(s.a.__file__)))
    put(OUT/j/'checked.json',out)
    print('checked starts',j,len(before))
if __name__=='__main__':main()
