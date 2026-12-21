"""Development actors only see plain observations, prior actions and a public mission."""
import sqlite3
from recheck502 import unpack
import env502 as base
from env502 import os,sys,json,io,contextlib,Path,random,warnings,tempfile,sha,put,hx,ROOT
from map502 import ordered
from reserve502 import pilot,check,RES
OUT=ROOT/'results/program/505'
def pins():
    return {str(f.relative_to(ROOT)):sha(f)for f in (Path(__file__),RES,ROOT/'src/env502.py',ROOT/'src/recheck502.py',
        ROOT/'src/reserve502.py',ROOT/'src/map502.py',ROOT/'notes/505_pre.md',base.CODE,base.WHEELS)}
class Floor:
    def __init__(self,t,s,guard,klass):
        check(guard,'baby',t,s)
        self.agent=w=klass(game_name=t,seed=s,need_render=False)
        self.goal=str(w.env.unwrapped.mission)
        self.obs=w.init_obs
        self.done=False;self.steps=0;self.score=0.
        self.terminal=False;self.truncated=False
    def state(self):
        assert not self.done
        return (self.goal,self.obs,sorted(self.agent.action_space))
    def step(self,cmd):
        assert not self.done
        w=self.agent
        ops=w.action_space[cmd];seq=[];changed=[]
        for op in ops:
            raw,r,term,trunc,_=w.env.step(op)
            seq.append(int(op));self.steps+=1
            changed.append(bool(w.verify_action(op,raw)))
            self.terminal=bool(term);self.truncated=bool(trunc)
            self.done=bool(term or trunc);self.score=float(r)
            assert 0<=r<=1 and (not r or term)
            if changed[-1]:w.obs_2d=raw['image']
            if self.done or not changed[-1]:break
        if not self.done and seq:
            self.obs,w.action_space=w.postprocess_obs(raw)
        return dict(score=self.score,terminal=self.terminal,truncated=self.truncated,
                    actions=seq,planned=len(ops),changed=changed)
    def close(self):
        self.agent.env.close()
def walk(t,s,guard,klass):
    floor=Floor(t,s,guard,klass);trace=[]
    try:
        for _ in range(12):
            text=floor.state()
            if not text[2]:break
            cmd=min(text[2],key=lambda k:hx([s,len(trace),k]))
            out=floor.step(cmd);trace.append([text,cmd,out])
            if floor.done:break
        return trace
    finally:floor.close()
def grid(guard):
    game,levels=ordered()
    report=[]
    for t in levels.values():
        for s in range(9100,9103):
            a=walk(t,s,guard,game);b=walk(t,s,guard,game)
            assert a and a==b,(t,s)
            report.append(dict(t=t,s=s,hash=hx(a),goal=a[0][0][0],state=a[0][0][1:],n=len(a),
                terminal=a[-1][-1]['terminal'],truncated=a[-1][-1]['truncated'],reward=a[-1][-1]['score'],
                cost=sum(len(k[-1]['actions'])for k in a),sizes=[len(k[0][-1])for k in a],
                empty=sum(k[-1]['planned']==0 for k in a),short=sum(len(k[-1]['actions'])<k[-1]['planned']for k in a)))
    return report
def quick(w,t,v,g):
    check(g,'science',t,v)
    w.load(t,v,simplificationStr=base.SIMPL)
    x,info=w.reset()
    goal=w.get_task_description()
    z=[]
    for c in ('look around','inventory','wait','look around'):
        obs,r,done,info=w.step(c)
        z.append((c,obs,r,done,info['score']))
        if done:break
    return dict(t=t,v=v,goal=goal,initial=x,trace=z)
def science(guard):
    w=base.sci();report=[]
    try:
        for t,vs in guard['science'].items():
            v=min(vs,key=lambda q:hx(['fixture',t,q]))
            a=quick(w,t,v,guard);b=quick(w,t,v,guard)
            report.append(dict(t=t,v=v,match=a==b,initial=a['initial']==b['initial'],hashes=[hx(a),hx(b)],
                        goal=a['goal'],n=len(a['trace']),scores=[x[-1]for x in a['trace']]))
    finally:w.close()
    return report
def main(mode):
    with tempfile.TemporaryDirectory()as td,warnings.catch_warnings(),contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        unpack(td);random.seed(505)
        g=pilot()
        out={'grid':grid,'science':science}[mode](g)
    print(len(out),sum(v.get('match',True)for v in out),sum(v['n']for v in out))
    print(put(OUT/(mode+'.json'),dict(pins=pins(),items=out)))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])

