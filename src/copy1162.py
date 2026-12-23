"""Measure the actual value of always executing the visible recommendation, without an LLM."""
import sqlite3,sys,os,time,json
import evidence1162 as a, checkout1159 as ck, purchase1159 as p
from trace499 import ROOT,Path,sha,put,hx
def main():
    rows=p.records('probe')
    ref=ROOT/'results/program/1162'/os.environ['SLURM_JOB_ID']
    ref.mkdir(parents=True);t0=time.monotonic();rewards=[];selected=[];n=0
    with p.sh.w.shop()as env,(ref/'orders.jsonl').open('x')as f:
        for j in range(0,len(rows),64):
            part=rows[j:j+64];targets=[a.advice(x['goal'],x['items'])for x in part]
            selected.extend(targets)
            batch=[]
            for assist in (False,True):
                log=ck.execute(env,[(r,assist,y)for r,y in zip(part,targets)])
                batch.append(log)
                for i,(c,x)in enumerate(zip(targets,log)):
                    print(json.dumps([[j+i,assist,c],x],separators=(',',':')),file=f)
                    n+=len(x)
            for left,right in zip(*batch):
                assert [s[0]for s in left[1:]]==[s[0]for s in right[7:]]
                assert left[-1][2]==right[-1][2]
                rewards.append(left[-1][2])
            print(len(rewards),sum(x==1 for x in rewards),round(time.monotonic()-t0,2))
    assert len(rewards)==384 and env.summary==dict(n=768,actions=n,settled=768)
    data=dict(job=ref.name,code=sha(Path(__file__)),procedure=sha(Path(ck.__file__)),rule=sha(Path(a.__file__)),
        probe=sha(p.path('probe')/'checked.json'),server=env.summary,rewards=rewards,votes=hx(selected),
        orders=sha(ref/'orders.jsonl'),wins=sum(x==1 for x in rewards),reward=sum(rewards)/len(rewards))
    put(ref/'checked.json',data)
    print('checked',data['wins'],data['reward'])
if __name__=='__main__':main()
