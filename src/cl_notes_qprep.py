"""Construct paired reader inputs. Opposite histories get exactly the same question."""
from cl_notes_reader import *
from cl_notes_report import read_outputs,manifest,selftest
from collections import Counter
import argparse

def setup(m,s):
    assert selftest()
    table={};back=[];frozen={};requests=[]
    for seed in (SEEDS if m=='reference'else [s]):
        z=fetch(seed,'truth');qa=fetch(seed,'qa')
        assert len(qa)==B
        records={}
        if m!='reference':
            for k,h in product(STAGES,(0,1)):
                rows,token=read_outputs(m,seed,h,k)
                assert token==fp(rows)
                d=folder(m,seed,h,k)
                frozen[d.name]=[token,sha(d/'complete.json')]
                records[h,k]=rows['A']
        def add(j,h,k,method,cue,i,text):
            order=sort_options(seed,j)
            inputs=list(prompts(qa[j],text,order))
            assert len(set(inputs))==4
            x=tuple(inputs)
            if x not in table:
                table[x]=len(requests)//4
                requests.extend(inputs)
            back.append(dict(seed=seed,j=j,i=i,history=h,stage=k,method=method,cue=cue,
                      idx=table[x],note=text,perm=order))
        for j in range(B):
            for h in range(2):
                i=z['maps'][h].index(j)
                other=z['maps'][1-h][i]
                assert j!=other
                if m=='reference':
                    for cue,text in [('none',''),('right',z['rows']['A'][j]),('wrong',z['rows']['A'][other])]:
                        add(j,h,'ref','ref',cue,i,text)
                else:
                    for k,key,choice in product(STAGES,OPT,(0,1)):
                        text=records[h^choice,k][key][i]
                        add(j,h,k,key,'wrong' if choice else 'right',i,text)
    assert len(requests)==len(table)*4
    n=Counter(v['cue']for v in back)
    assert n['right']==n['wrong']==(len(SEEDS)*2*B if m=='reference'else len(STAGES)*len(OPT)*B*2)
    assert len({fp(q)for q in requests})==len(requests)
    assert not any('<|'in q or '|>'in q for q in requests)
    print('prepared',m,s,len(back),len(requests),dict(n),flush=True)
    return requests,back,frozen
def main(m,s):
    assert (m=='reference'and s==0)or (m!='reference'and s in SEEDS)
    assert manifest()
    a,b,files=setup(m,s)
    proof=dict(input=record(qpath(m,s,'input'),a),key=record(qpath(m,s,'key'),b),sources=files,
               commit=sha(PROOF),models=m,seed=s,n=len(a))
    print('proof',record(qpath(m,s,'proof'),proof),flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('model',choices=('reference','olmo1','olmo7'))
    cli.add_argument('seed',type=int,choices=(0,*SEEDS))
    a=cli.parse_args();main(a.model,a.seed)
