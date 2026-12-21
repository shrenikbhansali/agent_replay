"""Reduce six fixed-state pricing experiments. No inference about counterfactual future states."""
from solver_data import ROOT,read,write,sha
import csv,statistics,itertools
OUT=ROOT/'results'/'skills'/'spider'/'learn348'/'teaching381'/'loop384'
def table(s,k):
    d=OUT/f'cost388_{s}_{k}'
    a=read(d/'proof.json')
    assert sha(OUT/f'continual384_{s}_paired_{k}'/'replay.json')==a['source']
    assert all(sha(ROOT/'src'/f)==z for f,z in a['code'].items())
    assert sha(d/'prices.csv')==a['table']
    with (d/'prices.csv').open()as f:v=list(csv.DictReader(f))
    assert len(v)==36 and all(int(r['seed'])==k and r['size']==s and abs(float(r['incumbent'])-float(r['lost'])+float(r['recovered'])-float(r['service']))<1.e-8 for r in v)
    return v,sha(d/'proof.json')
def main():
    allrows=[];parents={}
    for s,k in itertools.product('71',[3841,3842,3843]):
        a,h=table(s,k);allrows.extend(a);parents[f'{s}_{k}']=h
    out=[]
    for s,c,f,i in itertools.product('71',['direct','controller'],[.5,1,2],[0,1]):
        r=[v for v in allrows if v['size']==s and v['criterion']==c and float(v['scale'])==f and int(v['nested'])==i]
        assert len(r)==len(set((v['seed'],v['step'])for v in r))==9
        m={key:statistics.mean(float(v[key])for v in r)*(1 if key in ('tv','B','M')else 3)
            for key in ('B','M','total','C','E','actions','incumbent','raw','practice','memory','extra','tv','need','divert','lost','recovered','service')}
        row=dict(size=s,criterion=c,scale=f,nested=i,**m)
        out.append(row)
    p=OUT/'cost418.csv'
    with p.open('x',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print('frozen',write(OUT/'cost418.json',dict(table=sha(p),code=sha(ROOT/'src'/'price418.py'),parents=parents)))
if __name__=='__main__':main()
