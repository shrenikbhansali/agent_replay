"""Aggregate approved-program training and rescoring expenses across the SQL trials."""
from pathlib import Path
import csv,json,sys,math,hashlib
ROOT=Path(__file__).resolve().parents[1]
HOME=ROOT/'results'/'skills'/'spider'/'learn348'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def data(n):
    assert n in (423,432)
    out=HOME/('pair423'if n==423 else'pending432')
    tag='pair423'if n==423 else'pending432'
    rows=[]
    for s in ('7','1'):
        for k in range(n*10+1,n*10+4):
            for way in (('all','half')if n==432 else ('',)):
                for v in 'DMB':
                    label=f'{tag}_{s}_{v}_{k}_'+(way+'_'if way else '')
                    [p]=(ROOT/'runs').glob(label+'*/complete.json')
                    z=read(p);f=p.parent
                    assert f.name==label+z['job']
                    last=0.
                    for key,t in z['stages'].items():
                        u=f/key
                        assert t['bank']==sha(u/'ids.json')
                        bank=read(u/'ids.json')
                        a,b=len(bank['bank']),len(bank['test'])
                        steps=0
                        if v!='B':
                            assert t['train']==sha(u/'train.json')
                            tr=read(u/'train.json')
                            steps=len(tr['steps'])
                            assert steps==math.ceil(2*a/16)
                        r=dict(size=s,seed=k,way=way,arm=v,job=z['job'],stage=key,train=0 if v=='B'else a,
                              read=a,steps=steps,train_input=t.get('inputs',0),train_target=t.get('outputs',0),
                              evaluate=b,seconds=round(t['elapsed']-last,3),peak=t['peak'])
                        last=t['elapsed']
                        for h in 'DMX':
                            assert t['scores'][h]['hash']==sha(u/(h+'.json'))
                            u0=t['scores'][h]['info']
                            assert u0['rows']==2*b
                            r['score_'+h]=u0['tokens'];r['calls_'+h]=u0['rows'];r['seconds_'+h]=u0['elapsed']
                        rows.append(r)
    return out,rows
def main(n):
    out,R=data(n);file=out/'usage.csv'
    with file.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(R[0]))
        w.writeheader();w.writerows(R)
    print('verified',n,len(R),round(sum(x['seconds']for x in R)/3600,3),sha(file))
    for s in ('7','1'):
        for v in 'DMB':
            for way in sorted({x['way']for x in R}):
                r=[x for x in R if (x['size'],x['arm'],x['way'])==(s,v,way)]
                assert len(r)==9
                print('mean',s,v,way,*[round(sum(x[h]for x in r)/3,2)for h in ('steps','train_input','train_target','evaluate','calls_D','score_D','score_M','score_X','seconds','seconds_X')])
if __name__=='__main__':main(int(sys.argv[1]))
