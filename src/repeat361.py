"""Tables of crossed model size, role, and curriculum choices from roleeffects.py."""
from afterorders import md,p,iv,link,cells,name,allrows,OUT
import csv,sys,json
A,B='B_common','request'
def sub(a,study):
    f=f'roles{study}_{a}_diff.csv'
    d={(r['learner'],r['left'],r['right'],r['metric'],r['seed']):r for r in allrows(f)}
    def get(m,l,r='',what='joint',s=3581):return d[str(m),l,r,what,str(s)]
    return get,f
def one():
    x=[];y=[];z=[]
    for m,a in cells:
        q,f=sub(a,358)
        x.append([link(name(m,a),f)]+[p(q(m,k)['mean'])for k in (A,'P_common','B_w','B_r','uniform',B)]+[iv(q(m,A,B))])
        y.append([link(name(m,a),f)]+[iv(q(m,A,B,k))for k in ('nodes','path','by_nodes','by_path')])
        if m=='7':z.append([link(name(m,a).split()[1],f)]+[iv(q('int',A,B,k))for k in ('joint','by_nodes','by_path')])
    return '\n\n'.join([md(['Student','Joint B','Joint P','W','R','Uniform','Request','Joint B − request'],x),
          md(['Student','Tools','Links given tools','Tool share','Link share'],y),md(['Domain, 7B − 1B','Whole effect','Tool share','Link share'],z)])
def many():
    x=[];y=[];z=[];v=[];h=[];s=[]
    for m,a in cells:
        q,f=sub(a,361);r=link(name(m,a),f)
        x.append([r]+[p(q(m,A,B,'joint',t)['mean'])for t in range(3581,3584)]+[p(q(m,k,s='avg')['mean'])for k in (A,B)]+[iv(q(m,A,B,s='avg'))])
        y.append([r]+[p(q(m,k)['mean'])for k in (A,'Bhalf','BR','RB','Rhalf',B,'iid','opt')])
        z.append([r]+[iv(q(m,l,k))for l,k in [('BR',A),(B,'RB'),(A,'RB'),('BR',B),('Bhalf','Rhalf')]])
        v.append([r]+[iv(q(m,l,k))for l,k in [('opt',B),('opt','BR'),('opt','iid'),('iid',B)]])
        if m=='7':
            h.append([link(name(m,a).split()[1],f)]+[iv(q('int',A,B,k,'avg'))for k in ('joint','by_nodes','by_path')])
            cf=f'roles361_{a}_cost.csv'
            costs=allrows(cf)
            for k in (A,'Bhalf','BR','RB','Rhalf',B,'iid','opt'):
                t=[r for r in costs if r['key']==k]
                assert len(set(r['train']for r in t))==1
                s.append([link(name(m,a).split()[1],cf),k]+[t[0][w]for w in ('n_node','pairs','questions','train')])
    return '\n\n'.join([md(['Student','Δ 3581','Δ 3582','Δ 3583','Joint B','Request','Mean Δ'],x),
          md(['7B − 1B','Δ','Tool share','Link share'],h),
          md(['Model','B at B','B at half','B at R','R at B','R at half','R at R','Fresh R','Reopt'],y),
          md(['Model','R − B schedule, B examples','R − B schedule, R examples','B − R examples at B','At R','At half'],z),
          md(['Model','Reopt − R','Reopt − B at R','Reopt − fresh R','Fresh − R'],v),
          md(['Domain','List','Tools','Pairs','Requests','Train tokens'],s)])
if __name__=='__main__':print(dict(one=one,many=many)[sys.argv[1]]())
