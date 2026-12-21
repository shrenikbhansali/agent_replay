"""Private evaluator for the first assignment. The model sees exactly the teacher's successful actions."""
from board448 import *
from queryoracle import lookup,checks
import secrets,os
VAULT=ROOT/'.bench'/'inside448'
def path(k):return VAULT/f'marks{k}.json'
def correct(t,u,f):
    return int(f is not None and t[u] is not None and f[t[u][0]]==t[u][1])
def reveal(s,k,p,j,t):
    assert list(j)==p['U']and set(j.values())<={0,1,2}
    wins={u:p['choice'][u]for u in p['U']if j[u]==0 and correct(t,u,win(p,u))}
    return dict(study=448,s=s,k=k,source=sha(board(s)),wins=wins)
def inspect(s,k):
    b=load(s,k);z=read(path(k));j=z['J']
    assert z['k']==k and z['files'][s]==checks(s,4)and z['code']==sha(ROOT/'src'/'teacher448.py')
    gold,_=lookup(s,4)
    assert reveal(s,k,b.t,j,gold)==read(release(s,k))
    return b,j,gold
def run():
    VAULT.mkdir(mode=0o700,parents=True,exist_ok=True)
    os.umask(0o077)
    p={s:checked(s)for s in SIZES}
    assert p['1']['U']==p['7']['U']
    U=p['7']['U']
    tr={}
    for s in SIZES:
        y,x=lookup(s,4)
        assert all([x[u][j]for j in [1,0,3]]==p[s]['fp'][u]for u in U)
        tr[s]=y
    assert tr['1']==tr['7']
    for k in SEEDS:
        assert not any(release(s,k).exists()for s in SIZES)and not path(k).exists()
        j={u:secrets.randbelow(3)for u in U}
        print('sealed',k,write(path(k),dict(k=k,J=j,files={s:checks(s,4)for s in SIZES},
                 code=sha(ROOT/'src'/'teacher448.py'))))
        for s in SIZES:
            d=reveal(s,k,p[s],j,tr[s])
            print('release',s,k,len(d['wins']),write(release(s,k),d))
if __name__=='__main__':run()
