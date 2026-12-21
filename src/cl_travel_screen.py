"""Count public options prior to designing a task. No API calls or generated labels."""
from cl_delta import *
from cl_delta_report import save,DEST
from collections import defaultdict
from itertools import combinations,product
SRC=ROOT/'external'/'cl-data'/'travel'
PIN=json.loads((ROOT/'env/cl_travel.json').read_text())
def inventory():
    assert PIN['card']['license']=='cc-by-4.0'
    d=defaultdict(lambda:defaultdict(dict))
    count=Counter()
    for meta in PIN['files']:
        f=SRC/meta['rfilename']
        if not f.name.endswith('.jsonl'):continue
        if 'lfs'in meta:assert sha(f)==meta['lfs']['sha256']
        else:assert hashlib.sha1(f'blob {f.stat().st_size}\0'.encode()+f.read_bytes()).hexdigest()==meta['blobId']
        for line in open(f):
            r=json.loads(line);count['itineraries']+=1
            for k,v in r.items():
                a=k.split(' ')[0]
                if a not in ('Accommodations','Restaurants','Flight'):continue
                if not isinstance(v,list):count[a+'_missing']+=1;continue
                for t in v:
                    count[a]+=1
                    if not isinstance(t,dict):count[a+'_skip']+=1;continue
                    try:
                        if a=='Restaurants':
                            u=(t['Name'],float(t['Average Cost']),float(t['Aggregate Rating']))
                            if u[1]<=0 or not 0<u[2]<=5:continue
                        elif a=='Accommodations':
                            u=(t['NAME'],float(t['price']),float(t['review rate number']),float(t['maximum occupancy']),float(t['minimum nights']))
                            if min(u[1:])<=0 or u[2]>5:continue
                        else:
                            u=(t['Flight Number'],float(t['Price']),int(t['DepTime'].replace(':','')),int(t['ArrTime'].replace(':','')))
                            if u[1]<=0:continue
                    except (TypeError,ValueError,KeyError):count[a+'_parse']+=1;continue
                    if u[0]and all(np.isfinite(u[1:])):
                        d[a][k][u]=None
    print('counts',count)
    assert count['itineraries']==1225
    return {a:{k:sorted(x)for k,x in sorted(d[a].items())}for a in sorted(d)}
if __name__=='__main__':
    rows=[]
    for typ,db in inventory().items():
        moves=np.array([-1,1,1,-1]if typ=='Accommodations'else[-1,1]if typ=='Restaurants'else[-1,1,-1])
        name=Counter(t[0].strip().casefold()for x in db.values()for t in x)
        pairs=Counter()
        for g,x in db.items():
            for a,b in combinations(x,2):
                if a[0].casefold()==b[0].casefold():continue
                v=np.sign((np.array(a[1:])-np.array(b[1:]))*moves)
                pairs[g,'any']+=1
                if v.min()<0<v.max():pairs[g,'conflict']+=1
                if (v!=0).all():pairs[g,'strict']+=1
                if v[0]*v[1]<0:pairs[g,'pair']+=1
        rows.append(dict(domain=typ,lists=len(db),records=sum(map(len,db.values())),unique=len(name),single=sum(x==1 for x in name.values()),
             sizes=','.join(str(sum(len(x)>=i for x in db.values()))for i in (2,3,4,6,8,12,16,30)),
             **{key:sum(pairs[g,key]for g in db)for key in ('any','conflict','strict','pair')},
             has_pair=sum(pairs[g,'pair']>0 for g in db),sha=fp(db)))
        print(rows[-1],flush=True)
    save(DEST/'travel_check.csv',rows)
