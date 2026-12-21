from cl_horizon_scan import *
def norm(s):return re.sub('[^a-z0-9]+',' ',s.casefold()).strip()
def count():
    D=defaultdict(list)
    for x in read():
        k=x['domain'],x['attribute']
        D[(x['uid'],k)].append(x)
    for k in 'before after'.split():
        print(k,'conflicting',sum(len({str(x[k])for x in v})>1 for v in D.values()))
    for cap in [1500,3000,80000]:
        c=Counter();h=Counter();val=Counter();multi=Counter();allusers=defaultdict(set)
        for (uid,k),items in D.items():
            if len({str(x['before'])for x in items})>1 or len({str(x['after'])for x in items})>1 or norm(items[0]['before'])==norm(items[0]['after']):continue
            valid=[]
            for x in items:
                vals={str(d['value']):len(d['option']) for d in x['options']}
                length=vals[x['before']]+vals[x['after']]+len(x['question'])
                if length<=cap:valid.append(x)
            if not valid:continue
            q=valid[0];allusers[k].add(uid);val[(k,q['after'])]+=1;c[k]+=1
            if len(valid)>1:multi[k]+=1
        for t in [1,2,3,4,6,8,10]:
            print(cap,t,sum(n>=t for n in c.values()),sum(n for n in c.values()if n>=t),sum(multi[k] for k,n in c.items()if n>=t))
        print(c.most_common(5))
        print(len(val),sum(n for n in val.values()if n>=2))
if __name__=='__main__':count()
