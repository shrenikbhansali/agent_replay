from toolace627 import *
def plan():
    d=records()
    r=d[0][0];sysmsg=r['x']['system']
    print('format',sysmsg[220:660],sysmsg[-520:-130])
    ct=collections.Counter()
    for p in d:
        for row in p:
            s=row['x']['system'];target=row['x']['conversations'][1]['value'].strip()
            ct['rows']+=1
            ct['all_names']+=int(all(i in s for i in row['tools']))
            ct['format']+=int(target.startswith('[')and target.endswith(']'))
            ct['calls']+=int(any(n+'(' in target for n in row['tools']))
            ct['match']+=int(any(re.search(r"^[_a-zA-Z0-9]+$",n)and n+'(' in target for n in row['tools']))
    print('counts',ct)
if __name__=='__main__':plan()
