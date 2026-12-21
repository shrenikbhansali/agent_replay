"""343. Inventory only. Group and skill summaries, no reference queries are executed."""
from bench343 import data
from ast import literal_eval
from collections import Counter
import numpy as np,re
def value(r):return literal_eval(r)
def main():
    rows=data('db_bench')
    pre=Counter();skills=Counter();combs=Counter();sizes=[];tables=Counter();columns=Counter();outs=[];formats=Counter()
    for t in rows:
        code=value(t['answer_info'])
        what=code['sql'].strip().split()[0].lower()
        pre[what]+=1
        if what!='select':continue
        public=value(t['table_info']);sk=tuple(value(t['skill_list']))
        tables[public['name']]+=1
        columns.update(j['type']for j in public['column_info_list'])
        sizes.append([len(public['column_info_list']),len(public['row_list'])])
        skills.update(sk);combs[tuple(sorted(sk))]+=1
        outs.append(len(code['direct']) if code['direct']is not None else -1)
        formats.update(type(x).__name__ for row in (code['direct']or[])for x in row)
    print('actions',pre,'schemas',len(tables),'duplicate count',Counter(tables.values()),'column types',columns.most_common(17))
    print('sizes',np.quantile(sizes,[0,.25,.5,.75,.9,1],axis=0),'row counts',Counter(outs).most_common(16),'formats',formats)
    print('skills',skills,'skill sets',len(combs),combs.most_common(16))
if __name__=='__main__':main()
