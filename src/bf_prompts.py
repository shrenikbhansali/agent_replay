"""Only public query, arity, schema, and eligibility information. No benchmark answers."""
from api_data import ROOT,OUT,dump,order,read,write,sha
import re,sys
HOME=OUT.parent/'berkeley'
def file(name):return HOME/(name+'273.json')
# "date", "get list" etc match many reference lookups. Use a narrower, name-based whitelist.
NUMERIC=re.compile(r'(?i)Euclidean|cosine_sim|angle|area|triangle|circle|volume|distance|average|cuboid|sphere|derivative|binomial|clock|factorial|fibonacci|_gcd|_lcm|slope_gradient|shuffle_and_draw|correlation|count_items|rectangle|prime|^gcd$|^lcm$|gaussian|hypothesis_testing|^integrate$|^math\.|^math_roots|^math_toolkit|^number_analysis|^number_theory|monopoly_odds|^probability|^random|^stats\.|time_zone|timezone')
REJECT=re.compile(r'(?i)driving|fuel|_score|user|player|traffic|criminal|lawsuit|weather|magnet|telecom|phone|plant')
def universe():
    allx=read(file('tasks'));tags=read(file('tags'))
    return {u:x for u,x in allx.items()if tags[u]['clean']and all(NUMERIC.search(k)and not REJECT.search(k)for k in x['pages'])}
def alias(u,k,page):
    keys=sorted(page['parameters'],key=lambda a:order('opaque273',u+'|'+k+'|'+a))
    dst={v:f'arg_{j+1}' for j,v in enumerate(keys)}
    assert set(dst).isdisjoint(dst.values())
    return dst
def blindpage(u,k,page):
    cols=alias(u,k,page)
    return dict(page,parameters={cols[j]:v for j,v in page['parameters'].items()})
def requests():
    data=read(file('subset'))
    for mode in ['page','bare','opaque']:
        items=[]
        for u,x in data.items():
            for j,(k,page)in enumerate(x['pages'].items()):
                card={'page':page,'bare':None,'opaque':blindpage(u,k,page)}[mode]
                items.append((f'{u}-{j}',(x['q'],k,card)))
        yield mode,items
if __name__=='__main__':
    data=universe();print(len(data),'retained',sum(x['arity']==2 for x in data.values()),'parallel')
    print('nontrivial selection',sum(x['arity']<len(x['pages'])for x in data.values()))
    print('keys',len(set(k for x in data.values()for k in x['pages'])))
    write(file('subset'),data)
    print('probes',[len(z)for k,z in requests()])
