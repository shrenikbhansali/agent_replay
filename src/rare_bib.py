"""Emit the references used by the regression manuscript."""
from rare_refs import rm,ARX,ACL,DOIS
from ref_bib import escape,entry,BASE,ROOT,load
import re

def refs():
    for key in ACL:
        t=(BASE/f'{key}.bib').read_text()
        t=re.sub(r'(@[a-zA-Z]+\{)[^,]+,',r'\g<1>'+key+',',t)
        t=re.sub(r'    editor = ".*?",\n','',t,flags=re.S)
        t=re.sub(r'    (address|publisher|month|doi|url) = .*?,\n','',t)
        yield escape(t).strip()+'\n'
    for key in DOIS:
        a=load(BASE/f'{key}.json')
        assert DOIS[key]==a['DOI'].lower()
        auth=' and '.join(r['family']+', '+r.get('given','') for r in a['author'])
        title=re.sub('<.*?>','',a['title'][0]).replace('Sum—Quota','Sum-Quota')
        yield entry('article',key,dict(title='{'+title+'}',author=auth,year=2014 if key=='gy' else a['published']['date-parts'][0][0],
               journal=a['container-title'][0],volume=str(a.get('volume','')).removeprefix('Volume '),number=a.get('issue',''),
               pages=a.get('page','').replace('-','--'),doi=a['DOI']))
    for key,aid in ARX.items():
        d=dict(re.findall(r'(\w+)=\{(.*)\}',(BASE/f'{key}.bib').read_text()))
        assert d['eprint']==aid
        who=d['author'].replace('Loubna Ben Allal','Ben Allal, Loubna').replace('í',r"{\'i}").replace('č',r"{\v c}")
        title=d['title']
        yield entry('article',key,dict(title='{'+title+'}',author=who,year=d['year'],journal='arXiv:'+aid))
    yield entry('article','murthy',dict(title='Ordered and unordered estimators in sampling without replacement',
                     author='Murthy, M. N.',year=1957,journal='Sankhy{\\=a}',volume=18,pages='379--390'))
    yield entry('article','ht',dict(title='A generalization of sampling without replacement from a finite universe',
                     author='Horvitz, D. G. and Thompson, D. J.',year=1952,
                     journal='Journal of the American Statistical Association',volume=47,number=260,pages='663--685'))

if __name__=='__main__':
    t='\n'.join(refs())
    print('unescaped letters',set(k for k in t if ord(k)>127))
    (ROOT/'paper/rare_refs.bib').write_text(t)
