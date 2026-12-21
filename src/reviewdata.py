"""352. Review a program after execution and propose an independent control. Public only."""
import drafts, draftcheck, draftexec
from drafts import HOME,ROOT,read,write,public,rich,sha,hashed
import sys,collections
def location(m):return HOME/f'review352_{m}'
def parts(m):return {'1':2,'7':4}[m]
def documents(m):
    return list(dict.fromkeys(draftcheck.codes(m)+[p for p in draftexec.paths()if p.suffix!='.json']+[
        ROOT/'notes'/'352_review_pre.md',ROOT/'src'/'reviewdata.py']))
def files(m):return documents(m)+[HOME/f'{k}{m}.json'for k in ('choices','obs')]+[HOME/'manifest.json']
def dependency(m):return {f.name:sha(f)for f in files(m)}
diagnostics={'column':'A column name or reference could not be resolved.',
    'table':'A table name could not be resolved.','invalid':'The SQLite statement was invalid.',
    'denied':'The query used an unsupported operation.','constant':'The query never read a table.',
    'limit':'The query exceeded the local limit.','parse':'There was no complete single SQL query.'}
def report(meta):
    k,t,r,c=meta
    if k!='ok':return diagnostics[k]
    return f'Execution returned {r} rows'+(f' and {c} columns'if r else'')+'.'
def messages(q,fields,status,sql):
    header='Answer a question with SQLite. Use the exact table and column names from this schema.\n'+rich(**fields)
    end='\nReturn a single SQLite SELECT query only. End with a semicolon. No Markdown or commentary.'
    yield (header+'\nQuestion: '+q+('\nCandidate query:\n'+sql if sql else'')+
       '\nDatabase report: '+report(status)+'\nCheck that the query runs and answers the whole question. Fix errors in identifiers, joins, filters, aggregation or ordering. Keep the query if correct.'+end)
    yield ('Example on a separate schema:\nMuseum(id INTEGER, city TEXT, visitors INTEGER)\nQuestion: Which city has the most total visitors?\n'
           'SQL: SELECT city FROM Museum GROUP BY city ORDER BY SUM(visitors) DESC LIMIT 1;\n\n'
           +header+'\nQuestion: '+q+'\nUse single quotes for string values and spell each column exactly as given.'+end)
def generate(v,x,o):
    text={};items={}
    for u,w in v['work'].items():
        j=next((k for k in (1,0,2,3)if x[w['actions'][k]]['sql']is not None),1)
        query=x[w['actions'][j]]['sql']
        a,b=messages(w['q'],v['fields'][w['db']],o[u]['meta'][j],query)
        text[hashed(a)]=a;text[hashed(b)]=b
        items[u]=dict(base=j,actions=[hashed(a),hashed(b)])
    assert len(text)==len(items)*2
    return text,items
def build(m):
    name=location(m)
    t,w=generate(public(),draftcheck.choices(m),draftexec.observations(m))
    a=dict(work=w,files=dependency(m))
    assert not name.exists()
    a['prompts']=write(name/'prompts.json',t)
    print(m,write(name/'manifest.json',a),len(t),max(map(len,t.values())),collections.Counter(r['base']for r in w.values()))
def prepared(m):
    path=location(m)
    a=read(path/'manifest.json')
    assert a['files']==dependency(m)and sha(path/'prompts.json')==a['prompts']
    return a
if __name__=='__main__':
    for m in sys.argv[1:]:build(m)
