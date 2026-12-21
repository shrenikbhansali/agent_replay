"""Prepare only the session corpus and incoming questions, without answer annotations."""
from cl_memory_rank import fields,NAMES,RANKDIR,sha,json
if __name__=='__main__':
    folder=RANKDIR/'public';folder.mkdir(exist_ok=True)
    for name in NAMES:
        ids,docs,items,queries=fields(name)
        p=folder/f'{name}.json'
        p.write_text(json.dumps(dict(ids=ids,docs=docs,tasks=items,queries=queries),ensure_ascii=False))
        print(name,len(ids),len(items),sha(p),flush=True)
