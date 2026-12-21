"""A request, the currently selected action, and possibly one page. No labels."""
from api_data import dump
EXAMPLES=(
    ('Convert 25 miles to kilometers. Also round 3.456 to two digits.','miles_in_kilometers',
     dict(name='miles_in_kilometers',description='Convert a length in miles to kilometers.',parameters=dict(miles=dict(type='number',description='Distance in miles.'))),dict(miles=25)),
    ('How many blue flags are in the sequence red, green, blue, blue?','count_flags',None,
     dict(flags=['red','green','blue','blue'],color='blue')))
def ask(q,name,page):
    if page is not None:assert page['name']==name
    info=('\nDocumentation: '+dump(page))if page is not None else ''
    return ('Fill in the arguments for the selected function. Use only the part of the request that this function handles. '
            'Reply with one JSON object containing just the argument keys and their values. Do not give the result or the function name.\n'
            'Request: '+q+'\nSelected function: '+name+info)
def history(q,name,page=None,examples=None):
    if examples is None:examples=EXAMPLES
    messages=[]
    for eq,ename,epage,args in examples:
        messages.extend([dict(role='user',content=ask(eq,ename,epage)),dict(role='assistant',content=dump(args))])
    messages.append(dict(role='user',content=ask(q,name,page)))
    return messages
def encode(tok,reqs):
    texts=[tok.apply_chat_template(history(*r),tokenize=False,add_generation_prompt=True)for r in reqs]
    return tok(texts,add_special_tokens=False).input_ids
