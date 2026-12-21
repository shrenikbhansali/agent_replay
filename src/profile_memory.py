"""Portable finite memory for typed drafts. Standard library only, no network or live API execution.

The compiler accepts public choices and scored exercises. It has no input for
the old profiles. Revision consumes only a boolean receipt for a proposed draft.
"""
from itertools import product
from math import isfinite
from collections import defaultdict
import json
METHODS=('center','raw','length','length_center','one','anonymous','first')
def combinations_for(schema):
    return list(product(*schema['options']))
def compile_policy(schemas,experiments,mode='center'):
    """Each experiment has customer, resource type, menu, and candidates' complete scores."""
    if mode not in METHODS:raise ValueError(mode)
    raw=defaultdict(dict);length={};users=set()
    for e in experiments:
        name=e['customer'];kind=e['service'];menu=e['menu']
        user_key=(kind,menu)
        if name in raw[user_key]:raise ValueError('repeated customer in matched exercise')
        n=len(combinations_for(schemas[kind]));z=e['logp'];sizes=e['length']
        if len(z)!=n or len(sizes)!=n or any(not(isfinite(v)and v<=0)for v in z):raise ValueError('invalid score vector')
        if not all(isinstance(k,int)and k>0 for k in sizes):raise ValueError('invalid output lengths')
        users.add(name)
        raw[user_key][name]=[v/j if mode in ('length','length_center')else v for v,j in zip(z,sizes)]
    if not raw or set(t for t,m in raw)!=set(schemas):raise ValueError('missing public service')
    values=defaultdict(list);groups={}
    for (kind,menu),pan in raw.items():
        if set(pan)!=users:raise ValueError('caller sets must coincide')
        avg=[sum(t)/len(t)for t in zip(*pan.values())]
        for name,q in pan.items():
            if mode in ('center','length_center','one'):v=[a-b for a,b in zip(q,avg)]
            elif mode=='anonymous':v=avg
            elif mode=='first':v=[0.]*len(q)
            else:v=q
            values[kind,name].append(v)
    for kind,sp in schemas.items():
        order={}
        for name in sorted(users):
            draws=values[kind,name]
            if mode=='one':draws=draws[:1]
            z=[sum(t)/len(t)for t in zip(*draws)]
            order[name]=sorted(range(len(z)),key=lambda i:-z[i])
        groups[kind]=order
    return dict(version=1,method=mode,schema=schemas,order=groups)

class Memory:
    def __init__(self,policy):
        if policy.get('version')!=1:raise ValueError('unknown policy format')
        self.policy=policy
        self.live={}
        self.schema=policy['schema']
        self.services={d['fields'][0]:k for k,d in self.schema.items()}
        if len(self.services)!=len(self.schema):raise ValueError('nonunique resources')
        self.choices={k:combinations_for(v)for k,v in self.schema.items()}
        for k,s in self.schema.items():
            if len(s['fields'])!=1+len(s['options']):raise ValueError('shape')
            for person,order in policy['order'][k].items():
                if sorted(order)!=list(range(len(self.choices[k]))):raise ValueError('not a ranking')
                self.live[person,k]=order[:]
    def _request(self,person,key,overrides):
        kind=self.services[key]
        schema=self.schema[kind];fields=schema['fields'][1:]
        if not set(overrides)<=set(fields):raise ValueError('unknown override')
        for k,v in overrides.items():
            if v not in schema['options'][fields.index(k)]:raise ValueError('illegal setting')
        return kind,fields,self.live[person,kind]
    def settings(self,person,key,overrides):
        kind,fields,ranking=self._request(person,key,overrides)
        return {**dict(zip(fields,self.choices[kind][ranking[0]])),**overrides}
    def draft(self,person,key,item,overrides):
        """Render a complete proposal. The caller has already chosen the item."""
        return {'name':self.services[key],'arguments':{key:item,**self.settings(person,key,overrides)}}
    def patch(self,proposed,person,key,item,overrides):
        """Change unspecified fields in a validated proposal. Never correct its explicit fields."""
        kind,fields,ranking=self._request(person,key,overrides)
        if not proposed or proposed.get('name')!=kind:return None
        args=proposed.get('arguments',{})
        if set(args)!={key,*fields}or args.get(key)!=item:return None
        if any(args[t]not in vs for t,vs in zip(fields,self.schema[kind]['options'])):return None
        data=dict(args)
        for f,v in zip(fields,self.choices[kind][ranking[0]]):
            if f not in overrides:data[f]=v
        return {'name':kind,'arguments':data}
    def observe(self,person,key,item,overrides,proposed,accepted):
        if type(accepted)is not bool:raise ValueError('requires a single truthful bit')
        kind,fields,ranking=self._request(person,key,overrides)
        def matches(ix):
            args={key:item,**dict(zip(fields,self.choices[kind][ix])),**overrides}
            return proposed=={'name':kind,'arguments':args}
        remaining=[ix for ix in ranking if matches(ix)==accepted]
        if not remaining:raise ValueError('inconsistent receipt; no surviving profile')
        self.live[person,kind]=remaining
        return len(remaining)
    def snapshot(self):
        """A JSON-compatible record of surviving hypotheses, without logs or past replies."""
        return {k:{name:self.live[name,k][:]for name in users}for k,users in self.policy['order'].items()}
    def resume(self,state):
        if set(state)!=set(self.schema):raise ValueError('missing service')
        new={}
        for k,people in self.policy['order'].items():
            if set(state[k])!=set(people):raise ValueError('missing person')
            for name,order in people.items():
                remaining=state[k][name]
                if not remaining or remaining!=[i for i in order if i in remaining]:raise ValueError('invalid state')
                new[name,k]=remaining[:]
        self.live=new
