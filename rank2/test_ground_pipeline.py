"""Synthetic panels only, with assessment grades hidden during every fit."""
import json
import unittest
import numpy as np
from rank2 import ground_panel as p,ground_fit as f,ground_assess as h,ground_triples as tr
from rank2.identity_aux import compare

def data(rng,n,offset):
    ix=np.arange(n)+offset
    s=(n,6)
    answers=[[str(rng.integers(0,10))+' ab' for j in range(6)] for i in range(n)]
    answers[0][0]='';answers[1][2]='Unable to answer based on given passages.'
    b=p.Side(ix,ix,ix//2,['question']*n,answers,dict(e=['1 ab']*n,w=['2 ab']*n),
       {k:{t:rng.integers(0,4,s).astype(float) for t in p.TAGS} for k in p.SUITES},
       {k:np.ones(n,bool) for k in p.SUITES},ix%5==0,np.zeros(n,bool))
    y=rng.integers(0,2,s).astype(float)
    y[1,2]=1.;y[0,0]=0.
    b.grades={m:y.copy() for m in p.METRICS}
    b.indicators.update(accepted_abstention=(y==1)&b.indicators['abstention'],
        has_span=y==0,incorrect_refusal=(y==0)&(rng.random(s)<.1),truncated=np.zeros(s,bool))
    return b

class Pipeline(unittest.TestCase):
    def test_fit(self):
        rng=np.random.default_rng(49097)
        a,b=data(rng,50,0),data(rng,70,50)
        hold=b.indicators,b.grades
        b.indicators=p.flags(b.answers);b.grades=None
        lock,acts=f.forecast(a,b,{})
        doc=json.loads(json.dumps(lock))
        compare(doc,f.forecast(a,b,{})[0])
        assert lock['assessment']['grades'] is None
        b.indicators,b.grades=hold
        with self.assertRaises(AssertionError):f.forecast(a,b,{})
        out=h.run(a,b,doc,acts,draws=99)
        json.dumps(out,allow_nan=False)
        z=out['main']['primary']['stats']
        row=lambda k:z['direct/'+k]['point']
        self.assertAlmostEqual(row('e-q_D'),row('e_D')-row('q_D'))
        self.assertAlmostEqual(row('e-w_D'),row('e_D')-row('w_D'))
        self.assertAlmostEqual(z['moves/direct/e_D_net']['point'],row('e_D'))
        self.assertEqual(out['official']['primary']['n'],14)
        self.assertEqual(out['full_official']['results']['primary']['n'],24)
        self.assertEqual(len(out['main']['triples']),9)
        print('synthetic grounding rows',len(z))
    def test_triples(self):
        self.assertEqual(len(tr.DESIGNS),12)
        triples=tr.TRIPLES[tr.DESIGNS]
        for group in triples:
            self.assertEqual(len({tuple(y) for y in group}),10)
            for i in range(6):
                for j in range(i+1,6):self.assertEqual(sum(i in x and j in x for x in group),2)
        seq=np.arange(5,-1,-1)
        x=np.ones((23,6))
        a=tr.actions(dict(j=x),seq,['j'])
        self.assertTrue((a[:,:,0]==seq[tr.TRIPLES[:,0]]).all())
    def test_consensus(self):
        rows=[['a','b','c','b','b','c']]
        # The two later b responses must not make b win the first three.
        seq=np.arange(6)
        u=f.consensus_choice(rows,seq)
        self.assertEqual(u.tolist(),[[0,0,0,1,1,1]])
        seq=np.arange(5,-1,-1)
        self.assertEqual(f.consensus_choice(rows,seq)[0,:3].tolist(),[5,5,4])
    def test_overlap(self):
        s,z=f.word_scores([['A a b','B a','', 'ab', 'x', 'a']],['a'])
        self.assertEqual(z.tolist(),[[.5,.5,0,0,0,1]])
        self.assertAlmostEqual(s[0,0],(1+2/3)/5)
        self.assertEqual(s[0,2],0)

if __name__=='__main__':unittest.main()
