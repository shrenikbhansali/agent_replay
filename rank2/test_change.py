"""Check deletion, equal-size prompt replacement and rematching exhaustively."""
from itertools import product
from unittest import TestCase

import numpy as np

from rank2 import change as ch, change_check as cc


def frequencies(row):
    for changes in product((-1,0,1),repeat=len(row)):
        groups=set(row)
        if all(sum(v for size,v in zip(row,changes) if size==k)==0 for k in groups):
            yield np.array(changes)+1,changes.count(-1)


class TestChanges(TestCase):
    def test_exact(self):
        rng=np.random.default_rng(2407115)
        groups=np.array([3,1,2,3,2,3,2,4])
        _,inv,sizes=np.unique(groups,return_inverse=True,return_counts=True)
        for rep in range(10):
            v=[rng.integers(0,6,size=(1+(j+rep)%3,4)) for j in range(len(groups))]
            base=np.stack([z[0] for z in v])
            result=ch.compute(v,base,groups)
            alt=cc.check(v,base,groups)
            self.assertEqual(ch.verify(result,alt),8*len(alt["pairs"]))
            for pair in result["pairs"]:
                d=base[:,pair["a"]]-base[:,pair["b"]]
                gaps=np.zeros(len(sizes),dtype=int)
                np.add.at(gaps,inv,d)
                for op,actions in (
                        ("drop_prompt",[(np.array(f),f.count(0)) for f in product((0,1),repeat=len(gaps)) if any(f)]),
                        ("copy_prompt",list(frequencies(sizes)))):
                    for key,max_diff in (("strict",-1),("weak",0)):
                        expect=min((k for f,k in actions if gaps@f<=max_diff),default=None)
                        self.assertEqual(pair[op][key],expect)

    def test_jump(self):
        base=np.array([[5,1],[2,4]])
        value=[np.array([[5,1],[1,5]]),np.array([[2,4]])]
        result=ch.compute(value,base,[0,0])
        ch.verify(result,cc.check(value,base,[0,0]))
        row=result["pairs"][0]
        self.assertEqual(row["rematch"],dict(strict=1,weak=1,tie=None))
        self.assertIsNone(row["copy_prompt"]["weak"])
        self.assertIsNone(row["drop_prompt"]["weak"])
        stats=ch.summarize(result,base.sum(0))
        self.assertEqual(stats["top"]["changes"]["replace_both"]["minimum"],2)
