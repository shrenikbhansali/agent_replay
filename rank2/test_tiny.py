from rank2.tiny import verify,words
import unittest
class Example(unittest.TestCase):
    def test_known(self):
        for t,w,b in [(32,'10001110101100001101011100010110',7),
            (64,'1000111010101010100010111001110100010101010101110001011001100110',9)]:
            r=verify([w],t-4,b)
            self.assertTrue(all(v==0 for v in r['gap'][:b]))
            self.assertTrue(all(v>0 for v in r['gap'][b:]))
    def test_decomp(self):
        x=[5,0,0,5,4,4,5,0,0,0,4,3]
        r=words(x,5,4)
        self.assertTrue(all(a.count('1')==6 and a[:4].count('1')==2 for a in r))
        self.assertEqual([list(c).count('1') for c in zip(*r)],x)
