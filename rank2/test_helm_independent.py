"""In-memory synthetic tests. No real records, scores or reports are opened."""
import base64
from contextlib import ExitStack
import gzip
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from rank2 import helm_independent as audit
from rank2 import helm_enroll, helm_stage


def binary(k,v):
    return {"instance_id":k,"train_trial_index":0,"stats":[
        dict(name={"name":"exact_match"},mean=1-v,count=1),
        dict(name={"name":"quasi_exact_match"},mean=v,count=1)]}


def slow_pair(score, grade, weights):
    pairs = []
    for x,y,w in zip(score,grade,weights):
        for a,b in combinations(range(len(x)),2):
            pairs.append((x[a]-x[b], np.sign(y[a]-y[b]), int(w)))
    best, cutoff = -1, None
    for threshold in sorted({0.} | {abs(x) for x,_,_ in pairs}):
        hits = sum(w for x,y,w in pairs if (0 if abs(x)<=threshold else np.sign(x)) == y)
        if hits > best:
            best, cutoff = hits, threshold
    return best/sum(w for _,_,w in pairs), cutoff


class Arithmetic(unittest.TestCase):
    def test_quasi_by_identity(self):
        rows = [binary("b",0.), binary("omitted",0), binary("a",1.)]
        self.assertEqual(audit._quasi(rows,["a","b"]).tolist(),[1,0])
        for bad in [rows[:1],rows+rows,[*rows[:2],dict(rows[2],train_trial_index=1)],
                    [*rows[:2],dict(rows[2],perturbation="noise")]]:
            with self.assertRaises(AssertionError):
                audit._quasi(bad,["a","b"])
        for v in [True, .01, 2, None, float("nan"), "1"]:
            with self.assertRaises(AssertionError):
                audit._quasi([binary("a",1) | {"stats":[dict(name={"name":"quasi_exact_match"},
                                                            mean=v,count=1)]}],["a"])
        for variant in ["absent","repeated","not_one"]:
            row = binary("a",1)
            if variant == "absent":
                row["stats"].pop()
            elif variant == "repeated":
                row["stats"].append(row["stats"][-1])
            else:
                row["stats"][-1]["count"] = 2
            with self.assertRaises(AssertionError):
                audit._quasi([row],["a"])

    def test_threshold_grid(self):
        rng = np.random.default_rng(39322)
        mass = audit._mass(["a","a","b","b","b","c","d"])
        self.assertEqual(mass.tolist(),[3,3,2,2,2,6,6])
        for t in [2,4,7]:
            for _ in range(24):
                x = rng.integers(-2,3,(7,t)).astype(float)
                y = rng.integers(2,size=(7,t))
                expected = slow_pair(x,y,mass)
                z = audit._calibrate(x,y,mass)
                self.assertEqual((z["accuracy"],z["threshold"]),expected)
        for y,x in [(np.ones((3,4),int),np.zeros((3,4))),
                    (np.zeros((3,4),int),np.arange(12.).reshape(3,4))]:
            w = np.ones(3,int)
            self.assertEqual(tuple(audit._calibrate(x,y,w).values()),slow_pair(x,y,w))

    def test_equal_component_mass_and_persistent_ties(self):
        y = np.array([[1,0,1,0,0],[0,1,0,1,1],[0,1,0,1,1]])
        scores = {tag:y.astype(float) for tag in reversed(audit.REWARD)}
        z = audit._history(scores,y,["first","second","second"])
        self.assertEqual(z["P"],"l1")
        self.assertEqual(z["order"],list(range(5)))
        x = np.array([[9.,8,9,8,9],[9,8,9,8,10],[0,1,2,2,1]])
        self.assertEqual(audit._actions(x,[3,1,2,0,4]).tolist(),[[3,2,2],[3,2,4],[3,3,3]])

    def test_equal_group_intervals_and_linked_draws(self):
        group = np.array(["b","b","a","z","f","f","f"])
        donor = np.array(["u","u","v","v","w","w","w"])
        x = np.array([[1,0],[0,-1],[-1,-1],[1,1],[0,1],[0,0],[0,0]])
        for linked in [group,donor]:
            rng = np.random.default_rng(1712)
            draws = 519
            values = []
            for i in range(draws+1):
                mult = {g:(rng.standard_exponential() if i else 1) for g in sorted(set(linked))}
                weights = [mult[d]/np.count_nonzero(group==g) for g,d in zip(group,linked)]
                values.append(np.average(x,axis=0,weights=weights)*100)
            sorted_draws = np.sort(values[1:],axis=0)
            k = int(.025*(1+draws))
            z = audit._intervals(x,group,linked,draws,1712)
            for j,r in enumerate(z):
                np.testing.assert_allclose([r["point"],r["lower"],r["upper"]],
                    [values[0][j],sorted_draws[k-1,j],sorted_draws[-k,j]],rtol=0,atol=1.e-11)
        with self.assertRaises(AssertionError):
            audit._intervals(x,group,list("abcdefg"),draws,1712)

    def test_replay_closed_and_open_remain_distinct(self):
        ids = dict(select=[True,True,False,False,False],
                   groups=list("abcdd"),wrong_groups=list("xxyyy"))
        train = np.array([[1,1,1,0,0],[1,1,0,0,0]])
        y = np.vstack([train, [[0,1,0,0,1],[1,0,0,0,0],[1,0,0,0,0]]])
        scores = {}
        for cell in audit.CELLS:
            scores[cell] = x = {tag:np.zeros_like(y,float) for tag in audit.TAGS}
            x["q4"][:2] = train
            x["tulu"][:2] = 1-train
            # P chosen on CQ must remain q4 in CE regardless of CE history.
            if cell=="ce":
                x["q4"][:2] = -train
                x["l1"][:2] = train
            x["q4"][2:,1] = 1
            x["q4"][2:,4] = 2
            if cell=="ce":
                x["ms24"][2:,4] = 1
            if cell=="cw":
                x["ms24"][2:,4] = 1
                x["o332"][2:,4] = 1
        r = audit._analyze(ids,{"c":y,"o":1-y},scores,draws=199)
        self.assertEqual(r["history"]["c"]["P"],"q4")
        self.assertEqual(r["history"]["o"]["P"],"tulu")
        self.assertEqual(r["history"]["o"]["order"],[3,4,2,0,1])
        self.assertEqual(r["cells"]["ce"]["P"],r["cells"]["ce"]["q4"])
        # First assessment group changes 0 -> 1, second 1 -> 0, cancelling.
        self.assertEqual(r["primary"]["D_E"]["point"],0)
        scores["ce"]["ms24"][3:,4] = 0.
        r = audit._analyze(ids,{"c":y,"o":1-y},scores,draws=199)
        for key in ("D_E","D_E-D_Q","D_E-D_W"):
            self.assertAlmostEqual(r["primary"][key]["point"],100/6)
        self.assertEqual(r["primary"]["P_S-A"]["point"],0)
        self.assertEqual(r["primary"]["P_S-H"]["point"],0)
        self.assertEqual(r["cells"]["cq"]["P"]["H"]["point"],50)
        self.assertAlmostEqual(r["donor_linked"]["D_E-D_W"]["lower"],100/6)


def archive(**arr):
    stream = io.BytesIO()
    np.savez(stream,**arr)
    return stream.getvalue()


def encoded(obj,sort=False):
    return json.dumps(obj,sort_keys=sort).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


class InMemoryReplay(unittest.TestCase):
    def setUp(self):
        self.db = db = {}
        stack = ExitStack()
        self.addCleanup(stack.close)
        # Block every actual path used by the checker, even for NPZ loading.
        real_load = np.load
        stack.enter_context(patch.object(Path,"open",lambda p,*a,**kw:io.BytesIO(db[p])))
        stack.enter_context(patch.object(Path,"is_file",lambda p:p in db))
        stack.enter_context(patch.object(Path,"is_symlink",lambda p:False))
        stack.enter_context(patch.object(np,"load",lambda p,**kw:real_load(io.BytesIO(db[p]),**kw)))
        self.forecast = db[audit.FORECAST] = encoded({"sealed":True})
        self.assessment = db[audit.ASSESSMENT] = encoded({"forecast":digest(self.forecast)})
        self.stack = stack

    def test_gate(self):
        f,a = self.forecast,self.assessment
        audit._gate(digest(f),digest(a))
        for sealed in [False,1,"true",None]:
            bad = self.db[audit.FORECAST] = encoded({"sealed":sealed})
            cross = self.db[audit.ASSESSMENT] = encoded({"forecast":digest(bad)})
            with self.assertRaises(PermissionError):
                audit.audit(digest(bad),digest(cross))
        self.db[audit.FORECAST] = f
        with self.assertRaises(PermissionError):
            audit.audit(digest(f),digest(cross))
        self.db[audit.ASSESSMENT] = a
        for args in [(digest(f),digest(f)),(digest(a),digest(a))]:
            with self.assertRaises(PermissionError):
                audit.audit(*args)
        del self.db[audit.ASSESSMENT]
        with self.assertRaises(PermissionError):
            audit.audit(digest(f),digest(a))

    def signal_archive(self,tag,n):
        db = self.db
        base = helm_stage.BASE
        random = np.random.default_rng(410)
        size = 79
        pointers = np.arange(n*31*5).reshape(-1,31).astype("<i4") % size
        tok = base/"tokens"/tag/"all.npz"
        db[tok] = archive(ref=pointers)
        enc = audit.EVID/("helm_enc_"+tag+".json")
        db[enc] = encoded(dict(pins={"rank2/evidence/helm_enroll.json":digest(db[helm_enroll.MANIFEST])},
                tag=tag,rows=n,order=audit.CELLS,file=digest(db[tok]),token=dict(sig=dict(ref=digest(pointers.tobytes())))))
        plan = dict(tag=tag,encoded=digest(db[enc]),blocks=2,unique=size,seed=2026123181)
        root = base/"scores"/tag
        db[root/"plan.json"] = encoded(plan)
        files, cells = {}, {}
        signal = random.integers(-6,6,(size,2)).astype(np.float32)
        signal[:,1] = .1 if tag in audit.DIRECT else 0

        def put(name,idx):
            key = digest(encoded([plan,name],True))
            value = signal[idx]
            path = root/(name+".npz")
            db[path] = archive(key=key,ids=idx,value=value,sig=digest(value.tobytes()))
            files[path.name] = digest(db[path])

        for i,idx in enumerate(np.array_split(random.permutation(size),2)):
            put(f"part{i:04d}",idx)
        rng = np.random.default_rng(plan["seed"])
        for i,cell in enumerate(audit.CELLS):
            ix = pointers[i*n:(i+1)*n]
            cells[cell] = dict(signal=digest(signal[ix].tobytes()),parity=dict(pearson=1.0))
            put("native_"+cell,np.sort(rng.choice(np.arange(size),48,replace=False)))
        report = dict(plan=plan,first=0,stop=2,signal=digest(signal.tobytes()),files=files,cells=cells)
        db[audit.EVID/("helm_score_"+tag+".json")] = db[root/"complete.json"] = encoded(report)
        return signal[pointers,0].reshape(5,n,31)

    def test_synthetic_complete_replay(self):
        db = self.db
        st = helm_stage
        names = [f"Model{i:02}" for i in range(31)]
        ids = dict(indices=[0,2,3,4,5,6],questions=list("abcdef"),passages=list("123456"),
                   groups=list("abcdef"),wrong_groups=list("aabbcc"),select=[True]*2+[False]*4)
        meta = dict(mapping="fixture",screen=dict(descriptive_only=True),
                    suites={k:dict(systems=names) for k in audit.CELLS})
        db[helm_enroll.MANIFEST] = encoded(meta)
        db[Path(audit.__file__)] = b"fixture"
        staged = dict(systems=names,files={})
        samples = dict(ids=list("ABCDEFG"),complete=[True]*7,systems=names,
                       groups=list("aXbcdef"),passages=list("1X23456"))
        self.stack.enter_context(patch.object(helm_enroll,"enrollment",lambda:(meta,ids)))
        self.stack.enter_context(patch.object(st,"check_manifest",lambda:staged))
        self.stack.enter_context(patch.object(st,"ids",lambda _:samples))
        self.stack.enter_context(patch.object(st,"raw_path",lambda f,m,k:st.BASE/f/m/k))
        index = {}
        self.stack.enter_context(patch.object(st,"manifest",lambda folder:index[folder]))
        filename = "per_instance_stats.json"
        for m,folder in enumerate(("closedbook","openbook_longans")):
            index[folder] = {}
            staged["files"][folder] = {}
            for j,name in enumerate(names):
                rows = [binary(k,int((j==0) ^ bool(m))) for k in reversed(samples["ids"])]
                data = gzip.compress(encoded(rows))
                db[st.raw_path(folder,name,filename)] = data
                staged["files"][folder][name] = {filename:digest(data)}
                checksum = hashlib.md5(data,usedforsecurity=False).digest()
                index[folder][name,filename] = dict(size=len(data),md5Hash=base64.b64encode(checksum).decode())
        for tag in audit.TAGS:
            expected = self.signal_archive(tag,6)
            scores,_ = audit._scores(st.BASE,tag,6)
            for j,k in enumerate(audit.CELLS):
                np.testing.assert_array_equal(scores[k],expected[j])
        result = audit.audit(digest(self.forecast),digest(self.assessment))
        self.assertEqual(result["history"]["c"]["order"][0],0)
        self.assertEqual(result["history"]["o"]["order"][0],1)
        self.assertEqual(result["draws"],16384)
        for arm in result["cells"].values():
            for value in arm.values():
                self.assertEqual(value["H"]["point"],100)
        json.dumps(result,allow_nan=False)
        db[st.BASE/"scores"/"l1"/"part0001.npz"] += b"x"
        with self.assertRaises(AssertionError):
            audit.audit(digest(self.forecast),digest(self.assessment))


if __name__ == "__main__":
    unittest.main()
