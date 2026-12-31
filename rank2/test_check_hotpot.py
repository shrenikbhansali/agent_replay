"""Pure synthetic replay. No benchmark data or model files."""
import copy
import hashlib
import json
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import rank2

import numpy as np
from scipy.stats import t as student

from rank2 import check_hotpot as ch
from rank2.hotpot_grade import grade_strings, normalize


def fixture():
    rng = np.random.default_rng(5661)
    groups = np.repeat([f"u{i}" for i in range(15)], [1, 2, 1, 1, 2, 4, 1, 3, 2, 1, 1, 4, 3, 1, 2])
    history = np.array([int(g[1:]) < 10 for g in groups])
    n = len(groups)
    same = np.arange(n) % 3 == 0
    names = ["", "the", "Gold", "THE gold.", "rýže", "X !", "no", "yes", "red", "red fox"]
    ans = rng.choice(names, (n, 19)).astype(object)
    refs = rng.choice(["a red fox", "x", "rýže", "gold", "no", "yes", "absent"], n)
    by_arm = rng.integers(0, 4, size=(3, n, len(names), 3)).astype(float)
    by_arm[2, same] = by_arm[1, same]
    by_arm[:, 0] = 0.
    x = {}
    for index, g in enumerate("co"):
        for j, arm in enumerate("qre"):
            x[g+arm] = np.asarray([[by_arm[j, row, names.index(a)] for a in subset]
                                   for row, subset in enumerate(ans[:, index*8:index*8+8])])
    b = ch.Bank(np.arange(n), groups, history, ans,
                np.vectorize(normalize, otypes=[object])(ans), x, same)
    return b, refs


def order(y):
    return list(map(int, np.argsort(-(y[:, :8]+y[:, 8:16]).sum(0), kind="stable"))), int(
        y[:, 8:16].sum(0).argmax())


def manual(panel, rows, priority, single):
    d = {k: [] for k in ch.LEVELS}
    for i in rows:
        for cell in ch.CELLS:
            for k in (4, 8):
                best = [max(priority[:k], key=lambda h: panel.scores[cell][i, h, j])
                        for j in range(3)]
                d[cell+str(k)].append(np.asarray(best)+(8 if cell.startswith("o") else 0))
        d["solve_r"].append([16, 17, 18])
        d["single_o"].append([single+8]*3)
        seq = [normalize(panel.answers[i, j+8]) for j in priority]
        idx = int(np.argmax([seq.count(a) for a in seq]))
        d["vote_o"].append([8+priority[idx]]*3)
    return {k: np.asarray(v) for k, v in d.items()}


def metrics(d, grade):
    v = {k: np.take_along_axis(grade, a, axis=1).mean(1) for k, a in d.items()}
    delta = v["cr8"] - v["cr4"]
    return v, {
        "I": delta - (v["oq8"]-v["oq4"]), "D_CR": delta,
        "D_CR-CQ": delta - (v["cq8"]-v["cq4"]), "CR-OQ": v["cr8"]-v["oq8"],
        "CR-solve": v["cr8"]-v["solve_r"], "CR-single": v["cr8"]-v["single_o"],
        "CR-vote": v["cr8"]-v["vote_o"],
    }


def interval_by_enumeration(d, names):
    # Evaluate every represented reference class plus an absent answer on each item.
    extreme = {k: [] for k in ch.TERMS}
    for i, row in enumerate(names):
        y = np.asarray([row == v for v in set(row) | {"none in the roster"}], dtype=float)
        one = {k: np.tile(p[i], (len(y), 1)) for k, p in d.items()}
        for k, z in metrics(one, y)[1].items():
            extreme[k].append([z.min(), z.max()])
    return {k: np.mean(v, 0).tolist() for k, v in extreme.items()}


def se_and_p(z, groups):
    ix = (np.unique(groups)[:, None] == groups).astype(float)
    centered = ix @ (z-z.mean())
    se = float(centered.std(ddof=1)*np.sqrt(len(ix))/len(z))
    p = student.sf(z.mean()/se, df=len(ix)-1) if se else 1.
    return dict(mean=float(z.mean()), se=se, p=float(p))


def records(panel, refs):
    y = grade_strings(panel.answers, refs)
    tr = np.where(panel.history)[0]
    te = np.where(~panel.history)[0]
    em = y["em"]
    seq, single = order(em[tr])
    groups = panel.groups[tr]
    names = sorted(set(groups), key=lambda s: hashlib.sha256(b"rank2-forecast-0"+s.encode()).hexdigest())
    predictions = {k: 0. for k in ch.TERMS}
    folds = []
    for fold in range(5):
        mask = np.isin(groups, names[fold::5])
        rank, top = order(em[tr[~mask]])
        d = manual(panel, tr[mask], rank, top)
        held = metrics(d, em[tr[mask]])[1]
        folds.append(dict(n=int(mask.sum()), order=rank, single=top,
                          predictions={k: float(x.mean()) for k, x in held.items()}))
        for k, z in held.items():
            predictions[k] += float(z.sum()/len(tr))
    d = manual(panel, te, seq, single)
    bounds = interval_by_enumeration(d, panel.classes[te])
    coded = {k: a%8*2 + a//8 for k, a in d.items() if k != "solve_r"}
    for idx, arm in enumerate("qre"):
        coded["solve_"+arm] = np.tile(16+idx+3*np.arange(3), (len(te), 1))
    digest = hashlib.sha256(b"".join(
        k.encode()+b"\0"+bytes(map(int, coded[k].flat)) for k in sorted(coded))).hexdigest()
    frozen = dict(order=seq, single=single, tags=list(ch.TAGS), predictions=predictions, bounds=bounds,
                  actions=digest, folds=folds)
    results = {}
    for metric, arr in y.items():
        v, z = metrics(d, arr[te])
        results[metric] = dict(levels={k: dict(mean=float(a.mean())) for k, a in v.items()},
                               primary={k: se_and_p(a, panel.groups[te]) for k, a in z.items()})
    return frozen, results


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.b, self.refs = fixture()
        self.calls = []

    def grader(self, ids, slots, *, history):
        self.calls.append(history)
        np.testing.assert_array_equal(ids, np.flatnonzero(self.b.history == history))
        np.testing.assert_array_equal(slots, self.b.answers[ids])
        return grade_strings(slots, self.refs[ids])

    def test_complete_independent_replay(self):
        self.assertGreater(ch._align(self.b), 0)
        f, a = records(self.b, self.refs)
        info = ch.replay(self.b, f, a, self.grader)
        self.assertEqual(self.calls, [True, False])
        self.assertGreater(info["tied_maxima"], 0)
        self.assertEqual(info["counts"], dict(predictions=7, bounds=14, levels=30,
                                              mean=14, se=14, p=14, folds=35))
        self.assertTrue(info["action_digest_matched"])
        for v in info["max_abs_error"].values():
            self.assertLess(v, 1e-13)

    def test_refuse_assessment_after_forecast_error(self):
        f, a = records(self.b, self.refs)
        for key in ("order", "actions", "folds", "bounds", "predictions"):
            bad = copy.deepcopy(f)
            if key == "order":
                bad[key].reverse()
            elif key == "actions":
                bad[key] = "0"*64
            elif key == "folds":
                bad[key][1]["n"] += 1
            elif key == "bounds":
                bad[key]["CR-solve"][1] += 1e-4
            else:
                bad[key]["I"] -= 1e-4
            self.calls.clear()
            with self.assertRaises(ValueError):
                ch.replay(self.b, bad, a, self.grader)
            self.assertEqual(self.calls, [True])
        a["f1"]["primary"]["CR-vote"]["se"] += 1e-5
        with self.assertRaises(ValueError):
            ch.replay(self.b, f, a, self.grader)
        self.assertEqual(self.calls[-2:], [True, False])

    def test_duplicate_and_support(self):
        alt = copy.deepcopy(self.b)
        alt.scores["oe"][0, 1, 1] += 1.
        with self.assertRaisesRegex(ValueError, "R and E"):
            ch._align(alt)
        alt = copy.deepcopy(self.b)
        alt.answers[2, 10] = alt.answers[2, 1]
        alt.scores["oq"][2, 2] = alt.scores["cq"][2, 1]+1
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ch._align(alt)

    def test_ties_and_zero(self):
        y = np.zeros((3, 19))
        y[:, 5] = 1
        y[:2, [11, 13]] = 1
        y[:1, [1, 4]] = 1
        seq, single = ch.priority(y)
        self.assertEqual(seq[:4], [5, 3, 1, 4])
        self.assertEqual(single, 3)
        self.b.classes[0, 8:16] = ["", "x", "", "x", "z", "", "n", "x"]
        d, ties = ch.decisions(self.b, np.array([0]), seq, single)
        self.assertEqual(ties, 36)
        np.testing.assert_array_equal(d["vote_o"], [[13]*3])
        np.testing.assert_array_equal(d["cr4"], [[5]*3])
        np.testing.assert_array_equal(d["single_o"], [[11]*3])
        cross = ch.bounds(d, np.array([["common"]*19], object))
        self.assertTrue(all(x == [0, 0] for x in cross.values()))
        self.assertEqual(ch.linked([1., 1., 1.], ["a", "a", "b"]), dict(mean=1., se=0., p=1.))

    def test_release_hashes(self):
        f, a = records(self.b, self.refs)
        blobs = {k: k.encode() for k in ch.REQUIRED}
        pins = {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()}
        blobs[ch.FORECAST] = json.dumps(dict(f, pins=pins)).encode()
        digest = hashlib.sha256(blobs[ch.FORECAST]).hexdigest()
        blobs[ch.ASSESSMENT] = json.dumps(dict(a, pins=pins, forecast_sha256=digest)).encode()
        with patch.object(ch, "_validated", side_effect=lambda root, name: blobs[name]):
            self.assertEqual(ch._locks()[2]["forecast_sha256"], digest)
            blobs[ch.FORECAST] += b"\n"
            with self.assertRaisesRegex(ValueError, "forecast digest"):
                ch._locks()
            blobs[ch.FORECAST] = blobs[ch.FORECAST][:-1]
            blobs["rank2/hotpot_grade.py"] = b"changed"
            with self.assertRaisesRegex(ValueError, "source digest"):
                ch._locks()

    def test_utf8_render_and_classes(self):
        b = self.b
        q = dict(questions=["One?"], r=["a\nb\n\nc\nd"], e=["ž\nx\n\ny\nz"])
        answers = b.answers[:1]
        cells, merged = ch._inputs(q, answers, "READ")
        values = []
        for k in ch.CELLS:
            i = 0 if k.startswith("c") else 8
            prompt = "READ"
            if not k.endswith("q"):
                prompt += "\n\nPassage: "+q[k[1]][0]
            prompt += "\n\nQuestion: One?"
            values.append((json.dumps([prompt, answers[0, i:i+8].tolist()],
                                       ensure_ascii=False)+"\n").encode())
            self.assertEqual(cells[k], hashlib.sha256(values[-1]).hexdigest())
        self.assertEqual(merged, hashlib.sha256(b"".join(values)).hexdigest())
        for s in ["tHE", "yes.", "the!green", "A    Gold", "ß", "Ｆ", "", "x_the'a", "नहीं"]:
            self.assertEqual(ch.canonical(s), normalize(s))

    def test_promoted_banks(self):
        b = self.b
        n = len(b.indices)
        source = dict(questions=["Q"]*n, r=["retrieval"]*n,
                      e=["retrieval" if v else "privileged" for v in b.same],
                      indices=b.indices, groups=b.groups, select=b.history)
        def fake_file(**record):
            return SimpleNamespace(read_bytes=lambda: json.dumps(record).encode())
        def spec(tag):
            return dict(tag=tag, n=n)
        def read(tag):
            index = (ch.SYSTEMS+ch.TAGS).index(tag)
            bank = {"q": b.answers[:, index], "r": b.answers[:, 8+index]}
            return bank, dict(parity=dict(n=24, first=23, text=16), plan=dict(spec=spec(tag)))
        enroll = SimpleNamespace(read=lambda: (None, source), text=SimpleNamespace(INSTRUCTION="Read"))
        gen = SimpleNamespace(read=read, inp=SimpleNamespace(
            path=lambda k: fake_file(pins={}, spec=spec(k)), pins=lambda k: {}))
        hashes, joined = ch._inputs(source, b.answers, "Read")
        enc = SimpleNamespace(SYSTEMS=ch.SYSTEMS, TAGS=ch.TAGS, target=lambda k: fake_file(
            systems=ch.SYSTEMS, rows=n, sources=hashes, merged=joined, order=ch.CELLS))
        scored = SimpleNamespace(e=enc, verified=lambda t: {
            k: (v[:, :, ch.TAGS.index(t)], np.ones((n, 8))) for k, v in b.scores.items()},
            report=lambda k: fake_file(cells={z: dict(native=48, parity=dict(pearson=.99))
                                             for z in ch.CELLS}))
        with patch.multiple(rank2, hotpot_enroll=enroll, hotpot_generate=gen,
                            hotpot_score=scored, create=True), patch.object(
                                ch, "_enrollment", return_value=(b.same, int(b.same.sum()))):
            panel, audit = ch._load()
            np.testing.assert_array_equal(panel.answers, b.answers)
            np.testing.assert_array_equal(panel.classes, b.classes)
            self.assertGreater(audit["literal_pairs"], 0)
            for key in ch.CELLS:
                np.testing.assert_array_equal(panel.scores[key], b.scores[key])
            hashes["cr"] = "invalid"
            with self.assertRaisesRegex(ValueError, "rendered source"):
                ch._load()

    def test_linked_enrollment(self):
        groups = [f"grp{i}" for i in range(7200)]
        labels = sorted(groups, key=lambda g: hashlib.sha256(
            f'["rank2-hotpot-split-1","{g}"]'.encode()).digest())
        groups.extend([labels[0]]*91+[labels[-1]]*109)
        fit = set(labels[:2400])
        z = dict(indices=list(range(7400)), groups=groups, select=[g in fit for g in groups],
                 r_index=[[0, 3]]*7400, e_index=[[0, 3]]*7400, r=["abc"]*7400, e=["abc"]*7400)
        report = dict(eligible=7400, panels={k: dict(hits={"2": n}, n=n, groups=u)
                    for k, n, u in (("history", 2491, 2400), ("assessment", 4909, 4800),
                                    ("all", 7400, 7200))})
        self.assertEqual(ch._enrollment(report, z)[1], 7400)
        z["e_index"][0] = [3, 0]
        with self.assertRaisesRegex(ValueError, "support recovered"):
            ch._enrollment(report, z)


if __name__ == "__main__":
    unittest.main()
