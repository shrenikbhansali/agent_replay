"""In-memory enrollment tests. No archive reads or score parsing."""
from dataclasses import replace
import io
import json
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from rank2 import opponent_enroll as e


def segment(lp, i, doc, source, eligible=True):
    return e._Segment(lp, i, "test", e.hid(doc), e.hid(source), "", eligible, (0, 0), (0, 0))


def report():
    return dict(panels={lp: {} for lp in e.LPS}, failures=[])


class TestEnrollment(unittest.TestCase):
    def test_eligibility_and_duplicates(self):
        info = {}
        sources = ["Alpha", "x", "y", "[No translation supplied]", " ", "bad", "x", "x", "x"]
        docs = ["news doc1"] * 8 + ["canary synthetic"]
        targets = [("AbC", "AbC", "ＡＢＣ")] * 5 + [("", "one", "x")] * 4
        targets[6] = ("[No translation supplied]", "two", "x")
        masks = {k: [(True, True, True)] * 9 for k in ("mqm", *e.JUDGES)}
        masks["mqm"][1] = (True, False, True)
        masks[e.JUDGES[0]][2] = (False, True, True)
        rows = e._segments("en-de", sources, docs, targets, masks, info)
        self.assertEqual([r.index for r in rows if r.eligible], [0])
        self.assertEqual(rows[0].doc, e.hid("en|news|doc1"))
        self.assertEqual(rows[0].exact, (1, 1))
        self.assertEqual(rows[0].normalized, (2, 3))
        self.assertEqual(info["exclusions"], {"missing_source": 2, "canary": 1,
                         "missing_mqm": 1, "missing_judge": 1, "missing_translation": 3})
        self.assertEqual(len(rows), 6)
        self.assertEqual(e.norm("\t 中文！\nStraße     "), "中文! strasse")

    def test_linkage_and_veto(self):
        # The English directions are linked transitively via unrated bridge rows.
        rows = [segment("en-de", 0, "a", "match"), segment("en-de", 1, "a", "bridge", False),
                segment("en-ru", 0, "b", "bridge", False), segment("en-ru", 1, "b", "indirect"),
                segment("en-ru", 2, "c", "x"), segment("en-ru", 3, "c", "unrated", False),
                segment("zh-en", 0, "d", "match.")]
        keys = e._links(rows[::-1])
        self.assertEqual(keys[e.hid("b")], min(e.hid("b"), e.hid("a")))
        r = report()
        panels = e._split(rows, {"wmt26": {e.hid("match"), e.hid("unrated")}}, r)
        self.assertEqual(r["total"]["removed"]["n"], 2)
        self.assertEqual(r["panels"]["en-ru"]["indirect_removals"], 1)
        self.assertEqual([x.index for x in panels["en-ru"]], [2])
        self.assertEqual([x.index for x in panels["zh-en"]], [0])
        self.assertIn("en-ru/fewer_than_500", r["failures"])
        self.assertNotIn(e.hid("match"), json.dumps(r))

    def test_conversations(self):
        info = {}
        rows = e._segments("en-ru", ["hello", "other"], ["chat doc1 thread_id=3",
                           "chat doc2 thread_id=3"], [("x",), ("x",)], {"mqm": [(True,)]*2}, info)
        self.assertEqual(info["conversation_field_rows"], 2)
        self.assertEqual(len(set(e._links(rows).values())), 1)

    def test_registered_split_and_size_gate(self):
        rows = [segment(lp, i, f"{lp[:2]}|test|{i}", f"{lp[:2]}-{i}")
                for lp in e.LPS for i in reversed(range(600))]
        r = report()
        panels = e._split(rows, {}, r)
        self.assertFalse(r["failures"])
        self.assertEqual(r["total"]["retained"]["components"], 1200)
        self.assertEqual(r["total"]["retained"]["shared_components"], 600)
        for i, (x, y) in enumerate(zip(panels["en-de"], panels["en-ru"])):
            component = e.hid(f"en|test|{i}")
            self.assertEqual((x.index, x.component, y.component, x.history),
                             (i, component, component, y.history))
            self.assertEqual(int(e.hid("rank2-wmt22-history-0" + component)[0], 16) < 8, x.history)
        self.assertEqual(json.loads(json.dumps(r)), r)
        other = report()
        e._split([replace(x, doc="linked") if x.lp == "zh-en" and x.index < 200 else x
                  for x in rows], {}, other)
        self.assertIn("zh-en/component_at_least_one_third", other["failures"])

    def test_older_years_and_src_only(self):
        arrow = ModuleType("pyarrow")
        pq = arrow.parquet = ModuleType("pyarrow.parquet")
        batch = SimpleNamespace(schema=SimpleNamespace(names=["src"]),
                                column=lambda i: SimpleNamespace(to_pylist=lambda: [" ＡＢ  "] * 26885))
        batches = Mock(return_value=[batch])
        pq.ParquetFile = Mock(return_value=SimpleNamespace(iter_batches=batches,
                                                          metadata=SimpleNamespace(num_rows=26885)))
        old = dict(program="h", inventory=[f"wmt{j}/sources/x.txt" for j in (23, 24, 25)]
                   + ["wmt23/human-scores/ignored.seg.score"])
        newer = dict(code="h", source={"wmt26-grand.parquet": ["name", "h"]})
        def file(z, name):
            self.assertIn("/sources/", name)
            return SimpleNamespace(open=lambda **kwargs: io.StringIO(" ab\n\nＣ\n"))
        info = {}
        with patch.dict("sys.modules", {"pyarrow": arrow, "pyarrow.parquet": pq}), \
             patch.object(e, "_read", side_effect=[old, newer]), patch.object(e, "_path", file), \
             patch.object(e, "MT", MockPath()), patch.object(e, "sha", return_value="h"):
            used = e._prior(info)
        self.assertEqual(batches.call_args.kwargs["columns"], ["src"])
        self.assertEqual(used["wmt26"], {e.hid("ab")})
        self.assertEqual(used["wmt23"], {e.hid("ab"), e.hid("c")})
        self.assertEqual(info["wmt25"]["valid"], 2)

    def test_verification_and_failure(self):
        signed = dict(job="100", passed=True, pins={}, membership="h")
        manifest = Mock()
        manifest.is_symlink.return_value = False
        manifest.read_bytes.return_value = json.dumps(signed).encode()
        with patch.object(e, "MANIFEST", manifest), patch.object(e, "pins", return_value={}), \
             patch.object(e, "sha", return_value="h"), patch.object(e, "_build") as build:
            build.return_value = signed, {}
            self.assertEqual(e.verify(), (signed, {}))
            build.return_value = dict(signed, failures=[], membership="altered"), {}
            with self.assertRaises(AssertionError):
                e.verify()
        with patch.object(e, "pins", return_value={}), patch.object(e, "_read", side_effect=[
                dict(program="h", plan="h", source="t", counts={lp: dict(n=100) for lp in e.LPS}),
                dict(source="t")]), patch.object(e, "sha", return_value="h"), \
                patch.object(e, "_load", side_effect=RuntimeError("private row")):
            failed, panels = e._build("101")
        self.assertFalse(failed["passed"])
        self.assertEqual(panels, {})
        self.assertEqual(failed["panels"]["en-de"]["n"], 100)
        self.assertNotIn("private row", json.dumps(failed))


class MockPath:
    def __truediv__(self, name):
        return self

    def is_symlink(self):
        return False


if __name__ == "__main__":
    unittest.main()
