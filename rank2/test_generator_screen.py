"""Synthetic prompt and key fixtures only, with no dependency on local study data."""
import io
import json
import unittest
from unittest.mock import patch

import pyarrow as pa

from rank2 import generator_screen as screen


def alt(i, q, gen="alt"):
    return gen, "test", i, "math", screen.norm(q)


class PromptScreen(unittest.TestCase):
    def test_exact_id_versus_question_overlap(self):
        old = [("gsm","A","deployment","one"),
               ("math_extra","B","selection","two"),
               ("rb",13,"pilot","three"),
               ("ppe",56,None,"four")]
        rows = [alt("A","ONE"),alt("a2","  ＯＮＥ "),alt("B","two"),alt("13","three"),
                alt("x","four"),alt("new","five")]
        stats, join = screen.overlap(old,rows)
        z = stats["alt/test"]
        self.assertEqual([z[k] for k in ("id","normalized","component","fresh")],[2,5,5,1])
        self.assertEqual(z["prior/ppe/normalized"],1)
        self.assertEqual(z["retained/rb/pilot/normalized"],1)
        self.assertEqual(z["clean_paired/deployment"],1)
        self.assertEqual({x["id"] for x in join if x["clean_paired"]},{"A","B"})
        self.assertEqual({x["id"] for x in join if x["fresh_disjoint"]},{"new"})
        self.assertNotIn("three",json.dumps(join))
        self.assertNotIn("A",json.dumps(stats))

    def test_near_copy_and_bridge(self):
        first = "alpha beta gamma delta epsilon zeta eta theta"
        second = "iota kappa lambda mu nu xi omicron pi"
        old = [("math_extra","A","deployment",first), ("minerva_math",17,"selection",second)]
        rows = [alt("A",first),alt("wrap","prefix "+first+" "+second)]
        counts, join = screen.overlap(old,rows)
        z = counts["alt/test"]
        self.assertEqual(z["component_only"],1)
        self.assertEqual(z["bridges_roles"],2)
        self.assertEqual(z["paired/deployment"],1)
        self.assertEqual(z["clean_paired/deployment"],0)
        self.assertTrue(all(x["bridges_prior_components"] for x in join))
        self.assertFalse(any(x["fresh"] for x in join))

    def test_short_and_disjoint_allocation(self):
        old = [("gsm","a","pilot","a b c d")]
        words = "one two three four five six seven eight"
        rows = [alt("e",words),alt("e2",words+" extra"),alt("e",words,"other"),
                alt("more","a b c d e")]
        a, joins = screen.overlap(old,rows)
        self.assertEqual((a,joins),screen.overlap(old,reversed(rows)))
        self.assertEqual(a["alt/test"]["alternative/other/id"],1)
        self.assertEqual(a["alt/test"]["cross_setting_component"],2)
        self.assertEqual(sum(x["fresh_local"] for x in joins),3)
        self.assertEqual(sum(x["fresh_disjoint"] for x in joins),2)
        self.assertEqual(sum(x["fresh"] for x in joins),4)

    def test_id_consistency(self):
        with self.assertRaisesRegex(ValueError,"inconsistent prompt"):
            screen.overlap([("gsm","i","deployment","hello")],[alt("i","bye")])
        with self.assertRaisesRegex(ValueError,"duplicate alternate ID"):
            screen.overlap([], [alt("i","a"),alt("i","b")])

    def test_prompt_projection(self):
        raw = json.dumps([dict(prompt="quoted \"and\" backslash \\",
                               other='{"prompt": "inside response"}'),dict(prompt="second")])
        self.assertEqual(list(screen.prompts_only(raw)), ['quoted "and" backslash \\',"second"])
        data = io.BytesIO(b'{"id":"a","question":"  TEST  ","source":"s","kind":"k","gold":"hidden"}\n')
        self.assertEqual(screen.item_table(data), {"a":("s","k","test")})

    def test_candidate_projection(self):
        schema = pa.schema([("question_id",pa.string()),("cand",pa.int64()),
                            ("text",pa.string()),("correct",pa.bool_())])
        with patch.object(screen.pq,"read_schema",return_value=schema), \
             patch.object(screen.pq,"read_table") as read:
            def table(values):
                read.return_value = pa.table(dict(question_id=["a"]*len(values),cand=list(values)))
                return screen.candidates("fixture")
            self.assertEqual(table(range(32))[0],["a"])
            read.assert_called_once_with("fixture",columns=["question_id","cand"],use_threads=False)
            with self.assertRaisesRegex(ValueError,"unexpected slot"):
                table(range(1,33))
            with self.assertRaisesRegex(ValueError,"candidate key"):
                table([0,0])


if __name__ == "__main__":
    unittest.main()
