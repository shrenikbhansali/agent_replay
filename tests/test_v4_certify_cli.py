import csv
import tempfile
import shutil
import unittest
from pathlib import Path
from v4.certify_cli import replay
from v4.audit import _read, COLUMNS


class SequentialFiles(unittest.TestCase):
    def test_continue(self):
        original = Path(__file__).resolve().parents[1] / "demo/upgrade/history_a.csv"
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "data.csv"
            folder = Path(tmp) / "run"
            shutil.copyfile(original, file)
            raw = _read(file, COLUMNS)
            ans = replay(file, folder, start=True, pure=True, seed=218)
            self.assertEqual(ans, replay(file, folder))
            self.assertEqual(ans["calls_in_batch"], 8)
            self.assertRaises(FileExistsError, replay, file, folder, start=True)
            self.assertRaises(ValueError, replay, file, folder, pure=True)
            seen = set()
            while ans["state"] == "pending":
                request = Path(ans["requested"])
                rows = list(csv.reader(request.read_text().splitlines()))
                for row in rows[1:]:
                    s, q, empty = row
                    self.assertEqual(empty, "")
                    self.assertNotIn((s, q), seen)
                    seen.add((s, q))
                    row[2] = raw[s][q][1 if s == "one" else 2]
                with request.open("w", newline="") as f:
                    csv.writer(f).writerows(rows)
                ans = replay(file, folder)
            self.assertEqual(ans["decision"], 1)
            self.assertEqual(ans["favored"], "one")
            self.assertEqual(ans["calls"], len(seen))
            self.assertTrue(0 < ans["low"] <= 0.1 <= ans["high"])
            self.assertEqual(ans, replay(file, folder))
            file.write_text(file.read_text() + "\n")
            self.assertRaises(ValueError, replay, file, folder)
            shutil.copyfile(original, file)
            rows[1][2] = 1 - int(rows[1][2])
            with request.open("w", newline="") as f:
                csv.writer(f).writerows(rows)
            self.assertRaises(ValueError, replay, file, folder)

    def test_no_selection_assumption(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "data.csv"
            folder = Path(tmp) / "run"
            file.write_text(",".join(COLUMNS) + "\none,q0,0,1,0,1,1\ntwo,q0,0,0,0,0,0\n")
            self.assertRaises(ValueError, replay, file, folder, start=True, pure=True)
            state = replay(file, folder, start=True)
            self.assertEqual(state["calls_in_batch"], 2)


if __name__ == "__main__":
    unittest.main()
