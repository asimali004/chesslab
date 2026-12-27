import json
import tempfile
from pathlib import Path
import unittest

from chesslab.core import DataError, evaluate, expected, generate
from chesslab.report import export_csv, export_html, load_runs, validate_run


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.cases = generate(4,1,3,[8])
        self.predictions = [{"id": c["id"], "answer": expected(c)[0]} for c in self.cases]

    def test_mode_separation_and_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for mode in ["oracle", "tool-free", "tool-assisted"]:
                run = evaluate(self.cases,self.predictions,"<script>example</script>",mode)
                path = root/(mode+".json")
                path.write_text(json.dumps(run))
                paths.append(str(path))
            runs = load_runs(paths)
            self.assertEqual([r["mode"] for r in runs],["tool-free","tool-assisted","oracle"])
            export_html(runs,root/"dashboard.html")
            html = (root/"dashboard.html").read_text()
            self.assertIn("&lt;script&gt;example&lt;/script&gt;",html)
            self.assertNotIn("<script>example</script>",html)
            export_csv(runs,root/"dashboard.csv")
            self.assertEqual(len((root/"dashboard.csv").read_text().splitlines()),4)

    def test_mismatched_dataset_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for seed in [4,5]:
                cases = generate(seed,1,3,[8])
                path = root/(str(seed)+".json")
                path.write_text(json.dumps(evaluate(cases,[],"x","tool-free")))
                paths.append(str(path))
            with self.assertRaises(DataError):
                load_runs(paths)

    def test_tampered_run_fails(self):
        run = evaluate(self.cases,self.predictions,"x","tool-free")
        run["passed"] = 0
        with self.assertRaises(DataError):
            validate_run(run)


if __name__ == "__main__":
    unittest.main()
