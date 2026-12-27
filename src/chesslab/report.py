"""Export verified runs; never compare different case sets or mix access modes."""
from __future__ import annotations

import csv
from html import escape
import json
from pathlib import Path

from .core import DataError, MODES


def validate_run(run: dict) -> None:
    required = {"schema", "model", "mode", "dataset_sha256", "passed", "total", "accuracy", "by_category", "results", "attempted", "missing"}
    if not required <= run.keys() or run["schema"] != "chesslab-run-v1" or run["mode"] not in MODES:
        raise DataError("Invalid run schema or mode")
    results = run["results"]
    if not isinstance(results, list) or not results or any(not isinstance(x.get("correct"), bool) for x in results):
        raise DataError("Invalid result rows")
    if len({x["id"] for x in results}) != len(results):
        raise DataError("Duplicate result IDs")
    passed = sum(x["correct"] for x in results)
    total = len(results)
    if (run["passed"], run["total"], run["accuracy"]) != (passed, total, passed / total):
        raise DataError("Run score does not match results")
    groups = {}
    for row in results:
        g = groups.setdefault(row["category"], {"passed": 0, "total": 0})
        g["passed"] += int(row["correct"])
        g["total"] += 1
    if groups != run["by_category"]:
        raise DataError("Run category counts do not match results")
    if run["attempted"] + run["missing"] != total or run["missing"] != sum(x.get("reason") == "missing" for x in results):
        raise DataError("Run missing/attempted counts do not match results")


def load_runs(paths: list[str]) -> list[dict]:
    runs = []
    for path in paths:
        with Path(path).open(encoding="utf-8") as fh:
            run = json.load(fh)
        validate_run(run)
        run = dict(run)
        run["run_file"] = Path(path).name
        runs.append(run)
    if not runs:
        raise DataError("No run files supplied")
    if len({r["dataset_sha256"] for r in runs}) != 1:
        raise DataError("Different case-set hashes cannot share one leaderboard")
    signature = {(x["id"], x["category"], x["task"]) for x in runs[0]["results"]}
    if any({(x["id"], x["category"], x["task"]) for x in r["results"]} != signature for r in runs):
        raise DataError("Case IDs/categories do not match despite identical reported hash")
    return sorted(runs, key=lambda r: (MODES.index(r["mode"]), -r["accuracy"], r["model"].casefold(), r["run_file"]))


def export_csv(runs: list[dict], output: Path) -> None:
    categories = sorted(runs[0]["by_category"])
    fields = ["model", "mode", "run_file", "passed", "total", "accuracy", "attempted", "missing", "dataset_sha256"]
    fields += [f"{group}_{metric}" for group in categories for metric in ("passed", "total")]
    with output.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            record = {field: run[field] for field in fields if field in run}
            for group in categories:
                record.update({f"{group}_{metric}": run["by_category"][group][metric] for metric in ("passed", "total")})
            writer.writerow(record)


def export_html(runs: list[dict], output: Path) -> None:
    e = lambda x: escape(str(x), quote=True)
    categories = sorted(runs[0]["by_category"])
    panels = []
    for mode in MODES:
        rows = []
        for run in [r for r in runs if r["mode"] == mode]:
            pct = run["accuracy"] * 100
            cells = "".join(f"<td>{r['passed']}/{r['total']}</td>" for group in categories for r in [run["by_category"][group]])
            rows.append(f"<tr><th>{e(run['model'])}<small>{e(run['run_file'])}</small></th><td>{run['passed']}/{run['total']}<div class='track'><span style='width:{pct:.3f}%'></span></div><b>{pct:.1f}%</b></td><td>{run['attempted']}/{run['total']}</td>{cells}</tr>")
        if rows:
            label = {"tool-free": "Tool-free model responses", "tool-assisted": "Tool-assisted model responses", "oracle": "Deterministic baselines / oracles (not model scores)"}[mode]
            header = "".join(f"<th>{e(x.replace('_',' '))}</th>" for x in categories)
            panels.append(f"<section data-mode='{mode}'><h2>{label}</h2><div class='table'><table><thead><tr><th>Model/run</th><th>Exact accuracy</th><th>Attempted</th>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>")
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ChessLab / Evaluation dashboard</title><style>
:root{{--ink:#17222e;--muted:#566678;--teal:#16a085;--paper:#f5f7fa}}
*{{box-sizing:border-box}}body{{margin:0;font:16px/1.5 system-ui,sans-serif;color:var(--ink);background:var(--paper)}}main{{max-width:1300px;margin:auto;padding:32px}}header{{background:#142a3a;border-radius:18px;padding:32px;color:#fff}}header p{{color:#c7d9e1}}.eyebrow{{color:#7ce5bc;text-transform:uppercase;letter-spacing:.16em;font-weight:700;font-size:.8rem}}h1{{margin:.35rem 0;font-size:clamp(2rem,5vw,3.3rem)}}h2{{font-size:1.3rem}}.hash{{font:12px monospace;overflow-wrap:anywhere}}section{{background:#fff;padding:20px;border-radius:14px;margin:20px 0;box-shadow:0 2px 10px #0001}}.table{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;text-align:left;font-size:.9rem}}th,td{{border-bottom:1px solid #dce3e8;padding:12px;vertical-align:top}}th small{{display:block;font-weight:400;color:var(--muted)}}.track{{height:8px;min-width:100px;background:#e7ebef;border-radius:5px;margin:6px 0}}.track span{{height:100%;display:block;background:var(--teal);border-radius:5px}}label{{font-weight:600}}select{{margin:.5rem;padding:.6rem;border:1px solid #aab8c3;border-radius:8px;background:white}}footer{{color:var(--muted);font-size:.9rem}}
</style></head><body><main><header><p class="eyebrow">♞ ChessLab / exact chess evaluation</p><h1>One case set. Transparent scores.</h1><p>{len(runs)} run(s) • {runs[0]['total']} cases • Exact answers only • Missing predictions score zero</p><div class="hash">Case SHA-256: {e(runs[0]['dataset_sha256'])}</div></header><p><label for="filter">Access mode:</label> <select id="filter"><option value="all">All (separate panels)</option><option value="tool-free">Tool-free</option><option value="tool-assisted">Tool-assisted</option><option value="oracle">Oracle/baselines</option></select></p>
{''.join(panels)}<footer>Scores compare identical case IDs and dataset hashes. Access mode is supplied by the evaluator, not independently attested. An oracle or heuristic is not a model. A generated sample does not establish general chess ability. No external scripts or services.</footer></main><script>document.getElementById('filter').addEventListener('change',function(){{for(const s of document.querySelectorAll('section[data-mode]'))s.hidden=this.value!=='all'&&s.dataset.mode!==this.value;}});</script></body></html>"""
    output.write_text(html, encoding="utf-8")
