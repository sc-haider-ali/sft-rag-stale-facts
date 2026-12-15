"""All numbers, tables and figures of the paper with extra Gemma seeds of the evidence cards, in a separate folder.

Copies the analysis code and the result files to 04_evaluation/runs_review/overlay/, adds the new seeds there, changes the two
lists of seeds in the copied code and runs the normal pipeline on the copy. Nothing outside the folder is written. Then it
prints every number that differs from the current paper_numbers.json.
Run:  .venv/bin/python 05_analysis/review_overlay.py --seeds 2,3        (no --seeds: must reproduce the current numbers)
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "04_evaluation/runs_review"
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="")
ap.add_argument("--out", default=str(REVIEW / "overlay"))
ap.add_argument("--src", default=str(REVIEW), help="folder with the runs of the new seeds")
a = ap.parse_args()
seeds, O, SRC = [int(s) for s in a.seeds.split(",") if s], Path(a.out), Path(a.src)
M = "gemma4"


def patch(path, old, new):
    t = path.read_text(encoding="utf-8")
    assert t.count(old) == 1, (path, old, t.count(old))
    path.write_text(t.replace(old, new), encoding="utf-8")


def run(*cmd):
    r = subprocess.run([sys.executable, *cmd], cwd=O, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{cmd}\n{r.stdout[-1500:]}\n{r.stderr[-3000:]}")


shutil.rmtree(O, ignore_errors=True)
for d in ["03_experiments", "04_evaluation/runs_review", "06_paper"]:
    (O / d).mkdir(parents=True)
code = shutil.ignore_patterns("__pycache__", "adapters", "*.safetensors", "*.log")
for p in (ROOT / "03_experiments").iterdir():
    if p.is_file():
        shutil.copy(p, O / "03_experiments")
shutil.copytree(ROOT / "03_experiments/c1_rag_only", O / "03_experiments/c1_rag_only", ignore=code)
for p in ROOT.joinpath("03_experiments").iterdir():            # code folders without data
    if p.is_dir() and not (O / "03_experiments" / p.name).exists() and p.name not in ("adapters", "__pycache__"):
        (O / "03_experiments" / p.name).symlink_to(p)
new_dirs = {"nrshort", "nrlong", "raft", "raftgold"}           # adapters of the review that are not part of the main tables
for f in (ROOT / "03_experiments/adapters").glob("*/*/*.json*"):
    tag, s = f.parent.name.rsplit("_e", 1)[0], f.parent.name
    extra = f.parents[1].name == M and s in ("long_e3_s2", "long_e3_s3") and int(s[-1]) not in seeds
    if tag not in new_dirs and not extra and f.stat().st_size < 5e7:
        d = O / "03_experiments/adapters" / f.parents[1].name / s
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, d)
shutil.copytree(ROOT / "04_evaluation/runs", O / "04_evaluation/runs", ignore=shutil.ignore_patterns("zz_*", "backup_*"))
shutil.copytree(ROOT / "04_evaluation/judge", O / "04_evaluation/judge", ignore=code)
shutil.copytree(REVIEW / "year_swap", O / "04_evaluation/runs_review/year_swap")
for p in (ROOT / "04_evaluation").iterdir():
    if not (O / "04_evaluation" / p.name).exists():
        (O / "04_evaluation" / p.name).symlink_to(p)
(O / "02_dataset").symlink_to(ROOT / "02_dataset")             # read only
for p in ROOT.iterdir():                                        # shared code and the rest, read only
    if p.is_dir() and not p.name.startswith(".") and not (O / p.name).exists() and p.name != "05_analysis":
        (O / p.name).symlink_to(p)
shutil.copytree(ROOT / "05_analysis", O / "05_analysis", ignore=code)
shutil.copytree(ROOT / "06_paper/paper", O / "06_paper/paper", ignore=code)

for s in seeds:                                                # the new seeds, put where seed 1 is
    t = f"long_e3_s{s}"
    shutil.copytree(SRC / t / M, O / "04_evaluation/runs" / t / M, dirs_exist_ok=True)
    for j in ["oss", "granite"]:
        shutil.copytree(SRC / "judge3" / j / t / M, O / "04_evaluation/runs/judge3" / j / t / M, dirs_exist_ok=True)
    for src, dst in [("probe", "runs/probe"), ("probe2", "runs/probe2"), ("probe2_swap", "runs_review/year_swap")]:
        for f in (SRC / src).glob(f"{M}__{t}*"):
            shutil.copy(f, O / "04_evaluation" / dst)
if seeds:
    tags = [f"long_e3_s{s}" for s in [1, *seeds]]
    patch(O / "05_analysis/paper_numbers.py", '"gemma4": ["long_e3_s1"]', f'"gemma4": {json.dumps(tags)}')
    if seeds == [2, 3]:
        patch(O / "03_experiments/stale_probe.py", '("long_e3", 3 if m == "llama" else 1)', '("long_e3", 1 if m == "phi4" else 3)')
    run("04_evaluation/judge/judge3.py", "--summary")
    run("03_experiments/stale_probe.py", "--summary")
    run("03_experiments/stale_probe.py", "--two-docs-summary")
    run("03_experiments/stale_probe.py", "--swap-years-summary")
for s in ["paper_numbers.py", "multiple_comparisons.py", "negative_cards.py", "make_figures.py"]:
    run(f"05_analysis/{s}")
run("06_paper/paper/make_tables.py")

# the review analyses (quote cut, exact match, refusal words, split by kind) on the same copy
for p in REVIEW.iterdir():
    d = O / "04_evaluation/runs_review" / p.name
    if p.is_dir() and not d.exists() and p.name not in ("overlay", "logs"):
        d.symlink_to(p)                                         # read only
for s in ["review_judged.py", "review_exact_match.py", "review_exact_vs_judged.py", "review_quote_retrieval.py", "review_refusal.py"]:
    run(f"05_analysis/{s}")
run("05_analysis/review_tables.py")


def flat(x, k=""):
    if isinstance(x, dict):
        for a_, v in x.items():
            yield from flat(v, f"{k}/{a_}")
    elif isinstance(x, list):
        yield k, json.dumps(x)
    else:
        yield k, x


for name in ["paper_numbers.json", "multiple_comparisons.json", "negative_cards.json", "review_exact_match.json", "review_exact_vs_judged.json",
             "review_quote_retrieval.json", "review_refusal.json"]:
    old, new = (dict(flat(json.load(open(p / "05_analysis" / name)))) for p in (ROOT, O))
    diff = [k for k in sorted({*old, *new}) if old.get(k) != new.get(k)]
    print(f"\n== {name}: {len(diff)} of {len(new)} values differ")
    for k in diff:
        print(f"  {k}: {old.get(k)} -> {new.get(k)}")
for f in sorted((O / "06_paper/paper/tables").glob("*.tex")):
    g = ROOT / "06_paper/paper/tables" / f.name
    if not g.exists() or g.read_text() != f.read_text():
        print("table differs:", f.name)
