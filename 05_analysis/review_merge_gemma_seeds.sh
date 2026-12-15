#!/bin/bash
# Make seeds 2 and 3 of Gemma's evidence cards part of the main results (docs/deviations.md, entry 40).
# Copies the new runs next to seed 1 (nothing is overwritten), changes the two lists of seeds and makes all numbers and figures again.
# Run once from anywhere:  bash 05_analysis/review_merge_gemma_seeds.sh      Old summaries: 04_evaluation/runs_review/before_gemma_merge/
set -e
cd "${1:-$(dirname "$0")/..}"
PY=${PY:-.venv/bin/python}; R=04_evaluation/runs_review; T=04_evaluation/runs; B=$R/before_gemma_merge
[ -e $B ] && { echo "$B exists: already merged?"; exit 1; }
mkdir -p $B/judge3 $B/probe $B/probe2 $B/year_swap
cp 05_analysis/*.json 05_analysis/paper_numbers.py 03_experiments/stale_probe.py $B/
cp $T/judge3/*.json $B/judge3/; cp $T/probe/summary.json $B/probe/; cp $T/probe2/summary.json $B/probe2/; cp $R/year_swap/summary.json $B/year_swap/
for s in 2 3; do
  t=long_e3_s$s
  mkdir -p $T/$t $T/judge3/oss/$t $T/judge3/granite/$t
  cp -rn $R/$t/gemma4 $T/$t/
  for j in oss granite; do cp -rn $R/judge3/$j/$t/gemma4 $T/judge3/$j/$t/; done
  cp -n $R/probe/gemma4__$t* $T/probe/; cp -n $R/probe2/gemma4__$t* $T/probe2/; cp -n $R/probe2_swap/gemma4__$t* $R/year_swap/
done
sed -i 's/"gemma4": \["long_e3_s1"\]/"gemma4": ["long_e3_s1", "long_e3_s2", "long_e3_s3"]/' 05_analysis/paper_numbers.py
sed -i 's/("long_e3", 3 if m == "llama" else 1)/("long_e3", 1 if m == "phi4" else 3)/' 03_experiments/stale_probe.py
grep -q 'long_e3_s3"\], *$\|"gemma4": \["long_e3_s1", "long_e3_s2", "long_e3_s3"\]' 05_analysis/paper_numbers.py
grep -q '1 if m == "phi4" else 3' 03_experiments/stale_probe.py
$PY 04_evaluation/judge/judge3.py --summary > /dev/null
for o in --summary --two-docs-summary --swap-years-summary; do $PY 03_experiments/stale_probe.py $o > /dev/null; done
for f in paper_numbers multiple_comparisons negative_cards make_figures review_judged review_exact_match review_exact_vs_judged review_quote_retrieval review_refusal; do
  $PY 05_analysis/$f.py > /dev/null; done
$PY 05_analysis/review_tables.py --final > /dev/null      # quote_cut and by_kind for the paper build
echo "Done. Next: copy 05_analysis/fig/fig1_teaser.pdf and fig3_retrieval.pdf to the paper, change the caption in make_tables.py, build."
