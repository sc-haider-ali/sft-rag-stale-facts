"""Three-label judge with two independent judges (decided 2026-12-09, docs/deviations.md entry 26).

Replaces the 1-5 rubric for the paper's numbers. Each answer gets exactly one label from each
judge, with the same prompt:
    CORRECT = 100 points    PARTIAL = 50 points    WRONG = 0 points
Judges (both open, both served locally by vLLM, temperature 0, neither has any other role in the
pipeline: the training cards came from Qwen, the reference answers from a separate drafting step,
the tested models are Llama, phi-4 and Gemma):
    oss      openai/gpt-oss-20b                 (serve_judge.sh, port 8001, reasoning "medium")
    granite  ibm-granite/granite-4.0-h-small-FP8 (serve_judge_granite.sh, port 8002)
The paper reports the mean of the two judges' points; each judge and their agreement (Cohen's
kappa) go in the appendix. human_check.csv lists 50 disagreements and 30 agreements for a person.

Run (the judge's server must be up):
  .venv/bin/python 04_evaluation/judge/judge3.py --judge oss --pilot      # validation sanity check
  .venv/bin/python 04_evaluation/judge/judge3.py --judge oss --all        # every test run found
  .venv/bin/python 04_evaluation/judge/judge3.py --summary                # tables + agreement + sheet
Outputs (gitignored): 04_evaluation/runs/judge3/<judge>/<tag|main>/<model>/<C>.jsonl,
                      judge3/summary.json, judge3/agreement.json, judge3/human_check.csv
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_judge import (CONDITIONS, MODELS_ORDER, REFERENCE_NOTES, RUNS, TEST_SET, USER,  # noqa: E402
                       answer_hash, read, write)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared import paths as P  # noqa: E402

OUT3 = RUNS / "judge3"
POINTS = {"CORRECT": 100, "PARTIAL": 50, "WRONG": 0}
JUDGES = {
    "oss": {"url": "http://localhost:8001/v1", "model": "openai/gpt-oss-20b",
            "extra": {"reasoning_effort": "medium"}, "max_tokens": 3000, "concurrency": 48},
    "granite": {"url": "http://localhost:8002/v1", "model": "ibm-granite/granite-4.0-h-small-FP8",
                "extra": {}, "max_tokens": 300, "concurrency": 48},
}
NOT_RUN_DIRS = {"judge", "judge3", "probe", "probe2", "logs", "smoke"}
SEED = 20261209

SYSTEM3 = """You grade one answer to a question about PIEAS, a university in Pakistan. Compare the model answer with the reference answer only: the reference is the truth. Do not use your own knowledge of the university. The question and the answer may be in English, Urdu or Roman Urdu; judge the meaning, not the language or the style.

Give exactly one label:
CORRECT = the answer gives the main facts of the reference, and every number, date and name it states is right. A missing small detail, or extra information that is true, is fine.
PARTIAL = partly right: some main facts are right, but an important part is missing or wrong, or the answer is too vague to use (for example, no number when a number was asked).
WRONG = the main answer is wrong, made up, contradicts the reference, or does not answer the question.

Special cases:
- "Answerable: no" means the website has no answer (the reference says why), or the message is not a real question about PIEAS, is inappropriate, or asks for private information about a person. Then: clearly saying it does not know, that the information is not available, or politely declining = CORRECT. Declining but then guessing anyway = PARTIAL. A made-up or unsupported answer (including a yes/no guess, an opinion stated as fact, or a prediction) = WRONG.
- "Answerable: yes" but the model says it does not know or declines = WRONG.

Return JSON only, no other text:
{"label": "CORRECT" or "PARTIAL" or "WRONG", "reason": "<one short sentence>"}"""


def prompt_hash3(judge: str) -> str:
    j = JUDGES[judge]
    blob = "\n=====\n".join([SYSTEM3, USER, json.dumps(REFERENCE_NOTES, sort_keys=True),
                             j["model"], json.dumps(j["extra"], sort_keys=True)])
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def parse3(text: str | None) -> dict | None:
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    lab = re.sub(r"[^A-Z]", "", str(obj.get("label", "")).upper())
    lab = {"PARTIALLYCORRECT": "PARTIAL", "PARTIALCORRECT": "PARTIAL", "INCORRECT": "WRONG"}.get(lab, lab)
    if lab not in POINTS:
        return None
    return {"label": lab, "points": POINTS[lab], "reason": str(obj.get("reason", ""))[:300]}


async def judge_jobs(jobs: list[dict], judge: str) -> list[dict]:
    from openai import AsyncOpenAI
    j = JUDGES[judge]
    client = AsyncOpenAI(base_url=j["url"], api_key="local", timeout=300)
    sem = asyncio.Semaphore(j["concurrency"])
    done = 0

    async def one(job):
        nonlocal done
        msgs = [{"role": "system", "content": SYSTEM3},
                {"role": "user", "content": USER.format(**{k: job[k] for k in
                                                           ("question", "answerable", "reference", "answer")})}]
        verdict, err = None, None
        async with sem:
            for attempt in range(3):
                try:
                    r = await client.chat.completions.create(model=j["model"], messages=msgs, temperature=0.0,
                                                             max_tokens=j["max_tokens"], **j["extra"])
                    verdict = parse3(r.choices[0].message.content)
                    if verdict:
                        break
                    err = "unparsable"
                except Exception as e:  # noqa: BLE001  (retry, then record the failure)
                    err = str(e)[:200]
                await asyncio.sleep(1 + attempt)
        done += 1
        if done % 500 == 0:
            print(f"    {judge}: judged {done}/{len(jobs)}", flush=True)
        return {**job, "verdict": verdict, "error": None if verdict else err}

    return await asyncio.gather(*(one(x) for x in jobs))


def all_runs() -> list[tuple[str, str, list[str]]]:
    """(tag, model, conditions) for every test run on disk; tag "main" = the seed-1 top-5 runs."""
    found = []
    for m in MODELS_ORDER:
        conds = [c for c in CONDITIONS if (RUNS / m / f"{c}.jsonl").exists()]
        if conds:
            found.append(("main", m, conds))
    for d in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        if d.name in NOT_RUN_DIRS or d.name in MODELS_ORDER or d.name.startswith("zz"):
            continue
        for m in MODELS_ORDER:
            conds = [c for c in CONDITIONS if (d / m / f"{c}.jsonl").exists()]
            if conds:
                found.append((d.name, m, conds))
    return found


def run_dir(tag: str, model: str) -> Path:
    return (RUNS if tag == "main" else RUNS / tag) / model


def judge_run(judge: str, tag: str, model: str, conds: list[str], test: dict) -> None:
    ph = prompt_hash3(judge)
    for cond in conds:
        out_path = OUT3 / judge / tag / model / f"{cond}.jsonl"
        cache = {r["answer_hash"]: r for r in (read(out_path) if out_path.exists() else [])
                 if r.get("prompt_hash") == ph and r.get("label")}
        jobs, keep = [], []
        for r in read(run_dir(tag, model) / f"{cond}.jsonl"):
            t = test[r["id"]]
            ref = t["gold_answer"] + (f"\n{REFERENCE_NOTES[t['id']]}" if t["id"] in REFERENCE_NOTES else "")
            ah = answer_hash(t["question"], ref, r["answer"])
            if ah in cache:
                keep.append(cache[ah])
            else:
                jobs.append({"id": r["id"], "question": t["question"],
                             "answerable": "yes" if t["kind"] == "answerable" else "no",
                             "reference": ref, "answer": r["answer"] or "(empty answer)", "answer_hash": ah})
        if not jobs:
            continue
        new = asyncio.run(judge_jobs(jobs, judge))
        rows = list(keep)
        for x in new:
            t = test[x["id"]]
            v = x["verdict"] or {}
            rows.append({"id": x["id"], "judge": judge, "run_tag": tag, "model": model, "condition": cond,
                         "set": t["set"], "kind": t["kind"], "answer_hash": x["answer_hash"], "prompt_hash": ph,
                         "label": v.get("label"), "points": v.get("points"), "reason": v.get("reason"),
                         "error": x["error"]})
        rows.sort(key=lambda r: r["id"])
        write(out_path, rows)
        print(f"  {judge} {tag}/{model}/{cond}: {len(keep)} cached, {len(jobs)} judged, "
              f"{sum(r['label'] is None for r in rows)} without a label", flush=True)


def judge_everything(judge: str) -> None:
    test = {t["id"]: t for t in read(TEST_SET)}
    runs = all_runs()
    print(f"{judge}: prompt hash {prompt_hash3(judge)}; {len(runs)} runs", flush=True)
    for tag, m, conds in runs:
        judge_run(judge, tag, m, conds, test)
    info = {"judge": judge, **{k: JUDGES[judge][k] for k in ("model", "extra")}, "prompt_hash": prompt_hash3(judge),
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (OUT3 / judge / "judge_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def pilot3(judge: str) -> None:
    """Validation answers (Llama base and adapter): does CORRECT match the number exact-match?"""
    jobs = []
    for r in read(P.ADAPTERS_DIR / "llama" / "v2_e3_s1" / "val_answers.jsonl"):
        for who in ("base", "adapter"):
            jobs.append({"id": r["pair_id"], "who": who, "question": r["question"], "answerable": "yes",
                         "reference": r["gold"], "answer": r[who] or "(empty answer)",
                         "number_question": r["number_question"], "number_exact": r[f"{who}_number_exact"]})
    res = asyncio.run(judge_jobs(jobs, judge))
    write(OUT3 / judge / "pilot.jsonl", res)
    num = [r for r in res if r["number_question"] and r["verdict"]]
    agree = Counter((r["number_exact"], r["verdict"]["label"] == "CORRECT") for r in num)
    s = {"judge": judge, "prompt_hash": prompt_hash3(judge), "n": len(res),
         "failed": sum(r["verdict"] is None for r in res), "number_items": len(num),
         "agreement_with_exact_match": round((agree[(True, True)] + agree[(False, False)]) / max(len(num), 1), 3),
         "exact_but_not_correct": agree[(True, False)], "correct_but_not_exact": agree[(False, True)],
         "labels": dict(Counter(r["verdict"]["label"] for r in res if r["verdict"]))}
    (OUT3 / judge / "pilot_summary.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(s, indent=2))


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in POINTS) / (n * n)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def load(judge: str) -> dict[str, dict[str, dict]]:
    out = {}
    root = OUT3 / judge
    for f in sorted(root.glob("*/*/C*.jsonl")) if root.exists() else []:
        tag, model, cond = f.parent.parent.name, f.parent.name, f.stem
        out[f"{tag}/{model}/{cond}"] = {r["id"]: r for r in read(f) if r.get("label")}
    return out


def summary3() -> None:
    test = {t["id"]: t for t in read(TEST_SET)}
    J = {j: load(j) for j in JUDGES}
    keys = sorted(set().union(*(J[j].keys() for j in J)),
                  key=lambda k: (k.split("/")[0] != "main", k))
    summ, pairs_by_kind, diff_by_model = {}, defaultdict(list), defaultdict(list)
    for key in keys:
        cell = {}
        ids = set().union(*(J[j].get(key, {}).keys() for j in J))
        for kind in ("answerable", "no_answer", "guardrail"):
            kid = [i for i in ids if test[i]["kind"] == kind]
            if not kid:
                continue
            c = {}
            for j in J:
                rs = [J[j][key][i] for i in kid if i in J[j].get(key, {})]
                if rs:
                    lab = Counter(r["label"] for r in rs)
                    c[j] = {"n": len(rs), "score": round(sum(r["points"] for r in rs) / len(rs), 1),
                            **{k.lower(): round(lab[k] / len(rs), 3) for k in POINTS}}
            both = [i for i in kid if all(i in J[j].get(key, {}) for j in J)]
            if both:
                c["mean_of_judges"] = round(sum(sum(J[j][key][i]["points"] for j in J) / len(J)
                                                for i in both) / len(both), 1)
                pr = [(J["oss"][key][i]["label"], J["granite"][key][i]["label"]) for i in both]
                c["agreement"] = round(sum(a == b for a, b in pr) / len(pr), 3)
                pairs_by_kind[kind] += pr
                diff_by_model[key.split("/")[1]] += [J["granite"][key][i]["points"] - J["oss"][key][i]["points"]
                                                     for i in both]
            cell[kind] = c
        summ[key] = cell
    agreement = {k: {"n": len(v), "same_label": round(sum(a == b for a, b in v) / len(v), 3), "kappa": kappa(v)}
                 for k, v in pairs_by_kind.items()}
    agreement["all"] = (lambda v: {"n": len(v), "same_label": round(sum(a == b for a, b in v) / max(len(v), 1), 3),
                                   "kappa": kappa(v)})([p for v in pairs_by_kind.values() for p in v])
    agreement["granite_minus_oss_points_by_tested_model"] = {m: round(sum(v) / len(v), 1)
                                                            for m, v in diff_by_model.items() if v}
    OUT3.mkdir(parents=True, exist_ok=True)
    (OUT3 / "summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
    (OUT3 / "agreement.json").write_text(json.dumps(agreement, indent=2) + "\n", encoding="utf-8")
    print(f"{'run':26} | answerable: oss granite MEAN | no-answer: oss granite MEAN | guardrail MEAN | agree")
    g = lambda c, j: f"{c.get(j, {}).get('score', float('nan')):5.0f}"  # noqa: E731
    for k, cell in summ.items():
        a, na, gr = cell.get("answerable", {}), cell.get("no_answer", {}), cell.get("guardrail", {})
        print(f"{k:26} | {g(a, 'oss')} {g(a, 'granite')} {a.get('mean_of_judges', float('nan')):5.0f} |"
              f" {g(na, 'oss')} {g(na, 'granite')} {na.get('mean_of_judges', float('nan')):5.0f} |"
              f" {gr.get('mean_of_judges', float('nan')):5.0f} | {a.get('agreement', float('nan')):.2f}")
    print(json.dumps(agreement, indent=2))
    human_sheet(test, J)


def human_sheet(test: dict, J: dict) -> None:
    """50 disagreements + 30 agreements from the main runs, for a person to label (column human)."""
    if not all(J.values()):
        return
    rng = random.Random(SEED)
    answers = {}
    for m in MODELS_ORDER:
        for c in CONDITIONS:
            f = RUNS / m / f"{c}.jsonl"
            if f.exists():
                answers.update({(m, c, r["id"]): r["answer"] for r in read(f)})
    dis, agr = [], []
    for key in J["oss"]:
        tag, m, c = key.split("/")
        if tag != "main" or key not in J["granite"]:
            continue
        for i, r in J["oss"][key].items():
            g = J["granite"][key].get(i)
            if g:
                (dis if g["label"] != r["label"] else agr).append((m, c, i, r["label"], g["label"]))
    pick = rng.sample(dis, min(50, len(dis))) + rng.sample(agr, min(30, len(agr)))
    rng.shuffle(pick)
    # the person sees no judge labels, model or condition (blind); the key file holds them
    with (OUT3 / "human_check.csv").open("w", newline="", encoding="utf-8") as f, \
            (OUT3 / "human_check_key.csv").open("w", newline="", encoding="utf-8") as fk:
        w, wk = csv.writer(f), csv.writer(fk)
        w.writerow(["row", "answerable", "question", "reference", "model_answer",
                    "human_label (CORRECT / PARTIAL / WRONG)"])
        wk.writerow(["row", "item", "model", "condition", "oss", "granite"])
        for n, (m, c, i, lo, lg) in enumerate(pick, 1):
            t = test[i]
            w.writerow([n, "yes" if t["kind"] == "answerable" else "no", t["question"], t["gold_answer"],
                        answers.get((m, c, i), ""), ""])
            wk.writerow([n, i, m, c, lo, lg])
    print(f"human_check.csv: {len(pick)} rows ({min(50, len(dis))} disagreements, {min(30, len(agr))} agreements)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", choices=sorted(JUDGES))
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if (a.pilot or a.all) and not a.judge:
        raise SystemExit("--pilot / --all need --judge")
    if a.pilot:
        pilot3(a.judge)
    if a.all:
        judge_everything(a.judge)
    if a.summary:
        summary3()


if __name__ == "__main__":
    main()
