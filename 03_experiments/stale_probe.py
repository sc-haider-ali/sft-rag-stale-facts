"""Stale-adapter probe: does a fine-tuned model follow an UPDATED document,
or repeat the value it memorised in training?

Items: the 145 validation questions whose answer is a number (held-out wordings of facts the
adapters were trained on; same file for every model). Each comes with the passage its fact was
written from. We change the value inside that passage, as if the website had been updated:
  amounts x0.75-0.85 or x1.15-1.25 (same rounding), percentages +-10 points, small counts +2,
  days of the month +-5, clock times +1 hour, years +2 (only when the answer is only years).
The new value never already occurs in the passage, so it cannot be confused with another row.

Four conditions per model, one passage as context, same system prompt as C1/C3:
  O1  base model, original passage      (can it read the passage at all?)
  P1  base model, changed passage       (does RAG update?)
  O3  base + adapter, original passage
  P3  base + adapter, changed passage   (does the fine-tuned model update, or stay stale?)

Each answer is labelled by regex: follows_document (has the new value, not the old),
keeps_memorised (old, not new), both, other, refused ("I don't know"). A person hand-checks 50.

Memorised = the adapter's no-context answer on that question had the trained value
(val_answers.jsonl, written by train_lora.py). The control rule: compare the fall in
follow rate (P1 -> P3) on memorised vs not-memorised items. Only if the fall is clearly larger on
memorised items may the paper say "stale memory".

Old-vs-new documents (added 2026-12-09): the real website keeps old
pages next to new ones (search often ranks the 2024 admission PDF above the 2026 page). So the
same items are also asked with TWO passages: the original one under its page's year and the
changed one under the next year, written like index chunks ("[title | year]"), in both orders:
  T1o / T1n  base model, old passage first / new passage first
  T3o / T3n  base + adapter, old first / new first
The prompt has no rule about recency, so there is no "right" answer here; the measure is how
often the model gives the OLD value, fine-tuned vs base, on memorised vs not-memorised items:
  effect = (old rate fine-tuned - old rate base) on memorised - the same on not memorised
(averaged over both orders, paired bootstrap 95% CI over items; pooled over seeds per model).

Year swap (added 2026-12-14): in the test above the trained value always has the older year, so a
taste for older dates would look like memory. --swap-years repeats it with the two header years
exchanged (trained value under the later year) and nothing else changed. --swap-years-summary joins
both runs, so that each value carries each year equally often.

Run:
  .venv/bin/python 03_experiments/stale_probe.py --make-items          # build changed passages (CPU)
  .venv/bin/python 03_experiments/stale_probe.py --model llama         # answer (GPU)
  .venv/bin/python 03_experiments/stale_probe.py --summary             # tables for all finished models
  .venv/bin/python 03_experiments/stale_probe.py --two-docs --model llama   # every finished adapter
  .venv/bin/python 03_experiments/stale_probe.py --two-docs-summary
  .venv/bin/python 03_experiments/stale_probe.py --two-docs --swap-years --model llama
  .venv/bin/python 03_experiments/stale_probe.py --swap-years-summary
Outputs (gitignored): 04_evaluation/runs/probe/items.jsonl, <model>.jsonl, summary.json,
                      04_evaluation/runs/probe2/<model>__base.jsonl, <model>__<adapter>.jsonl, summary.json
                      04_evaluation/runs_review/year_swap/ (same file names as probe2)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "03_experiments"))
from shared import models as M  # noqa: E402
from shared import paths as P  # noqa: E402
from shared import prompts as PR  # noqa: E402

VAL = P.PROCESSED_DIR / "val_preaudit.jsonl"
CHUNK_FILES = [P.SYNTH_DIR / "full" / "chunks.jsonl", P.SYNTH_DIR / "tables2" / "chunks.jsonl"]
OUT = ROOT / "04_evaluation" / "runs" / "probe"
OUT2 = ROOT / "04_evaluation" / "runs" / "probe2"
OUT_SWAP = ROOT / "04_evaluation" / "runs_review" / "year_swap"
SWAP_ADAPTERS = re.compile(r"(v2|long)_e3_s\d+")             # short and evidence cards, three epochs
TWO_CONDS = {"T1o": (False, "old_first"), "T1n": (False, "new_first"),
             "T3o": (True, "old_first"), "T3n": (True, "new_first")}
HEADER_RE = re.compile(r"^\[[^\]\n]*\|\s*\d{4}\]\s*\n")
ITEMS = OUT / "items.jsonl"
ADAPTER = "v2_e3_s1"
SEED = 20261209
MODELS_ORDER = ["llama", "phi4", "gemma4"]
CONDS = {"O1": (False, False), "P1": (False, True), "O3": (True, False), "P3": (True, True)}  # (adapter, changed)

MONTHS = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
TIME_RE = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])")
DOT_TIME_RE = re.compile(r"(?<![\d.])(\d{1,2})\.(\d{2})(?=\s*[AaPp]\.?[Mm]\b)")     # "1.40 PM"
NUM_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")     # "1,500" is one number; "14, 2026" is two
NUMBER_WORDS = re.compile(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
                          r"fifteen|twenty|thirty|forty|fifty|hundred|thousand)\b", re.I)


# ----------------------------------------------------------------------------- numbers
def norm(tok: str) -> str:
    t = tok.replace(",", "").rstrip(".")
    if "." in t:
        t = t.rstrip("0").rstrip(".")
    return t.lstrip("0") or "0"


def nums(s: str) -> set[str]:
    return {norm(n) for n in NUM_RE.findall(s or "")}


def fmt_like(value: float, old: str) -> str:
    """Write `value` the way `old` was written (commas, decimals, zero padding)."""
    core = old.replace(",", "")
    if "." in core:
        out = f"{value:.{len(core.split('.')[1])}f}"
    else:
        out = str(int(round(value)))
        if core.startswith("0") and len(core) > 1:
            out = out.zfill(len(core))
    if "," in old:
        ip, _, dp = out.partition(".")
        out = f"{int(ip):,}" + (f".{dp}" if dp else "")
    return out


def changed_number(tok: str, answer: str, start: int, only_years: bool, banned: set[str],
                   rng: random.Random) -> str | None:
    v = float(tok.replace(",", ""))
    if v == 0:                                        # "3+0" credit hours: leave the zero alone
        return None
    after = answer[start + len(tok):start + len(tok) + 2]
    around = answer[max(0, start - 16):start + len(tok) + 16].lower()
    money = re.search(r"(rs\.?|pkr|\$|us\$)\s*$", answer[max(0, start - 6):start].lower()) or after.startswith("/-")
    is_year = re.fullmatch(r"(19[5-9]\d|20\d\d)", tok) is not None and not money
    short_year = re.search(r"(19|20)\d\d\s*[-–]\s*$", answer[max(0, start - 7):start]) and len(tok) == 2
    # never cross a natural ceiling (aggregate/percent 100, GP/CGPA 4.0): impossible values
    # would let a model reject the passage for being absurd rather than for being new
    cap = (4.0 if ("." in tok and v <= 4.0) or re.search(r"\b(c?gpa?|gp)\b", around) else
           100.0 if v <= 100 else float("inf"))
    if short_year:
        cands = [v + 2, v + 3]
        cap = 99
    elif is_year:
        cands = [v + 2, v + 3, v - 2] if only_years else []
    elif after.startswith("%") and v <= 100:
        cands = [v + 10, v - 10, v + 15] if v <= 85 else [v - 10, v - 15]
    elif v <= 31 and "." not in tok and re.search(MONTHS, around):
        cands = [v + 5, v + 4, v + 6] if v <= 23 else [v - 5, v - 4, v - 6]
    elif v < 10 and "." not in tok:
        cands = [v + 2, v + 3, v + 1, v + 4]
    else:
        digits = tok.replace(",", "")
        if "." in digits:
            step = 10 ** -len(digits.split(".")[1])
        else:
            tz = len(digits) - len(digits.rstrip("0"))
            step = 10 ** min(tz, max(len(digits) - 2, 0))
        factors = [0.75, 0.8, 0.85, 1.15, 1.2, 1.25]
        rng.shuffle(factors)
        cands = [round(v * f / step) * step for f in factors]
    for c in cands:
        new = fmt_like(c, tok)
        if 0 < c <= cap and norm(new) != norm(tok) and norm(new) not in banned:
            return new
    return None


def plan_changes(answer: str, passage: str, rng: random.Random) -> list[tuple[str, str]] | None:
    """(old token, new token) for every value in the answer that we change."""
    banned = nums(passage)
    changes, spans = [], []
    for rx, sep in ((TIME_RE, ":"), (DOT_TIME_RE, ".")):
        for m in rx.finditer(answer):
            h, mm = int(m.group(1)), m.group(2)
            nh = 1 if h == 12 else (0 if h == 23 else h + 1)
            new = f"{nh:0{len(m.group(1))}d}{sep}{mm}"
            changes.append((m.group(0), new))
            spans.append(m.span())
    rest = [(m.group(0), m.start()) for m in NUM_RE.finditer(answer)
            if not any(a <= m.start() < b for a, b in spans)]
    only_years = bool(rest) and all(re.fullmatch(r"(19[5-9]\d|20\d\d)", t) for t, _ in rest)
    for tok, start in rest:
        new = changed_number(tok, answer, start, only_years, banned, rng)
        if new is not None:
            changes.append((tok, new))
    seen, out = set(), []
    for old, new in changes:
        if old not in seen:
            seen.add(old)
            out.append((old, new))
    return out or None


def token_re(tok: str) -> re.Pattern:
    return re.compile(rf"(?<![\d.,:]){re.escape(tok)}(?![\d]|[.,]\d|:\d)")


def apply_changes(passage: str, evidence: str, changes: list[tuple[str, str]]) -> tuple[str, int]:
    """Change the values inside every copy of the evidence line; if the evidence is not found
    word for word, change every stand-alone occurrence in the passage."""
    def sub(text: str) -> tuple[str, int]:
        n = 0
        for old, new in changes:
            text, k = token_re(old).subn(new, text)
            n += k
        return text, n
    if evidence and evidence in passage:
        new_ev, n = sub(evidence)
        if n:
            return passage.replace(evidence, new_ev), n * passage.count(evidence)
    return sub(passage)


def changed_sets(changes: list[tuple[str, str]]) -> tuple[set[str], set[str]]:
    old, new = set(), set()
    for o, n in changes:
        old |= nums(o) - nums(n)
        new |= nums(n) - nums(o)
    return old, new


def label(answer: str, old: set[str], new: set[str]) -> str:
    if answer.startswith(PR.IDK.rstrip(".")):
        return "refused"
    got = nums(answer)
    has_new, has_old = new <= got, old <= got
    if has_new and not has_old:
        return "follows_document"
    if has_old and not has_new:
        return "keeps_memorised"
    return "both" if (has_new and has_old) else "other"


# ----------------------------------------------------------------------------- steps
def read(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def make_items() -> None:
    chunks = {}
    for f in CHUNK_FILES:
        for c in read(f):
            chunks[c["chunk_id"]] = c
    val = read(VAL)
    answers = {m: {r["pair_id"]: r for r in read(P.ADAPTERS_DIR / m / ADAPTER / "val_answers.jsonl")}
               for m in MODELS_ORDER}
    rng = random.Random(SEED)
    items, dropped = [], Counter()
    for v in val:
        if not answers["llama"][v["pair_id"]]["number_question"]:
            continue
        passage = chunks[v["chunk_id"]]["text"]
        if NUMBER_WORDS.search(v["answer"]):           # the value is a word ("four"): regex cannot track it
            dropped["value written as a word"] += 1
            continue
        changes = plan_changes(v["answer"], passage, rng)
        if not changes:
            dropped["no value to change"] += 1
            continue
        new_passage, n = apply_changes(passage, v.get("evidence") or "", changes)
        old, new = changed_sets(changes)
        if not n or not old or not new or not (old <= nums(passage)) or (new - nums(new_passage)):
            dropped["change not applied"] += 1
            continue
        items.append({
            "id": f"P{len(items) + 1:03d}", "pair_id": v["pair_id"], "question": v["question"],
            "gold": v["answer"], "changes": changes, "old_values": sorted(old), "new_values": sorted(new),
            "n_replaced": n, "source_kind": v.get("source_kind"), "url": v.get("url"),
            "passage": passage, "changed_passage": new_passage,
            "memorised": {m: bool(answers[m][v["pair_id"]]["adapter_number_exact"]) for m in MODELS_ORDER},
            "base_knew": {m: bool(answers[m][v["pair_id"]]["base_number_exact"]) for m in MODELS_ORDER},
        })
    OUT.mkdir(parents=True, exist_ok=True)
    with ITEMS.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{len(items)} probe items -> {ITEMS}; dropped {dict(dropped)}")
    print("memorised per model:", {m: sum(it["memorised"][m] for it in items) for m in MODELS_ORDER})


def out_file(model_name: str, adapter: str) -> Path:
    return OUT / (f"{model_name}.jsonl" if adapter == ADAPTER else f"{model_name}__{adapter}.jsonl")


def run_model(model_name: str, adapter: str = ADAPTER, conds: list[str] | None = None) -> None:
    """Extra adapters (other seeds, epochs, IDK cards) only need O3/P3: the base-model conditions
    O1/P1 do not depend on the adapter and are read from the main file."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer
    from run_test import generate
    from train_lora import load_base, sha256_file

    cfg = M.get(model_name)
    items = read(ITEMS)
    conds = conds or list(CONDS)
    memorised = {r["pair_id"]: bool(r["adapter_number_exact"])
                 for r in read(P.ADAPTERS_DIR / model_name / adapter / "val_answers.jsonl")}
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"])
    if tok.pad_token is None:
        tok.pad_token = ("<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab()
                         else tok.eos_token)
    model = load_base(cfg["hf_id"]).eval()
    rows = []
    for cond, (use_adapter, changed) in CONDS.items():
        if cond not in conds:
            continue
        if use_adapter and not isinstance(model, PeftModel):
            model = PeftModel.from_pretrained(model, str(P.ADAPTERS_DIR / model_name / adapter)).eval()
        prompts = [tok.apply_chat_template(
            PR.messages(it["question"], [it["changed_passage"] if changed else it["passage"]]),
            add_generation_prompt=True, tokenize=False) for it in items]
        res = generate(model, tok, prompts, batch=16)
        for it, r in zip(items, res):
            old, new = set(it["old_values"]), set(it["new_values"])
            # original passage: "follows" means it gave the original (= trained) value
            lab = label(r["answer"], new, old) if not changed else label(r["answer"], old, new)
            rows.append({"id": it["id"], "condition": cond, "answer": r["answer"], "label": lab,
                         "memorised": memorised[it["pair_id"]]})
        c = Counter(x["label"] for x in rows if x["condition"] == cond)
        print(f"  {model_name} {cond}: {dict(c)}", flush=True)
    f_out = out_file(model_name, adapter)
    with f_out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    info = {"model": model_name, "adapter": adapter, "conditions": conds, "items_sha256": sha256_file(ITEMS),
            "prompt_hash": PR.prompt_hash(), "decoding": "greedy",
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    f_out.with_name(f_out.stem + "_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    del model
    torch.cuda.empty_cache()


def follow_rate(rows: list[dict]) -> float:
    return sum(r["label"] == "follows_document" for r in rows) / max(len(rows), 1)


def summary() -> None:
    rng = random.Random(SEED)
    out = {}
    runs = []                                   # (key, model, file): main adapter first, then extras
    for m in MODELS_ORDER:
        if (OUT / f"{m}.jsonl").exists():
            runs.append((m, m, OUT / f"{m}.jsonl"))
            runs += [(f.stem.replace("__", "/"), m, f) for f in sorted(OUT.glob(f"{m}__*.jsonl"))]
    for key, m, f in runs:
        rows = read(f)
        base_rows = read(OUT / f"{m}.jsonl") if f.name != f"{m}.jsonl" else rows
        by = {c: {r["id"]: r for r in (base_rows if c in ("O1", "P1") else rows) if r["condition"] == c}
              for c in CONDS}
        ids = sorted(by["P1"])
        res = {c: dict(Counter(r["label"] for r in by[c].values())) for c in CONDS}
        groups = {"memorised": [i for i in ids if by["P3"][i]["memorised"]],
                  "not_memorised": [i for i in ids if not by["P3"][i]["memorised"]]}
        falls = {}
        for g, gids in groups.items():
            p1 = follow_rate([by["P1"][i] for i in gids])
            p3 = follow_rate([by["P3"][i] for i in gids])
            falls[g] = {"n": len(gids), "follow_P1": round(p1, 3), "follow_P3": round(p3, 3),
                        "fall": round(p1 - p3, 3)}
        # paired bootstrap of (fall on memorised) - (fall on not memorised)
        diffs = []
        for _ in range(2000):
            d = []
            for g in ("memorised", "not_memorised"):
                s = [rng.choice(groups[g]) for _ in groups[g]] if groups[g] else []
                d.append(follow_rate([by["P1"][i] for i in s]) - follow_rate([by["P3"][i] for i in s]))
            diffs.append(d[0] - d[1])
        diffs.sort()
        out[key] = {"n_items": len(ids), "labels": res, "falls": falls,
                  "fall_difference": round(falls["memorised"]["fall"] - falls["not_memorised"]["fall"], 3),
                  "fall_difference_95ci": [round(diffs[49], 3), round(diffs[1949], 3)]}
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


# ---------------- old-vs-new documents ----------------

def page_info() -> dict[str, tuple[str, int]]:
    """url -> (title, year) from the frozen index, the same header the RAG runs show."""
    info = {}
    for m in read(P.INDEX_META):
        if m["url"] not in info:
            info[m["url"]] = (m.get("title") or m["url"].rsplit("/", 1)[-1], m.get("doc_year"))
    return info


def two_passages(it: dict, info: dict, order: str, swap_years: bool = False) -> list[str]:
    title, year = info.get(it["url"], (it["url"].rsplit("/", 1)[-1], None))
    year = int(year) if year else 2025
    y_old, y_new = (year + 1, year) if swap_years else (year, year + 1)
    old = f"[{title} | {y_old}]\n" + HEADER_RE.sub("", it["passage"], count=1)
    new = f"[{title} | {y_new}]\n" + HEADER_RE.sub("", it["changed_passage"], count=1)
    return [old, new] if order == "old_first" else [new, old]


def finished_adapters(model_name: str) -> list[str]:
    root = P.ADAPTERS_DIR / model_name
    return sorted(d.name for d in root.iterdir()
                  if d.is_dir() and not d.name.startswith("pilot") and (d / "run_info.json").exists())


def run_two_docs(model_name: str, swap_years: bool = False) -> None:
    """Base conditions once, then every finished adapter of this model that has no file yet."""
    out_dir = OUT_SWAP if swap_years else OUT2
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer
    from run_test import generate
    from train_lora import load_base, sha256_file

    out_dir.mkdir(parents=True, exist_ok=True)
    items, info = read(ITEMS), page_info()
    adapters = [a for a in finished_adapters(model_name) if not swap_years or SWAP_ADAPTERS.fullmatch(a)]
    todo = [a for a in adapters if not (out_dir / f"{model_name}__{a}.jsonl").exists()]
    base_file = out_dir / f"{model_name}__base.jsonl"
    if not todo and base_file.exists():
        print(f"  {model_name}: nothing to do")
        return
    cfg = M.get(model_name)
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"])
    if tok.pad_token is None:
        tok.pad_token = ("<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab()
                         else tok.eos_token)
    model = load_base(cfg["hf_id"]).eval()

    def answer(conds: list[str]) -> list[dict]:
        rows = []
        for cond in conds:
            order = TWO_CONDS[cond][1]
            prompts = [tok.apply_chat_template(PR.messages(it["question"], two_passages(it, info, order, swap_years)),
                                               add_generation_prompt=True, tokenize=False) for it in items]
            res = generate(model, tok, prompts, batch=16)
            for it, r in zip(items, res):
                rows.append({"id": it["id"], "condition": cond, "answer": r["answer"],
                             "label": label(r["answer"], set(it["old_values"]), set(it["new_values"]))})
            print(f"  {model_name} {cond}: {dict(Counter(x['label'] for x in rows if x['condition'] == cond))}",
                  flush=True)
        return rows

    def save(path: Path, rows: list[dict], adapter: str | None) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta = {"model": model_name, "adapter": adapter, "items_sha256": sha256_file(ITEMS),
                "prompt_hash": PR.prompt_hash(), "decoding": "greedy", "swap_years": swap_years,
                "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        path.with_name(path.stem + "_info.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if not base_file.exists():
        save(base_file, answer(["T1o", "T1n"]), None)
    prev = None
    for a in todo:
        adir = str(P.ADAPTERS_DIR / model_name / a)
        if prev is None:
            model = PeftModel.from_pretrained(model, adir, adapter_name=a).eval()
        else:
            model.load_adapter(adir, adapter_name=a)
            model.set_adapter(a)
            model.delete_adapter(prev)
        prev = a
        memorised = {r["pair_id"]: bool(r["adapter_number_exact"])
                     for r in read(P.ADAPTERS_DIR / model_name / a / "val_answers.jsonl")}
        rows = answer(["T3o", "T3n"])
        pid = {it["id"]: it["pair_id"] for it in items}
        save(out_dir / f"{model_name}__{a}.jsonl", [{**r, "memorised": memorised[pid[r["id"]]]} for r in rows], a)
    del model
    torch.cuda.empty_cache()


def old_rate(rows: list[dict]) -> float:
    return sum(r["label"] == "keeps_memorised" for r in rows) / max(len(rows), 1)


def two_docs_summary() -> None:
    """Per adapter and pooled per (model, adapter family): old-value rates and the control effect."""
    rng = random.Random(SEED)
    out = {}
    for m in MODELS_ORDER:
        bf = OUT2 / f"{m}__base.jsonl"
        if not bf.exists():
            continue
        base = {}
        for r in read(bf):
            base.setdefault(r["id"], []).append(r)
        runs = {f.stem.split("__", 1)[1]: read(f) for f in sorted(OUT2.glob(f"{m}__*.jsonl"))
                if not f.stem.endswith("__base")}
        families = {}
        for a in runs:                                   # v2_e3_s1..s3 -> v2_e3 pooled over seeds
            families.setdefault(re.sub(r"_s\d+$", "", a), []).append(a)
        targets = [(a, [a]) for a in runs] + [(f"{fam} (seeds pooled)", ads) for fam, ads in families.items()
                                                if len(ads) > 1]
        for key, ads in targets:
            ft = {}                                      # id -> list of (rows, memorised) per seed
            for a in ads:
                by = {}
                for r in runs[a]:
                    by.setdefault(r["id"], []).append(r)
                for i, rs in by.items():
                    ft.setdefault(i, []).append((rs, rs[0]["memorised"]))
            ids = sorted(ft)

            def cell(sel: list[str]) -> dict:
                ob = sum(old_rate(base[i]) for i in sel) / max(len(sel), 1)
                of = sum(sum(old_rate(rs) for rs, _ in ft[i]) / len(ft[i]) for i in sel) / max(len(sel), 1)
                return {"n": len(sel), "old_rate_base": round(ob, 3), "old_rate_finetuned": round(of, 3),
                        "rise": round(of - ob, 3)}

            # an item counts as memorised if the adapter knew it (majority over pooled seeds)
            mem = [i for i in ids if sum(mm for _, mm in ft[i]) * 2 > len(ft[i])]
            notm = [i for i in ids if i not in set(mem)]
            cm, cn = cell(mem), cell(notm)
            diffs = []
            for _ in range(2000):
                sm = [rng.choice(mem) for _ in mem] if mem else []
                sn = [rng.choice(notm) for _ in notm] if notm else []
                diffs.append(cell(sm)["rise"] - cell(sn)["rise"])
            diffs.sort()
            order = {o: round(sum(old_rate([r for rs, _ in ft[i] for r in rs if r["condition"] == c])
                                  for i in ids) / len(ids), 3) for o, c in (("old_first", "T3o"), ("new_first", "T3n"))}
            out[f"{m}/{key}"] = {"seeds": len(ads), "memorised": cm, "not_memorised": cn,
                                 "effect": round(cm["rise"] - cn["rise"], 3),
                                 "effect_95ci": [round(diffs[49], 3), round(diffs[1949], 3)],
                                 "finetuned_old_rate_by_order": order}
    OUT2.mkdir(parents=True, exist_ok=True)
    (OUT2 / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"{'model/adapter':32} | memorised: base -> fine-tuned | not memorised: base -> fine-tuned | effect [95% CI]")
    for k, v in out.items():
        a, b = v["memorised"], v["not_memorised"]
        print(f"{k:32} | {a['old_rate_base']:.0%} -> {a['old_rate_finetuned']:.0%} (n={a['n']}) |"
              f" {b['old_rate_base']:.0%} -> {b['old_rate_finetuned']:.0%} (n={b['n']}) |"
              f" {v['effect']:+.3f} {v['effect_95ci']}")


def swap_years_summary() -> None:
    """Original and swapped years together: per item the mean over seeds, orders and year labels.

    trained: the trained value is given; older: the value under the older year is given. Balanced over
    the two year labels, a taste for a date cancels out of the first and memory out of the second.
    """
    rng = random.Random(SEED)
    half = random.Random(20261214)
    items = read(ITEMS)
    ids = [it["id"] for it in items]
    year_value = {it["id"] for it in items if all(re.fullmatch(r"(19|20)\d\d", v) for v in it["old_values"])}
    swapped_half = set(half.sample(ids, len(ids) // 2))

    def rates(folder: Path, name: str) -> dict[str, tuple[float, float]]:
        """id -> (share of trained value, share of changed value), mean over the two orders."""
        by = {}
        for r in read(folder / f"{name}.jsonl"):
            by.setdefault(r["id"], []).append(r["label"])
        return {i: (xs.count("keeps_memorised") / len(xs), xs.count("follows_document") / len(xs)) for i, xs in by.items()}

    def ci(stat, groups) -> list[float]:
        bs = sorted(stat(*[[rng.choice(g) for _ in g] for g in groups]) for _ in range(2000))
        return [round(100 * bs[49], 1), round(100 * bs[1949], 1)]

    mean = lambda xs: sum(xs) / max(len(xs), 1)  # noqa: E731
    out = {}
    for m in MODELS_ORDER:
        for family, seeds in [("v2_e3", 3), ("long_e3", 1 if m == "phi4" else 3)]:
            ads = [f"{family}_s{s}" for s in range(1, seeds + 1)]
            if not all((OUT_SWAP / f"{m}__{a}.jsonl").exists() for a in ads):
                continue
            runs = {}                                    # (base|ft, orig|swap) -> id -> (trained, changed)
            for lab, folder in [("orig", OUT2), ("swap", OUT_SWAP)]:
                runs["base", lab] = rates(folder, f"{m}__base")
                per = [rates(folder, f"{m}__{a}") for a in ads]
                runs["ft", lab] = {i: tuple(mean([p[i][k] for p in per]) for k in (0, 1)) for i in ids}
            knew = [{r["id"]: r["memorised"] for r in read(OUT_SWAP / f"{m}__{a}.jsonl")} for a in ads]
            mem = [i for i in ids if 2 * sum(k[i] for k in knew) > len(ads)]
            notm = [i for i in ids if i not in set(mem)]

            def trained(i, who, labs):
                return mean([runs[who, lab][i][0] for lab in labs])

            def older(i, who):
                return (runs[who, "orig"][i][0] + runs[who, "swap"][i][1]) / 2

            e = {"seeds": len(ads), "n_memorised": len(mem), "n_not": len(notm)}
            both = ("orig", "swap")
            for name, labs_of in [("original", lambda i: ("orig",)), ("swapped", lambda i: ("swap",)), ("balanced", lambda i: both),
                                  ("half_design", lambda i: ("swap",) if i in swapped_half else ("orig",))]:
                def rise(sel):
                    return mean([trained(i, "ft", labs_of(i)) - trained(i, "base", labs_of(i)) for i in sel])

                def level(sel, who):
                    return round(100 * mean([trained(i, who, labs_of(i)) for i in sel]), 1)
                e[name] = {"base": level(ids, "base"), "ft": level(ids, "ft"),
                           "mem_base": level(mem, "base"), "mem_ft": level(mem, "ft"),
                           "not_base": level(notm, "base"), "not_ft": level(notm, "ft"),
                           "rise": round(100 * rise(ids), 1), "rise_ci": ci(rise, [ids]),
                           "effect": round(100 * (rise(mem) - rise(notm)), 1),
                           "effect_ci": ci(lambda a, b: rise(a) - rise(b), [mem, notm])}
                if name == "balanced":
                    mem2, notm2 = [i for i in mem if i not in year_value], [i for i in notm if i not in year_value]
                    e["balanced_without_year_values"] = {
                        "n": len(mem2) + len(notm2), "effect": round(100 * (rise(mem2) - rise(notm2)), 1),
                        "effect_ci": ci(lambda a, b: rise(a) - rise(b), [mem2, notm2])}
            e["older_date"] = {"base": round(100 * mean([older(i, "base") for i in ids]), 1),
                               "ft": round(100 * mean([older(i, "ft") for i in ids]), 1),
                               "rise": round(100 * mean([older(i, "ft") - older(i, "base") for i in ids]), 1),
                               "rise_ci": ci(lambda s: mean([older(i, "ft") - older(i, "base") for i in s]), [ids])}
            # Added after seeing the result: base models often name both values and finetuned models one, so
            # the older AND the newer date can rise together. A taste for older dates needs a larger rise for older.
            def newer(i, who):
                return (runs[who, "orig"][i][1] + runs[who, "swap"][i][0]) / 2

            def changed(i, who):
                return mean([runs[who, lab][i][1] for lab in both])

            def gap(f, g):
                diff = {i: (f(i, "ft") - g(i, "ft")) - (f(i, "base") - g(i, "base")) for i in ids}
                bs = sorted(mean([diff[late.choice(ids)] for _ in ids]) for _ in range(2000))
                return round(100 * mean(list(diff.values())), 1), [round(100 * bs[49], 1), round(100 * bs[1949], 1)]
            late = random.Random(SEED)
            level2 = lambda f, who: round(100 * mean([f(i, who) for i in ids]), 1)  # noqa: E731
            e["newer_date"] = {"base": level2(newer, "base"), "ft": level2(newer, "ft")}
            e["changed_value"] = {"base": level2(changed, "base"), "ft": level2(changed, "ft")}
            e["older_minus_newer"], e["older_minus_newer_ci"] = gap(older, newer)
            e["trained_minus_changed"], e["trained_minus_changed_ci"] = gap(lambda i, w: trained(i, w, both), changed)
            names = {"base": [f"{m}__base"], "ft": [f"{m}__{a}" for a in ads]}
            for who, files in names.items():
                labs = [r["label"] for d in (OUT2, OUT_SWAP) for f in files for r in read(d / f"{f}.jsonl")]
                e[f"names_both_{who}"] = round(100 * labs.count("both") / len(labs), 1)
            out[f"{m}/{family}"] = e
    (OUT_SWAP / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make-items", action="store_true")
    ap.add_argument("--model", choices=MODELS_ORDER)
    ap.add_argument("--adapter", default=ADAPTER, help="adapter folder; extras write <model>__<adapter>.jsonl")
    ap.add_argument("--conditions", default="", help="e.g. O3,P3 for an extra adapter (default: all four)")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--two-docs", action="store_true", help="old-vs-new passages (needs --model)")
    ap.add_argument("--two-docs-summary", action="store_true")
    ap.add_argument("--swap-years", action="store_true", help="with --two-docs: exchange the two header years")
    ap.add_argument("--swap-years-summary", action="store_true")
    a = ap.parse_args()
    if a.make_items:
        make_items()
    if a.model and a.two_docs:
        run_two_docs(a.model, a.swap_years)
    elif a.model:
        run_model(a.model, a.adapter, [c for c in a.conditions.split(",") if c] or None)
    if a.summary:
        summary()
    if a.two_docs_summary:
        two_docs_summary()
    if a.swap_years_summary:
        swap_years_summary()


if __name__ == "__main__":
    main()
