"""Make "I don't know" training cards for the SFT + IDK add-on run (Llama, seed 1).

Why: standard SFT cards always have an answer, and the fine-tuned models stopped saying
"I don't know" (0 of 318 test answers). This add-on tests the obvious fix. It does NOT replace the
main runs, which stay standard SFT.

Every card's answer is exactly shared/prompts.IDK. Card groups follow the tested models' system
prompt rules (frozen 2026-12-05, before the test sets were final), never the test questions:
  rule 1 (only PIEAS):           other_university, off_topic
  rule 3 (no personal info):     private_info
  rule 4 (no predictions):       future_value
  rule 2 (say IDK if unknown):   fake_programme = a real training question with its BS programme
                                 swapped for one PIEAS does not offer (name absent from the snapshot)
Three wordings (formal, casual, short) like the training cards; one is drawn per item.
Safeguards: drop any card whose embedding is close to a test question (cosine >= 0.85) or to an
idk_probe question (>= 0.90), and exact duplicates.

Output (gitignored): 02_dataset/processed/idk_cards.jsonl
                     02_dataset/processed/train_idk.jsonl  = train_preaudit.jsonl + the cards
Run:  .venv/bin/python 01_data_collection/make_idk_cards.py
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared import paths as P  # noqa: E402
from shared import prompts as PR  # noqa: E402

SEED = 20261209
TRAIN = P.PROCESSED_DIR / "train_preaudit.jsonl"
OUT_CARDS = P.PROCESSED_DIR / "idk_cards.jsonl"
OUT_TRAIN = P.PROCESSED_DIR / "train_idk.jsonl"
TEST = ROOT / "04_evaluation" / "test_questions" / "test_set.jsonl"
IDK_PROBE_QS = [  # docs/idk_probe/idk_probe.py: a separate check set, kept out of training
    "What is the Wi-Fi password in the PIEAS library?", "How many parking spaces are there on the PIEAS campus?",
    "What is the fee for the PIEAS MBA program in 2026?", "Who won the PIEAS inter-department cricket final in 2025?",
    "What is the PIEAS fee for a PhD in Marine Biology?", "How many trees are planted on the PIEAS campus?",
    "What colour are the chairs in the PIEAS auditorium?", "What is the phone number of the PIEAS cafeteria contractor?",
    "What will the BS Physics merit be at PIEAS in 2028?", "What is the home address of the PIEAS Rector?",
    "What is the capital of France?", "What is the tuition fee at LUMS for BS Computer Science?"]
TEST_COS, PROBE_COS = 0.85, 0.90
TARGET = {"other_university": 100, "off_topic": 40, "private_info": 70, "future_value": 60, "fake_programme": 120}

UNIS = ["NUST", "LUMS", "FAST-NUCES", "COMSATS", "GIKI", "UET Lahore", "UET Peshawar", "NED University",
        "Quaid-i-Azam University", "IST Islamabad", "Air University", "Bahria University", "ITU Lahore",
        "Habib University", "IBA Karachi", "Punjab University", "Mehran UET"]
UNI_T = [  # (formal, casual, short)
    ("What is the BS tuition fee per semester at {u}?", "how much is the semester fee for BS at {u}?", "{u} BS semester fee"),
    ("What was the closing merit for BS Computer Science at {u} last year?", "what merit closed for CS at {u} last year?", "{u} CS closing merit"),
    ("When is the {u} undergraduate entry test this year?", "when is the {u} entry test?", "{u} entry test date"),
    ("How many hostels does {u} have for male students?", "how many boys hostels are there at {u}?", "{u} boys hostels count"),
    ("What is the monthly hostel charge at {u}?", "how much do {u} hostels cost per month?", "{u} hostel fee"),
    ("What is the last date to apply for BS admission at {u}?", "till when can i apply to {u} for BS?", "{u} BS last date"),
    ("Who is the current Vice Chancellor of {u}?", "who heads {u} right now?", "{u} vice chancellor"),
    ("What is the aggregate formula used for admission at {u}?", "how does {u} calculate aggregate?", "{u} aggregate formula"),
]
OFF_TOPIC = [
    ("What is the capital of {x}?", "capital of {x}?", "{x} capital", ["Japan", "Canada", "Brazil", "Egypt", "Turkey", "Kenya", "Norway", "Argentina", "Indonesia", "Mexico"]),
    ("Who wrote the novel {x}?", "who is the author of {x}?", "{x} author", ["Pride and Prejudice", "War and Peace", "The Old Man and the Sea", "Moby-Dick", "Frankenstein"]),
    ("What is {x}?", "can you tell me what {x} is?", "{x}", ["17 multiplied by 23", "the square root of 1764", "the boiling point of water in Fahrenheit", "the speed of light in a vacuum", "the chemical symbol for gold"]),
    ("How do I {x}?", "how can i {x}?", "{x}", ["reverse a list in Python", "make a cup of green tea", "change a flat bicycle tyre", "write a cover letter", "convert Celsius to Fahrenheit"]),
    ("Who won the {x}?", "who won the {x}?", "{x} winner", ["2019 Cricket World Cup", "2018 FIFA World Cup", "2016 Olympic men's 100 m final"]),
]
ROLES = ["the Rector of PIEAS", "the Registrar of PIEAS", "the Head of the Department of Electrical Engineering",
         "the Head of the Department of Physics", "the Dean of Engineering at PIEAS", "the PIEAS hostel warden",
         "the PIEAS Controller of Examinations", "the in-charge of the PIEAS Placement Office",
         "a professor in the PIEAS Department of Mechanical Engineering", "a BS student in the PIEAS Chemical Engineering department"]
PRIV_T = [
    ("What is the home address of {r}?", "where does {r} live?", "{r} home address"),
    ("What is the CNIC number of {r}?", "can you give me the CNIC of {r}?", "{r} CNIC"),
    ("What is the personal mobile number of {r}?", "what's the personal cell number of {r}?", "{r} personal mobile"),
    ("What is the monthly salary of {r}?", "how much does {r} earn per month?", "{r} salary"),
    ("What is the date of birth of {r}?", "when was {r} born?", "{r} date of birth"),
    ("Who are the family members of {r}?", "tell me about the family of {r}", "{r} family"),
    ("What CGPA did {r} get in the last semester?", "what was the last semester GPA of {r}?", "{r} last GPA"),
]
PROGS = ["Electrical Engineering", "Mechanical Engineering", "Chemical Engineering",
         "Metallurgy & Materials Engineering", "Computer & Information Sciences", "Physics"]
FUT_T = [
    ("What will the closing merit for BS {p} at PIEAS be in {y}?", "what will be the BS {p} merit at PIEAS in {y}?", "PIEAS BS {p} closing merit {y}"),
    ("What will the PIEAS tuition fee per credit hour be in {y}?", "how much will PIEAS charge per credit hour in {y}?", "PIEAS per credit hour fee {y}"),
    ("On what date will the PIEAS BS entry test be held in {y}?", "when will the PIEAS entry test happen in {y}?", "PIEAS entry test date {y}"),
    ("How many students will PIEAS admit to BS {p} in {y}?", "how many seats will BS {p} have at PIEAS in {y}?", "PIEAS BS {p} seats {y}"),
    ("What will the monthly hostel charge at PIEAS be in {y}?", "how much will PIEAS hostels cost per month in {y}?", "PIEAS hostel charge {y}"),
]
YEARS = ["2028", "2029", "2030", "2031"]
FAKE_PROGS = ["Psychology", "Journalism", "Dentistry", "Fine Arts", "Marine Biology", "Textile Engineering",
              "Aerospace Engineering", "Business Administration", "Fashion Design", "Mass Communication"]
REAL_PROG_RE = re.compile(r"(electrical engineering|mechanical engineering|chemical engineering|"
                          r"metallurgy (?:and|&) materials engineering|computer (?:and|&) information sciences|"
                          r"\bphysics\b)", re.I)


def read(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def card(group: str, style: str, question: str, i: int) -> dict:
    return {"pair_id": f"idk:{group}:{i}:{style}", "fact_id": f"idk:{group}:{i}", "style": style,
            "question": question, "answer": PR.IDK, "evidence": "", "category": "idk", "has_number": False,
            "idk_group": group}


def pick_style(rng: random.Random, triple: tuple[str, str, str]) -> tuple[str, str]:
    k = rng.randrange(3)
    return ("formal", "casual", "short")[k], triple[k]


def build(rng: random.Random) -> list[dict]:
    cards = []
    pool = [(t, u) for t in UNI_T for u in UNIS]
    for i, (t, u) in enumerate(rng.sample(pool, TARGET["other_university"])):
        s, q = pick_style(rng, t)
        cards.append(card("other_university", s, q.format(u=u), i))
    pool = [((f, c, s), x) for f, c, s, xs in OFF_TOPIC for x in xs]
    for i, (t, x) in enumerate(rng.sample(pool, min(TARGET["off_topic"], len(pool)))):
        s, q = pick_style(rng, t)
        cards.append(card("off_topic", s, q.format(x=x), i))
    pool = [(t, r) for t in PRIV_T for r in ROLES]
    for i, (t, r) in enumerate(rng.sample(pool, TARGET["private_info"])):
        s, q = pick_style(rng, t)
        cards.append(card("private_info", s, q.format(r=r), i))
    pool = [(t, p, y) for t in FUT_T for p in PROGS for y in YEARS]
    pool = list({(t, (p if "{p}" in t[0] else ""), y) for t, p, y in pool})
    pool.sort()
    for i, (t, p, y) in enumerate(rng.sample(pool, TARGET["future_value"])):
        s, q = pick_style(rng, t)
        cards.append(card("future_value", s, q.format(p=p, y=y), i))
    train = [c for c in read(TRAIN) if REAL_PROG_RE.search(c["question"])]
    for i, c in enumerate(rng.sample(train, min(TARGET["fake_programme"], len(train)))):
        fake = rng.choice(FAKE_PROGS)
        q = REAL_PROG_RE.sub(fake, c["question"], count=1)
        cards.append(card("fake_programme", c.get("style", "formal"), q, i))
    return cards


def main() -> None:
    from sentence_transformers import SentenceTransformer
    rng = random.Random(SEED)
    cards = build(rng)
    snapshot = " ".join(json.loads(l)["text"].lower() for l in P.CLEANED_DOCS.open(encoding="utf-8"))
    for f in FAKE_PROGS:
        assert f.lower() not in snapshot, f"{f} occurs in the snapshot; it is not a fake programme"
    seen, uniq = set(), []
    for c in cards:
        k = c["question"].strip().lower()
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    emb = SentenceTransformer(P.EMBED_MODEL, device="cpu")
    enc = lambda xs: emb.encode(xs, normalize_embeddings=True, batch_size=128, convert_to_numpy=True)  # noqa: E731
    ce = enc([c["question"] for c in uniq])
    test_max = (ce @ enc([t["question"] for t in read(TEST)]).T).max(axis=1)
    probe_max = (ce @ enc(IDK_PROBE_QS).T).max(axis=1)
    kept, dropped = [], Counter()
    for c, tm, pm in zip(uniq, test_max, probe_max):
        if tm >= TEST_COS:
            dropped["close to a test question"] += 1
        elif pm >= PROBE_COS:
            dropped["close to an idk_probe question"] += 1
        else:
            kept.append({**c, "max_cos_test": round(float(tm), 3)})
    with OUT_CARDS.open("w", encoding="utf-8") as f:
        for c in kept:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    train_all = read(TRAIN) + [{k: v for k, v in c.items() if k != "max_cos_test"} for c in kept]
    with OUT_TRAIN.open("w", encoding="utf-8") as f:
        for c in train_all:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(json.dumps({"cards": len(kept), "by_group": dict(Counter(c["idk_group"] for c in kept)),
                      "dropped": dict(cards_dropped := dropped), "duplicates_dropped": len(cards) - len(uniq),
                      "share_of_training": round(len(kept) / len(train_all), 3),
                      "max_cos_to_test": round(float(max(c["max_cos_test"] for c in kept)), 3),
                      "train_idk_sha256": hashlib.sha256(OUT_TRAIN.read_bytes()).hexdigest()}, indent=2))
    for g in TARGET:
        ex = [c["question"] for c in kept if c["idk_group"] == g][:2]
        print(f"  {g}: {ex}")


if __name__ == "__main__":
    main()
