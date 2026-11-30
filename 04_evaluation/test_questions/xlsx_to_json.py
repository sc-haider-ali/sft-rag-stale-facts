#!/usr/bin/env python3
"""
xlsx_to_json.py
Converts human_test_questions.xlsx to human_test_questions.json. Run this
after finishing (and double-checking) the 150 hand-written questions, then
copy the output to 02_dataset/processed/pieas_llama_test.json and lock it —
never edit it again after training starts.
"""
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
df = pd.read_excel(HERE / "human_test_questions.xlsx")
records = df.to_dict(orient="records")

out_path = HERE / "human_test_questions.json"
out_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {len(records)} questions to {out_path}")
print("Next: copy this file to 02_dataset/processed/pieas_llama_test.json and lock it.")
