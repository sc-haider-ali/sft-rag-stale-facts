#!/bin/bash
# Step 2: Extract text from raw HTML/PDF manifest, then ingest any hand-typed community notes.
# NOTE: "--mode reddit" no longer scrapes Reddit live (see config.py's long comment on
# COMMUNITY_NOTES_PATH for why). It ingests 02_dataset/extracted/community_notes.jsonl if
# you created one by hand; otherwise it skips cleanly and logs why.
python3 pieas_dataset_builder_llama.py --mode extract
python3 pieas_dataset_builder_llama.py --mode reddit
echo "[LAUNCH] Text extraction and community-notes ingestion complete."
