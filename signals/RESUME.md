# signals/ RESUME
State: Part A done (all five reference errors repeat within 0.002). Next: B (eval/tune_range.py), C, D, one confirmation.
Criteria: CRITERIA_JOB1.md. Handoff: the reviewer's SOA_HANDOFF.md (owner's file).
Setup: uv venv -p 3.12; uv pip install numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 pytest
Data: the owner's REAL_DATA_PACK.zip, unzipped outside the repo; export CHRONIS_DATA=<pack>/data (never commit it).
Run: python -m pytest -p no:cacheprovider signals/tests ; cd signals/eval && python part_a.py
