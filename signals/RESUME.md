# signals/ RESUME
State: JOB 1 DELIVERED (29 December 2026). STOPPED for the reviewer. See REPORT.md.
Results: A met; B missed (BarKA-MS 74.4%); C missed (NetHealth conf 84.3%), sentence off; D no new member.
Do NOT run eval/confirm.py again: the one confirmation is in evidence/confirmation.json.
Next: nothing until the review. Job 2 (gaps, missing days, time zones) starts only after job 1 is accepted; it is outside signals/.
Criteria: CRITERIA_JOB1.md (with amendments 1 to 3).
Setup: uv venv -p 3.12; uv pip install numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 pytest
Tests: cd signals && python -m pytest -p no:cacheprovider tests && python mutation/mutate.py
Data: the owner's REAL_DATA_PACK.zip, unzipped outside the repo; export CHRONIS_DATA=<pack>/data (never commit it); cd signals/eval && python part_a.py
