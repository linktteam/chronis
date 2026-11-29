#!/bin/bash
# WP11 export + restore test (one export per item). usage: bash integration_report/wp11/scripts/export_item.sh N   (run from the repo root, on branch ledger/wp11, everything committed; background jobs dirty the tree, so run it from a clean `git worktree add --detach` of HEAD)
# writes /mnt/user-data/outputs/wp11_itemN/{README.txt, wp11_itemN.patch, wp11_tree.tar.gz, wp11.bundle, wp11_evidence_itemN.zip, SHA256SUMS.txt, restore_log_itemN.txt} and runs the restore test.
set -u
PY=${PY:-/home/claude/work/venv312/bin/python}   # Python 3.12 with the repo pins
LOG=/tmp/wp11_export_log.$$
exec > >(tee "$LOG") 2>&1
N="${1:?item number}"; BASE=cdb5dff838c1fc3734a204226c8318a7e526c03e
CODE_HEAD_PREV=36b39ee781d610297fd3b6cbb8f55bb912e83bef   # WP10B code head (product code unchanged unless `git diff $BASE..HEAD -- backbone` shows otherwise)
OUT=/mnt/user-data/outputs/wp11_item$N; mkdir -p "$OUT"; rm -f "$OUT"/*
[ -z "$(git status --porcelain)" ] || { echo "REFUSED: uncommitted changes"; git status --short | head -5; exit 2; }
HEADFULL=$(git rev-parse HEAD); HEAD=$(git rev-parse --short HEAD)
# the code head is the last commit that changes product code (backbone/, scripts/, docs/); if none changed since the base, it is the WP10B code head
CODE_HEAD=$(git log -1 --format=%H "$BASE"..HEAD -- backbone scripts docs 2>/dev/null); [ -n "$CODE_HEAD" ] || CODE_HEAD=$CODE_HEAD_PREV
git diff --binary $BASE..HEAD > "$OUT/wp11_item$N.patch"
git archive --format=tar.gz --prefix=chronis_hssm_wp11/ HEAD > "$OUT/wp11_tree.tar.gz"
git bundle create "$OUT/wp11.bundle" ledger/wp7r ledger/wp8 ledger/wp9 ledger/wp10a ledger/wp10b ledger/wp11 2>&1 | tail -n 1
( cd wp11_evidence && zip -q -r "$OUT/wp11_evidence_item$N.zip" . -x '*.pyc' ) || echo "zip failed"
cat > "$OUT/README.txt" <<EOF
CHRONIS HSSM WP11, item $N export
final head (this export, branch ledger/wp11): $HEADFULL
code head (last commit that changes product code under backbone/, scripts/, docs/): $CODE_HEAD
  (the WP10B code head is $CODE_HEAD_PREV; if the two are equal, no product code changed in WP11 so far)
base (WP10B final head, the patch is relative to it): $BASE
files: wp11_item$N.patch = git diff --binary base..final head; wp11_tree.tar.gz = git archive of the final head; wp11.bundle = branches ledger/wp7r..wp11;
       wp11_evidence_item$N.zip = wp11_evidence/; SHA256SUMS.txt; restore_log_item$N.txt = log of the restore test run at export time.
restore: sha256sum -c SHA256SUMS.txt ; git bundle verify wp11.bundle ; git archive $BASE | tar x -C base && (cd base && git apply ../wp11_item$N.patch) must equal the tarball tree.
EOF
( cd "$OUT" && sha256sum README.txt wp11_item$N.patch wp11_tree.tar.gz wp11.bundle wp11_evidence_item$N.zip > SHA256SUMS.txt )
echo "exported final head $HEAD (code head ${CODE_HEAD:0:7}):"; ls -l "$OUT" | tail -n +2
# ---- restore test (fresh folder; never the working copy) ----
T=$(mktemp -d /tmp/wp11_restore.XXXXXX); FAIL=0
( cd "$OUT" && sha256sum -c SHA256SUMS.txt >/dev/null 2>&1 ) && echo "restore: SHA256 ok" || { echo "restore: SHA256 FAILED"; FAIL=1; }
mkdir "$T/tree" && tar xzf "$OUT/wp11_tree.tar.gz" -C "$T/tree"
git bundle verify "$OUT/wp11.bundle" >/dev/null 2>&1 && echo "restore: bundle verifies" || { echo "restore: bundle verify FAILED"; FAIL=1; }
mkdir "$T/base" && git archive $BASE | tar x -C "$T/base" && ( cd "$T/base" && git init -q . 2>/dev/null; git apply --check "$OUT/wp11_item$N.patch" ) \
  && echo "restore: patch applies to a clean export of ${BASE:0:7}" || { echo "restore: patch FAILED to apply"; FAIL=1; }
( cd "$T/base" && git apply "$OUT/wp11_item$N.patch" 2>/dev/null && rm -rf .git && diff -r -q . "$T/tree/chronis_hssm_wp11" >/dev/null && echo "restore: base + patch == tarball tree" ) || { echo "restore: base+patch differs from tarball tree"; FAIL=1; }
( cd "$T/tree/chronis_hssm_wp11" && PYTHONPATH=. timeout 100 "$PY" scripts/hssm_contract_smoke.py 2>&1 | grep -E "^(PASS|FAIL)" | sort | uniq -c )
( cd "$T/tree/chronis_hssm_wp11" && PYTHONPATH=. timeout 100 "$PY" scripts/hssm_contract_smoke.py >/dev/null 2>&1 ) && echo "restore: smoke script exit 0" || { echo "restore: smoke script FAILED"; FAIL=1; }
[ $FAIL = 0 ] && echo "RESTORE TEST PASSED (item $N, final head $HEAD, code head ${CODE_HEAD:0:7})" || echo "RESTORE TEST FAILED (item $N)"
rm -rf "$T"
sleep 1; cp "$LOG" "$OUT/restore_log_item$N.txt"; ( cd "$OUT" && sha256sum restore_log_item$N.txt > RESTORE_LOG.sha256 )
exit $FAIL
