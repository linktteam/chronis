"""WP11 F5 Part 3d diagnosis D2 (planted labels: DIAGNOSIS ONLY). Under B1 (DW1 input, fixed dwell) at K = 3 on my own generator's planted-K = 3 cells, hard users:
the converged log-likelihood of the stored production restart best against one EM run of the same B1 model started from the planted solution.
usage: python f5_d2.py P3A_FITS.jsonl OUT.txt"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f5_b1 as B  # noqa: E402
import f5_dwell as DWL  # noqa: E402
import f5_forced_k as F  # noqa: E402
import f5_k_range as S  # noqa: E402
from f5_dw import diff_whiten  # noqa: E402


def main(argv):
    logging.disable(logging.CRITICAL)
    recs = [json.loads(line) for line in open(argv[1])]
    rows = []
    for r in recs:
        j = r["job"]
        if not (r.get("ok") and j.get("tf") == "B1" and j["planted_k"] == 3 and j["stratum"] == "hard"):
            continue
        d = S.make_data(j)
        t = d["t_train"]
        X = diff_whiten(d["X"], fit_rows=np.arange(len(d["X"])) < t)[0][:t]
        lab = np.asarray(d["labels"])[:t]
        present = ~np.isnan(X).any(axis=1)
        pk = r["per_k"]["3"]
        if not pk.get("b1_applied"):
            continue
        st = DWL.planted_start(X, lab, present)
        cls = B.fixed_dwell_class(pk["b1_dwell"])
        m = cls(n_regimes=3, n_features=X.shape[1], max_duration=S.MAX_DURATION, seed=0)
        keep_mu, keep_sd = m.dur_mu, m.dur_sigma

        def init(_X, mean_dwell_guess=20.0, m=m, st=st):
            for k_ in ("pi", "A", "mu", "var"):
                setattr(m, k_, np.array(st[k_], dtype=float))
            m._set()
            m.duration_optimizer_success_ = {k: True for k in range(3)}
            m.duration_fallback_used_ = False
            m.duration_optimizer_messages_ = {k: "planted start" for k in range(3)}
        m._init_params = init
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            m.fit(X, n_iter=S.N_ITER)
        ll = float(m.log_likelihood_)
        post, _, _ = m._forward_backward(X)
        F.REGIMES = (0, 1, 2)
        f_pl = F.macro_f1(F.map_labels(np.argmax(post, axis=1)[present], lab[present], "STRICT"), lab[present])
        f_rs = F.macro_f1(F.map_labels(np.asarray(pk["states"])[present], lab[present], "STRICT"), lab[present])
        rows.append(dict(user=j["user"], arm=j["arm"], ll_restart=pk["ll"], ll_planted=ll, f1_restart=f_rs, f1_planted=f_pl, converged=m.converged_))
    hi = sum(1 for x in rows if x["ll_planted"] > x["ll_restart"] + 1e-6)
    lo = sum(1 for x in rows if x["ll_planted"] < x["ll_restart"] - 1e-6)
    L = ["WP11 F5 Part 3d D2 (planted labels: diagnosis only). B1 at K = 3, hard users of the planted-K = 3 cells of my generator.", "",
         f"planted start higher in {hi}, lower in {lo} of {len(rows)} -> {DWL.reading(hi, lo, len(rows))}",
         f"median macro-F1: restart best {np.median([x['f1_restart'] for x in rows]):.3f}, planted start {np.median([x['f1_planted'] for x in rows]):.3f}",
         "per user (arm user: ll restart / planted start; F1 restart / planted start): " + "; ".join(
             f"{x['arm']}{x['user']}: {x['ll_restart']:.1f}/{x['ll_planted']:.1f}; {x['f1_restart']:.2f}/{x['f1_planted']:.2f}" for x in rows)]
    open(argv[2], "w").write("\n".join(L) + "\n")
    print(open(argv[2]).read())


if __name__ == "__main__":
    main(sys.argv)
