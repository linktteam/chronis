"""Frozen calibration constants. Set on tuning people only (NetHealth dev, Norway buckets 0-2)."""
# Range: half-width = Z * s_t, s_t^2 = (N0*(C*sd)^2 + sum of past squared errors) / (N0 + their number)
C, N0, Z = 0.6, 28, 1.28        # placeholders until tune_range.py has run
SPEAK_M = 1.0                   # speak only if the usual is outside forecast +- SPEAK_M * half-width
MIN_RECENT = 4                  # present days among the last 7 needed to say anything
