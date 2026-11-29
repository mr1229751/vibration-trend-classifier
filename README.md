# Vibration Trend Classifier

Classifies an irregularly sampled vibration series and estimates the onset
of any change, for make.fun's "Vibration Trend Classification and Onset
Estimation" bounty. Pure Python 3.13 standard library, deterministic.

`main.py` reads each `{"timestamps": [...], "values": [...]}` case from
`MAKEFUN_INPUT_DIR` and writes `{"label": ..., "onset_time": ...}` to the
matching file in `MAKEFUN_OUTPUT_DIR`, where the label is one of
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

How it works:

1. The inactive floor (low readings logged while the machine is off) is
   split off at the largest multiplicative gap in the sorted values whose
   low side sits far below the operating levels.
2. Isolated sensor glitches are dropped; the brief's insufficient-data
   rules A (fewer than 15 active readings) and B (active span under 14
   days) are applied first, on the active series before glitch removal.
3. The clean series is smoothed with a rolling median computed separately
   inside each gap-separated block (never smeared across an inactive gap)
   and analysed in log space.
4. A best-split scan (local pre-split median vs post-split median)
   validates any lasting departure; its shape decides the label — growth
   across the post segment is a sustained rise, an abrupt jump that holds
   is a step, and a peak that towers over the end level and recovers is a
   spike. Tail-only departures too short to confirm (rule C / the
   ambiguous band) are reported as `insufficient_data`.
5. Very long series are decimated into bucket medians so each case runs
   well inside the 1.2 s cap (30000 readings classify in ~0.3 s).

Local validation: all 8 public dev examples pass the kit's reference
checker, including onset times within the checker's tolerance.
