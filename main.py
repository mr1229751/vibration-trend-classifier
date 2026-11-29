"""Vibration trend classification and onset estimation.

Reads one JSON case {"timestamps": [...], "values": [...]} per .in file from
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the matching
.out file in MAKEFUN_OUTPUT_DIR.  Python standard library only, deterministic.

Method
------
1.  Split off the inactive floor: the low readings logged while the machine is
    off form a cluster far below every operating level.  The split is the
    largest multiplicative gap in the sorted values that leaves a low side
    whose median is far below the high side's median.
2.  Drop isolated sensor glitches (a single active reading far from the
    median of its neighbours while the neighbours agree with each other).
3.  insufficient_data rules A (fewer than 15 active readings) and B (active
    span under 14 days) take precedence over shape, using the active series
    before glitch removal, as the brief prescribes.
4.  Smooth the active series with a centred rolling median and work in log
    space, so multiplicative noise and daily/weekly cycles average out.
5.  Compare the start level with the end level and with the peak level:
      - end not elevated, no lasting peak        -> no_change
      - a peak well above the end level, then
        recovery toward the start level           -> spike_recovery
      - end elevated, elevation arrives at once   -> step_stable
      - end elevated, elevation keeps growing     -> sustained_rise
    A tail-only departure too short to confirm (rule C, or the ambiguous
    band under the confirmation requirements) is insufficient_data.
"""

import json
import math
import os
from pathlib import Path

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


def median(xs):
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def mad_sigma(xs, med):
    return 1.4826 * median([abs(x - med) for x in xs])


def floor_threshold(values):
    """Value above which readings count as active, or None if there is no
    separable inactive floor."""
    if len(values) < 6:
        return None
    s = sorted(values)
    med = median(s)
    gaps = []
    for i in range(len(s) - 1):
        if s[i] > 0 and s[i + 1] / s[i] >= 1.45:
            gaps.append((s[i + 1] / s[i], i))
    gaps.sort(reverse=True)
    for _gap, i in gaps:
        low, high = s[: i + 1], s[i + 1:]
        if len(low) < 2 or len(high) < 4:
            continue
        if low[-1] > 0.5 * med:
            continue
        if median(low) > 0.35 * median(high):
            continue
        return low[-1]
    return None


def drop_glitches(ts, vs):
    """Remove isolated single readings far from their neighbours' median."""
    n = len(vs)
    if n < 7:
        return ts, vs
    keep = []
    for i in range(n):
        lo = max(0, i - 3)
        hi = min(n, i + 4)
        neigh = [vs[j] for j in range(lo, hi) if j != i]
        nmed = median(neigh)
        if nmed <= 0 or vs[i] <= 0:
            keep.append(i)
            continue
        nsig = mad_sigma([math.log(x) for x in neigh], math.log(nmed))
        dev = abs(math.log(vs[i] / nmed))
        if dev > math.log(2.4) and nsig < math.log(1.9):
            continue  # isolated glitch
        keep.append(i)
    if len(keep) < 4:
        return ts, vs
    return [ts[i] for i in keep], [vs[i] for i in keep]


def rolling_median(ts, vs, half=2, gap_days=10.0):
    """Centred rolling median, computed separately inside each block of
    readings separated by an inactive gap, so values are never smeared
    across a gap."""
    n = len(vs)
    out = [0.0] * n
    start = 0
    for end in range(1, n + 1):
        if end == n or ts[end] - ts[end - 1] > gap_days:
            for i in range(start, end):
                lo = max(start, i - half)
                hi = min(end, i + half + 1)
                out[i] = median(vs[lo:hi])
            start = end
    return out


def forward_median(xs, ts, i, days=10.0, cap=12):
    """Median of xs over the readings in [ts[i], ts[i] + days]."""
    vals = []
    j = i
    while j < len(xs) and ts[j] - ts[i] <= days and len(vals) < cap:
        vals.append(xs[j])
        j += 1
    return median(vals) if vals else xs[i]


def third_medians(xs):
    n = len(xs)
    a = max(1, n // 3)
    return median(xs[:a]), median(xs[a:-a] or xs[a:]), median(xs[-a:])


def find_departure(L, cts, start_level, elev, frac=0.18):
    """First index where the smoothed level departs toward the new level and
    stays departed over the next few readings."""
    level = start_level + frac * elev
    n = len(L)
    for i in range(n):
        if L[i] > level:
            if forward_median(L, cts, i) > start_level + 0.12 * elev:
                return i
    return None


def classify(ts, vs):
    """Return (label, onset_time) for one raw series."""
    if len(ts) != len(vs) or len(ts) == 0:
        return "insufficient_data", None

    thr = floor_threshold(vs)
    if thr is None:
        pairs = list(zip(ts, vs))
    else:
        pairs = [(t, v) for t, v in zip(ts, vs) if v > thr]
    ats = [p[0] for p in pairs]
    avs = [p[1] for p in pairs]

    # Rule A: fewer than 15 active readings (active glitches still count).
    if len(ats) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days (glitch timestamps kept).
    if ats[-1] - ats[0] < 14.0:
        return "insufficient_data", None

    # For very long series, decimate before the glitch pass as well: bucket
    # medians are already glitch-resistant, and this keeps the per-case
    # runtime well inside the time cap at the 30000-reading maximum.
    if len(avs) > 4000:
        bucket = (len(avs) + 799) // 800
        dts, dvs = [], []
        for i in range(0, len(avs), bucket):
            dts.append(median(ats[i:i + bucket]))
            dvs.append(median(avs[i:i + bucket]))
        ats, avs = dts, dvs

    # Clean series for shape analysis.
    cts, cvs = drop_glitches(ats, avs)
    # Decimate very long series into bucket medians so the split scan stays
    # fast under the per-case time cap; the rules above already used the
    # full active series, and bucket widths are far below the onset
    # tolerance wherever the series is dense enough to need decimating.
    if len(cvs) > 800:
        bucket = (len(cvs) + 799) // 800
        dts, dvs = [], []
        for i in range(0, len(cvs), bucket):
            dts.append(median(cts[i:i + bucket]))
            dvs.append(median(cvs[i:i + bucket]))
        cts, cvs = dts, dvs
    n = len(cvs)
    sm = rolling_median(cts, cvs)
    L = [math.log(x) for x in sm]

    resid = [math.log(cvs[i]) - L[i] for i in range(n)]
    sigma = max(0.03, mad_sigma(resid, median(resid)))
    thresh = max(0.13, 3.5 * sigma)

    head = max(4, n // 5)
    start_level = median(L[:head])
    end_level = median(L[-head:])
    end_elev = end_level - start_level
    peak_i = max(range(n), key=lambda i: L[i])
    peak_elev = L[peak_i] - start_level

    def onset_at(k):
        if k <= 0:
            return cts[0]
        if k >= n:
            return cts[-1]
        return 0.5 * (cts[k - 1] + cts[k])

    def confirmable(k):
        pre_ok = k >= 6 and cts[k - 1] - cts[0] >= 10.0
        post_ok = n - k >= 7 and cts[-1] - cts[k] >= 14.0
        return pre_ok, post_ok

    # Spike first when the peak towers over the end level: the series rose
    # and came back (possibly to a slightly higher recurring regime).
    if peak_elev > max(thresh, 0.30) and end_elev < 0.55 * peak_elev and 0 < peak_i < n - 2:
        idx = [i for i in range(n) if L[i] > start_level + 0.55 * peak_elev]
        if len(idx) >= 3 and cts[idx[-1]] - cts[idx[0]] >= 2.0:
            k = find_departure(L, cts, start_level, peak_elev, frac=0.30)
            if k is not None:
                pre_ok, post_ok = confirmable(k)
                if pre_ok and post_ok:
                    return "spike_recovery", onset_at(k)
                if pre_ok and not post_ok:
                    return "insufficient_data", None

    if end_elev > thresh:
        # Validate the departure with a best-split scan (local pre median vs
        # post median), so a brief early excursion to another operating
        # level cannot pose as the onset.
        scan = []
        for cand in range(6, n - 6):
            if cts[cand - 1] - cts[0] < 10.0:
                continue
            if n - cand < 7 or cts[-1] - cts[cand] < 14.0:
                continue
            local_pre = median(L[max(0, cand - 25):cand])
            scan.append((cand, median(L[cand:]) - local_pre))
        if not scan:
            return "no_change", None
        best_k, best_diff = max(scan, key=lambda cd: cd[1])
        if best_diff <= thresh:
            return "no_change", None
        # Shape from the validated split's post segment: a rise keeps
        # growing across the post segment, a step arrives and stays.
        m1, _m2, m3 = third_medians(L[best_k:])
        local_pre_best = median(L[max(0, best_k - 25):best_k])
        post_elev = m3 - local_pre_best
        is_rise = m3 - m1 > 0.35 * post_elev
        if is_rise:
            # A gradual rise departs slowly: locate it with a low crossing
            # fraction against the global start level.
            k = find_departure(L, cts, start_level, end_elev)
            if k is None:
                k = best_k
        else:
            # A step departs abruptly: locate it with a high crossing
            # fraction against the local pre-step level, searching only
            # near the validated split.
            local_pre = median(L[max(0, best_k - 25):best_k])
            k = None
            for i in range(max(0, best_k - 40), n):
                if L[i] > local_pre + 0.5 * best_diff and \
                        forward_median(L, cts, i) > local_pre + 0.35 * best_diff:
                    k = i
                    break
            if k is None:
                k = best_k
        pre_ok, post_ok = confirmable(k)
        if not pre_ok:
            return "no_change", None
        if not post_ok:
            # Tail-only departure: rule C / ambiguous band under the
            # confirmation requirements (7+ readings over 14+ days).
            return "insufficient_data", None
        if is_rise:
            return "sustained_rise", onset_at(k)
        return "step_stable", onset_at(k)

    return "no_change", None


def solve_case(data):
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    if label not in CHANGE_LABELS:
        onset = None
    elif onset is None:
        onset = ts[len(ts) // 2]
    else:
        onset = min(max(onset, ts[0]), ts[-1])
    return {"label": label, "onset_time": onset}


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(in_dir.glob("*.in")):
        text = path.read_text(encoding="utf-8").strip()
        data = json.loads(text)
        result = solve_case(data)
        out_path = out_dir / (path.stem + ".out")
        out_path.write_text(json.dumps(result) + "\n", encoding="utf-8")
        try:
            os.chmod(out_path, 0o644)
        except OSError:
            pass


if __name__ == "__main__":
    main()
