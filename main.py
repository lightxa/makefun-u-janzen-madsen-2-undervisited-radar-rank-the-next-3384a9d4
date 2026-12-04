"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records and writes the eligible games (under
25,000 total visits) most likely to pass 100,000 visits within the next
30 days, likeliest first, as {"ranked": [...]}.

Method, fitted on the kit's 12 public practice snapshots:
  1. Week gate. The platform drift (mean of the last 3 days of total daily
     visits over the mean of the first 3) tells whether the week can hold
     breakouts at all: in practice every no-breakout week drifted at most
     1.05 and every breakout week at least 1.14, so below 1.09 the answer
     is an empty list.
  2. Breakout probability. Each eligible game gets a probability from a
     logistic regression fitted on the practice snapshots. Its inputs are
     a reliability-gated log-linear growth slope (a slope fitted on two
     days says nothing, on fourteen days it counts), the recent level and
     the projected 30-day total under damped exponential growth, the
     favourites share and the session length as staying-power signals, a
     penalty for one-day spikes, and a hinge on age: no game older than
     60 days broke out in any practice week, so those are not ranked.
  3. List length. Picks are ranked by probability and the list is cut
     where the expected DCG score stops growing, under the breakout-count
     distribution of the week's kind (quiet 2-4, normal 4-8, viral 11-18),
     keeping only picks above a small probability floor.

Pure standard library, deterministic, no network, runs in ~0.05 s a case.
"""

import json
import math
import os
import sys

# Logistic regression fitted on the 12 public practice snapshots
# (features standardised with MU/SD below, L2 = 30).
# Feature order: slope_g, slope_rel, tstat, rel, log_last3, log_proj_ratio,
# jump, fav, sess, spike, is_new, log_visits, log_dsr, nz, old_hinge, accel.
WEIGHTS = [
    0.116471, 0.170731, 0.63136, -0.101516, 0.530355, 0.34243,
    0.713112, 0.529564, 0.319404, -0.566731, 0.393931, 0.527988,
    -0.515273, -0.101516, -0.746652, -0.394084,
]
BIAS = -2.375455
MU = [
    0.017336, 0.017555, 0.038402, 0.840893, 4.712229, -3.107856,
    0.015287, 0.052467, 13.89871, 2.837907, 0.143656, 8.060291,
    3.572775, 11.931613, 3.54914, 0.010967,
]
SD = [
    0.072731, 0.070145, 0.231632, 0.309828, 1.546112, 2.049685,
    0.304978, 0.029847, 7.748136, 2.381393, 0.35074, 1.31499,
    1.581743, 4.02776, 6.08732, 0.114632,
]

DRIFT_GATE = 1.09
PROB_FLOOR = 0.02
MAX_DAYS_SINCE_RELEASE = 60
ELIGIBLE_VISITS = 25000

# Breakout-count distributions per week kind, from the practice weeks.
BREAKOUT_COUNTS = {
    "quiet": (2, 2, 3),
    "normal": (5, 4, 7),
    "viral": (15, 14, 16),
}

# DCG weights: a correct pick at rank i (1-based) earns 1 / log2(i + 1).
DCG_W = [1.0 / math.log2(i + 1) for i in range(1, 11)]


def _dcg_prefix(k):
    return sum(DCG_W[:k])


def _log_slope(idxs, vals):
    """Log-linear slope of log(vals) against idxs; 0.0 on too little data."""
    if len(idxs) < 2:
        return 0.0
    ys = [math.log(v) for v in vals]
    mx = sum(idxs) / len(idxs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in idxs)
    if sxx == 0:
        return 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(idxs, ys))
    return sxy / sxx


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def game_features(game):
    """The 16 model inputs for one game record, in WEIGHTS order."""
    dv = game["daily_visits"]
    n = len(dv)
    nz_idx = [i for i, v in enumerate(dv) if v > 0]
    nz = len(nz_idx)
    slope = _log_slope(nz_idx, [dv[i] for i in nz_idx])
    if nz >= 4:
        xs = nz_idx
        ys = [math.log(dv[i]) for i in xs]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        resid = [y - (my + slope * (x - mx)) for x, y in zip(xs, ys)]
        s2 = sum(r * r for r in resid) / max(1, len(xs) - 2)
        se = math.sqrt(s2 / sxx) if sxx > 0 else 9e9
        tstat = slope / se if se > 0 else 0.0
    else:
        # A slope fitted on fewer than 4 days has no usable t-statistic.
        tstat = 0.0
    gate = _clip((nz - 2) / 8.0, 0.0, 1.0)
    slope_c = _clip(slope, -0.10, 0.40)
    slope_g = slope_c * gate
    tstat_c = _clip(tstat, -5.0, 20.0) / 20.0
    rel = _clip((nz - 1) / 13.0, 0.0, 1.0)
    last3 = sum(dv[-3:]) / 3.0
    last1 = float(dv[-1])
    mean_dv = sum(dv) / n if n else 0.0
    spike = (max(dv) / mean_dv) if mean_dv > 0 else 0.0
    damp = slope_g * 0.7
    proj = last3 * sum((1.0 + damp) ** d for d in range(1, 31))
    need = max(1.0, 100000.0 - game["visits"])
    proj_ratio = proj / need
    fav = game["favorites"] / game["visits"] if game["visits"] else 0.0
    is_new = 1.0 if nz <= 5 else 0.0
    dsr = game["days_since_release"]
    old_hinge = max(0.0, dsr - 40) / 20.0
    first_half = nz_idx[:7]
    last_half = nz_idx[-7:]
    accel = _log_slope(last_half, [dv[i] for i in last_half]) - _log_slope(
        first_half, [dv[i] for i in first_half]
    )
    accel = _clip(accel, -0.4, 0.4)
    jump = math.log1p(last1) - math.log1p(last3)
    return [
        slope_g,
        slope_c * rel,
        tstat_c,
        rel,
        math.log1p(last3),
        math.log(max(1e-6, proj_ratio)),
        jump,
        fav,
        game["avg_session_min"],
        min(spike, 12.0),
        is_new,
        math.log1p(game["visits"]),
        math.log(dsr),
        float(nz),
        old_hinge,
        accel,
    ]


def breakout_probability(game):
    """Logistic-regression breakout probability for one eligible game."""
    feats = game_features(game)
    z = BIAS
    for w, f, mu, sd in zip(WEIGHTS, feats, MU, SD):
        z += w * (f - mu) / sd
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def platform_drift(games):
    """Mean of the last 3 days of total daily visits over the first 3."""
    if not games:
        return 0.0
    first = sum(sum(g["daily_visits"][:3]) for g in games) / 3.0
    if first <= 0:
        return 0.0
    last = sum(sum(g["daily_visits"][-3:]) for g in games) / 3.0
    return last / first


def week_kind(drift):
    if drift < DRIFT_GATE:
        return "none"
    if drift < 1.28:
        return "quiet"
    if drift < 1.485:
        return "normal"
    return "viral"


def _expected_dcg(probs, length, counts):
    total = 0.0
    for b in counts:
        den = _dcg_prefix(max(length, min(b, 10)))
        total += sum(probs[i] * DCG_W[i] for i in range(length)) / den
    return total / len(counts)


def choose_length(probs, drift):
    """List length maximising expected DCG under the week's kind."""
    if drift < DRIFT_GATE:
        return 0
    counts = BREAKOUT_COUNTS[week_kind(drift)]
    best_len, best_val = 0, 0.0
    for length in range(1, 11):
        if length > len(probs):
            break
        if probs[length - 1] < PROB_FLOOR:
            break
        val = _expected_dcg(probs, length, counts)
        if val > best_val:
            best_val, best_len = val, length
    return best_len


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    if drift < DRIFT_GATE:
        return []
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_VISITS:
            continue
        if game["days_since_release"] > MAX_DAYS_SINCE_RELEASE:
            continue
        scored.append((breakout_probability(game), game["id"]))
    scored.sort(key=lambda item: -item[0])
    probs = [p for p, _ in scored]
    length = choose_length(probs, drift)
    return [gid for _, gid in scored[:length]]


def discover_paths(argv):
    """Resolve (input_path, output_path).

    Local runs may pass both paths on the command line. At grading time
    the case is the single .in file mounted under /input (or
    MAKEFUN_INPUT_DIR) and the answer goes to /output (or
    MAKEFUN_OUTPUT_DIR) under the same case id.
    """
    if len(argv) >= 3:
        return argv[1], argv[2]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(name for name in os.listdir(in_dir) if name.endswith(".in"))
    if not names:
        raise FileNotFoundError("no .in file in %s" % in_dir)
    case_id = names[0][:-3]
    return os.path.join(in_dir, names[0]), os.path.join(out_dir, case_id + ".out")


def main(argv):
    try:
        in_path, out_path = discover_paths(argv)
    except (OSError, FileNotFoundError) as exc:
        sys.stderr.write("undervisited-radar: cannot find input: %s\n" % exc)
        return 1
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
    except (OSError, ValueError) as exc:
        sys.stderr.write("undervisited-radar: cannot read %s: %s\n" % (in_path, exc))
        return 1
    ranked = rank_snapshot(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
