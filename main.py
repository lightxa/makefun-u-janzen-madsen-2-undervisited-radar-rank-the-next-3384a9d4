"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from /input/<id>.in
and writes {"ranked": [...]} to /output/<id>.out.

Method, fitted on the kit's 12 public practice snapshots (3 quiet, 3 normal,
3 viral, 3 no-breakout weeks; 68 breakouts among 2325 eligible games):

- Week type is read off the platform drift: the mean of the last 3 days of
  total daily visits over the mean of the first 3. In every practice week
  with no breakouts the drift was at most 1.05, and in every week with
  breakouts it was at least 1.14, so below 1.09 we answer with an empty list.
- Otherwise each eligible game gets a breakout probability from a logistic
  regression on its growth shape. The signals that mattered in practice:
  a smooth exponential rise (log-linear slope over the nonzero days,
  weighted by how many days support it, since a 2-point "perfect" fit
  means nothing), the recent level, the favourites share and session
  length (staying power), and the projected 30-day total under damped
  growth. One-day spikes and fading launches score low: their slope is
  unreliable or their level collapses.
- New launches (few nonzero days) are capped at a low probability: even
  the best-looking launch class broke out only about one time in five.
- The list length is chosen to maximise the expected DCG score under the
  week type's breakout-count distribution (quiet weeks: few breakouts, so
  a short list; viral weeks: more than 10, so a full list of 10), keeping
  only picks whose probability clears a small floor.

Pure stdlib, deterministic, no network.
"""

import json
import math
import os
import sys

# Logistic-regression weights fitted on the 12 practice snapshots
# (features in the order listed in FEATURES; W[0] is the intercept).
W = [-6.252305, 0.060843, -0.509264, 0.744522, -0.4758, 0.625204,
     -0.893267, 0.853151, 0.135609, -0.798559, 1.39918, 0.892858,
     0.952896, 1.117425, 0.889932, -0.947851, -0.481282, 0.235651,
     -0.988028, -0.264941, 0.217913, -0.151842, -0.018066, 0.606155,
     -0.897196]
MU = [8.060291, 4.624823, 4.727516, -3.452491, 0.012575, 0.283759,
      0.359162, 0.005256, 0.003407, 0.018445, 4.722762, -2.272854,
      0.052467, 13.89871, 0.867821, 3.572775, 11.931613, 1.123329,
      0.095484, 1.316215, 0.551504, 0.00508, 1.352264, 0.023307]
SD = [1.31499, 1.50224, 1.571009, 1.584297, 0.061183, 0.255224,
      3.046577, 0.035223, 0.043126, 0.229622, 1.532383, 1.445282,
      0.029847, 7.748136, 0.8429, 1.581743, 4.02776, 0.640807,
      0.293882, 4.772148, 1.728141, 0.018622, 0.341341, 0.09235]

# Week-type gate: drift below this means a week where nothing broke out.
DRIFT_EMPTY = 1.09
# Probability floor for a pick to make the list.
P_FLOOR = 0.04
# Probability caps for games with little history (few nonzero days).
CAP_NEW = 0.25   # 3 or fewer nonzero days
CAP_MID = 0.40   # 4 to 9 nonzero days
# DCG rank weights 1 / log2(i + 1), i = 1..10.
RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]
# Breakout-count distributions per week type, keyed by platform drift.
T_DIST_QUIET = ((2, 0.35), (3, 0.35), (4, 0.30))
T_DIST_NORMAL = ((4, 0.20), (5, 0.25), (6, 0.20), (7, 0.20), (8, 0.15))
T_DIST_VIRAL = ((11, 0.20), (12, 0.15), (13, 0.15), (14, 0.15),
                (15, 0.15), (16, 0.10), (18, 0.10))


def week_drift(games):
    """Mean of the last 3 days of platform-wide daily visits over the
    mean of the first 3 days."""
    n = len(games[0]["daily_visits"]) if games else 0
    if not games or n < 3:
        return 1.0
    first = 0.0
    last = 0.0
    for g in games:
        d = g["daily_visits"]
        first += d[0] + d[1] + d[2]
        last += d[-3] + d[-2] + d[-1]
    return (last / 3.0) / (first / 3.0) if first > 0 else 1.0


def game_features(g, drift3):
    """Feature vector for one game, in the order the weights expect."""
    d = g["daily_visits"]
    n = len(d)
    visits = g["visits"]
    fav = g["favorites"] / visits if visits > 0 else 0.0
    sess = g["avg_session_min"]
    dsr = g["days_since_release"]
    nz = sum(1 for v in d if v > 0)
    l7 = sum(d[-7:]) / 7.0
    last1 = d[-1]
    pts = [(i, math.log(v)) for i, v in enumerate(d) if v > 0]
    m = len(pts)
    if m >= 2:
        mx = sum(p[0] for p in pts) / m
        my = sum(p[1] for p in pts) / m
        den = sum((p[0] - mx) ** 2 for p in pts)
        r = sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else 0.0
        ss_tot = sum((p[1] - my) ** 2 for p in pts)
        ss_res = sum((p[1] - (my + r * (p[0] - mx))) ** 2 for p in pts)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
        lvl = math.exp(my + r * (n - 1 - mx))
        if m > 2 and den > 0:
            se = math.sqrt(max(0.0, ss_res / (m - 2)) / den)
        else:
            se = 1e9
    else:
        r, r2, lvl, se = 0.0, 0.0, float(last1), 1e9
    # Reliability weight: a slope fitted on 2 points is worthless, on 14
    # days it is worth most of its face value.
    w_m = (m - 2) / (m + 1.0) if m >= 2 else 0.0
    if w_m < 0.0:
        w_m = 0.0
    r_w = r * w_m
    r2_w = r2 * w_m
    t_stat = r / se if se > 0.02 else r / 0.02
    if t_stat > 10.0:
        t_stat = 10.0
    elif t_stat < -5.0:
        t_stat = -5.0
    nzvals = sorted(v for v in d if v > 0)
    med = nzvals[len(nzvals) // 2] if nzvals else 0
    spike = max(d) / med if med > 0 else 0.0
    need = 100000 - visits
    req = need / 30.0
    if req < 1.0:
        req = 1.0
    # Damped-growth projection: growth rate shrinks 3% a day.
    rc = r_w
    if rc > 0.30:
        rc = 0.30
    elif rc < -0.05:
        rc = -0.05
    proj = 0.0
    lv = lvl
    for _ in range(30):
        lv *= math.exp(rc * (0.97 ** _))
        proj += lv
    proj_total = visits + proj
    gated = r_w if r2_w > 0.6 else 0.0
    is_new = 1.0 if dsr <= 3 else 0.0
    return [
        math.log1p(visits),
        math.log1p(l7),
        math.log1p(last1),
        math.log(max(1e-6, l7 / req)),
        r_w,
        r2_w,
        t_stat,
        r_w * r2_w,
        gated,
        gated * math.log1p(l7),
        math.log1p(lvl),
        math.log(max(1e-6, proj_total / 100000.0)),
        fav,
        sess,
        fav * sess,
        math.log(dsr) if dsr > 0 else 0.0,
        float(nz),
        math.log1p(spike),
        is_new,
        sess if dsr <= 3 else 0.0,
        math.log1p(last1) if dsr <= 3 else 0.0,
        fav if dsr <= 3 else 0.0,
        drift3,
        drift3 * r_w,
    ]


def breakout_prob(feats):
    z = W[0]
    for i, f in enumerate(feats):
        z += W[i + 1] * (f - MU[i]) / SD[i]
    if z > 30.0:
        z = 30.0
    elif z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snap):
    """Return the ranked list of game ids for one snapshot."""
    games = snap.get("games", [])
    if not games:
        return []
    drift3 = week_drift(games)
    if drift3 < DRIFT_EMPTY:
        return []
    if drift3 < 1.28:
        t_dist = T_DIST_QUIET
    elif drift3 < 1.45:
        t_dist = T_DIST_NORMAL
    else:
        t_dist = T_DIST_VIRAL
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        nz = sum(1 for v in g["daily_visits"] if v > 0)
        p = breakout_prob(game_features(g, drift3))
        if nz <= 3 and p > CAP_NEW:
            p = CAP_NEW
        elif nz <= 9 and p > CAP_MID:
            p = CAP_MID
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    # Choose the list length that maximises the expected DCG score under
    # the week type's breakout-count distribution.
    best_len = 0
    best_ev = 0.0
    for length in range(1, 11):
        num = 0.0
        for i in range(length):
            if i < len(scored):
                num += scored[i][0] * RANK_W[i]
        inv_den = 0.0
        for t, prob in t_dist:
            den_len = length if length > t else t
            if den_len > 10:
                den_len = 10
            inv_den += prob / sum(RANK_W[:den_len])
        ev = num * inv_den
        if ev > best_ev:
            best_ev = ev
            best_len = length
    return [gid for p, gid in scored[:best_len] if p > P_FLOOR]


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    ranked = rank_snapshot(snap)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


def main(argv):
    inputs = []
    if len(argv) > 1:
        inputs = [a for a in argv[1:] if a.endswith(".in")]
    if not inputs:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        try:
            names = sorted(os.listdir(in_dir))
        except OSError:
            names = []
        inputs = [os.path.join(in_dir, name) for name in names
                  if name.endswith(".in")]
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for in_path in inputs:
        stem = os.path.basename(in_path)
        if stem.endswith(".in"):
            stem = stem[:-3]
        process_file(in_path, os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
