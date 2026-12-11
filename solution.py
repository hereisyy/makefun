#!/usr/bin/env python3
"""Exact 0/1 knapsack solver for the make.fun bounty
"0/1 Knapsack Blitz: Fastest Solver Wins".

Protocol (from the bounty page):
  * Python 3.13, standard library only, no network.
  * stdin: first line T (number of test cases); each case is one line
    "N W" followed by N lines "weight value".
  * stdout: one line per case, the maximum total value fitting in
    capacity W. The answer must be the exact optimum.

Strategy (adaptive hybrid, per test case):
  1. Preprocess: zero-weight items with positive value are always taken;
     non-positive values and items heavier than W are dropped; if
     everything fits, the answer is the sum of all values.
  2. Cost-based choice between the four exact methods, using
     throughputs calibrated by benchmark.py:
       - array DP over weight (O(N*W)) or over value (O(N*V), storing
         min weight), whichever is cheaper; both use slice +
         list-comprehension updates, which run at C speed;
       - meet-in-the-middle, O(2^(N/2)), only when it is actually
         the cheapest (small N and huge W and V);
       - sparse Pareto-frontier DP otherwise. States are nondominated
         (weight, value) pairs; each item merges its shifted frontier
         and prunes dominated states. It adapts to the instance and
         is usually far faster than an array DP on large random
         instances, because the frontier stays small.
     The Pareto run carries an abort cap derived from the cheapest
     array DP: if the frontier ever grows past the point where the
     Pareto run would cost more than that DP, it bails out to the DP
     (or to meet-in-the-middle for N <= 40). A second, absolute cap
     catches adversarial frontier explosions.

Only the standard library is used. No I/O besides stdin/stdout.
"""

import sys
from bisect import bisect_right

# ---------------------------------------------------------------------------
# Tunables (calibrated by benchmark.py; see README.md)
# ---------------------------------------------------------------------------
# Measured throughputs on this machine (CPython 3.12; 3.13 is similar):
# array-DP cell updates per second, Pareto states processed per item
# per second, and seconds per subset in meet-in-the-middle.
DP_RATE = 10_000_000
PARETO_RATE = 1_000_000
MITM_UNIT = 4e-6
ARRAY_CAP = 500_000     # max W (or total V) for an array DP (memory guard)
PARETO_CAP = 200_000    # absolute frontier size before falling back

_INF = float("inf")


class _FrontierTooLarge(Exception):
    """Raised by the Pareto DP when its frontier exceeds PARETO_CAP."""


# ---------------------------------------------------------------------------
# Strategy 1: DP over weight -- dp[w] = max value with weight exactly w
# ---------------------------------------------------------------------------
def solve_weight_dp(items, W):
    """items: (weight, value) with 0 < weight <= W, value > 0. O(N*W)."""
    dp = [0] * (W + 1)
    for wt, val in items:
        # RHS slices are copies of the old dp, so the update reads the
        # previous row while writing the new one. zip pairs dp[w] with
        # dp[w - wt]; the comprehension keeps the better of the two.
        dp[wt:] = [a if a >= b + val else b + val
                   for a, b in zip(dp[wt:], dp[:W + 1 - wt])]
    return dp[W]


# ---------------------------------------------------------------------------
# Strategy 2: DP over value -- dp[v] = min weight reaching value v
# ---------------------------------------------------------------------------
def solve_value_dp(items, W):
    """items: (weight, value) with 0 < weight <= W, value > 0. O(N*V)."""
    total_v = sum(v for _, v in items)
    big = 10 ** 30
    dp = [big] * (total_v + 1)
    dp[0] = 0
    for wt, val in items:
        # Same slice trick as the weight DP, but minimising weight.
        dp[val:] = [a if a <= b + wt else b + wt
                    for a, b in zip(dp[val:], dp[:total_v + 1 - val])]
    for v in range(total_v, -1, -1):
        if dp[v] <= W:
            return v
    return 0


# ---------------------------------------------------------------------------
# Strategy 3: meet-in-the-middle
# ---------------------------------------------------------------------------
def solve_mitm(items, W):
    """Exact, O(2^(N/2)). Best for small N (<= ~34-40)."""
    n = len(items)
    half = n // 2
    left, right = items[:half], items[half:]

    def subsets(part):
        # All (weight, value) subset sums of this half, pruned to
        # weight <= W as they are built.
        subs = [(0, 0)]
        for w, v in part:
            subs += [(sw + w, sv + v) for sw, sv in subs if sw + w <= W]
        return subs

    # Left half: sort by weight (ties: higher value first) and keep only
    # the Pareto frontier -- values strictly increasing with weight.
    left_subs = subsets(left)
    left_subs.sort(key=lambda p: (p[0], -p[1]))
    left_w = []
    left_v = []
    best = -1
    for w, v in left_subs:
        if v > best:
            best = v
            left_w.append(w)
            left_v.append(v)

    # Right half: for each subset, take the best compatible left subset
    # by binary search on the frontier's weights.
    answer = 0
    for w, v in subsets(right):
        rest = W - w
        i = bisect_right(left_w, rest) - 1
        total = v + (left_v[i] if i >= 0 else 0)
        if total > answer:
            answer = total
    return answer


# ---------------------------------------------------------------------------
# Strategy 4: sparse Pareto-frontier DP
# ---------------------------------------------------------------------------
def solve_pareto(items, W, cap=PARETO_CAP):
    """Exact. States are nondominated (weight, value) pairs.

    States are stored as (weight, -value) tuples: sorting them orders by
    weight ascending and, for equal weights, value descending, so a
    single linear scan keeping a running minimum of -value (i.e. a
    running maximum of value) drops every dominated state. Each item
    shifts the frontier by (w, -v) and merges the two sorted runs --
    Timsort merges two sorted runs in linear time.
    """
    states = [(0, 0)]  # (weight, -value), sorted, values strictly rising
    for w, nv in ((w, -v) for w, v in items):
        shifted = [(sw + w, sv + nv) for sw, sv in states if sw + w <= W]
        if not shifted:
            continue
        merged = sorted(states + shifted)
        pruned = []
        runmin = 1  # -value <= 0, so the first state always passes
        for sw, sv in merged:
            if sv < runmin:
                runmin = sv
                pruned.append((sw, sv))
        states = pruned
        if cap is not None and len(states) > cap:
            raise _FrontierTooLarge(len(states))
    return -states[-1][1] if states else 0


# ---------------------------------------------------------------------------
# Dispatcher: pick the cheapest exact strategy for one test case
# ---------------------------------------------------------------------------
def solve_case(items, W):
    """items: raw (weight, value) pairs. Returns the exact optimum."""
    if W < 0:
        W = 0
    free = 0          # value of zero-weight items (always taken)
    usable = []       # items that can matter: 0 < w <= W, v > 0
    total_w = 0
    total_v = 0
    for w, v in items:
        if w <= 0:
            if w == 0 and v > 0:
                free += v
            continue
        if v <= 0 or w > W:
            continue
        usable.append((w, v))
        total_w += w
        total_v += v
    if not usable:
        return free
    if total_w <= W:  # everything fits
        return free + total_v

    n = len(usable)
    usable.sort()  # by weight; keeps the Pareto frontier compact

    # Cost estimates in seconds for each exact method.
    cost_w = n * W / DP_RATE if W <= ARRAY_CAP else _INF
    cost_v = n * total_v / DP_RATE if total_v <= ARRAY_CAP else _INF
    cost_dp = cost_w if cost_w <= cost_v else cost_v
    # The Pareto frontier of a random instance stays small (bounded by
    # min(W, V) and, in practice, by a small multiple of N); estimate
    # it optimistically and let the abort cap below correct the
    # pessimistic cases.
    s_est = min(W, total_v, 5 * n)
    cost_p = n * s_est / PARETO_RATE
    cost_m = (2 ** (n // 2)) * MITM_UNIT if n <= 40 else _INF

    if cost_m <= cost_p and cost_m <= cost_dp:
        return free + solve_mitm(usable, W)
    if cost_dp <= cost_p:
        if cost_w <= cost_v:
            return free + solve_weight_dp(usable, W)
        return free + solve_value_dp(usable, W)

    # Pareto DP, with an abort cap: once the frontier passes the size
    # at which this run would cost more than the cheapest array DP,
    # bail out to that DP (the frontier only grows, so the run would
    # only get more expensive). The absolute cap catches adversarial
    # explosions for small N, where meet-in-the-middle is the fallback.
    caps = []
    if cost_dp < _INF:
        caps.append(max(100, int(cost_dp * PARETO_RATE / n)))
    if n <= 40:
        caps.append(PARETO_CAP)
    cap = min(caps) if caps else None
    try:
        return free + solve_pareto(usable, W, cap=cap)
    except _FrontierTooLarge:
        # Pick the cheapest exact method that is still feasible.
        if n <= 40 and cost_m <= cost_dp:
            return free + solve_mitm(usable, W)
        if cost_dp < _INF:
            if cost_w <= cost_v:
                return free + solve_weight_dp(usable, W)
            return free + solve_value_dp(usable, W)
        return free + solve_pareto(usable, W, cap=None)


# ---------------------------------------------------------------------------
# I/O: T cases from stdin, one answer line per case on stdout
# ---------------------------------------------------------------------------
def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    t = data[0]
    idx = 1
    out = []
    for _ in range(t):
        if idx + 1 >= len(data):
            break
        n, W = data[idx], data[idx + 1]
        idx += 2
        items = []
        for _ in range(n):
            if idx + 1 >= len(data):
                break
            items.append((data[idx], data[idx + 1]))
            idx += 2
        out.append(str(solve_case(items, W)))
    sys.stdout.write("\n".join(out))


if __name__ == "__main__":
    main()
