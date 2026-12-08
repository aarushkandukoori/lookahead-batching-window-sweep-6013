"""Toy single-server batching model on synthetic data.

Toy illustration only. Inspired by Christou et al., Online Batching with
Lookahead: Adversarial Limits and Stochastic Gains (arXiv:2610.16013).
Every design choice here (capacity, unit batch time, the planner, the noise
model, all sizes) belongs to this toy, not to the paper.

Model. Identical jobs arrive over time. One server runs batches of at most
`cap` jobs. Every batch takes exactly 1 time unit, whatever its size. A job's
flow time is its completion time minus its arrival time.

Standard library only, so the computation runs without numpy.
"""
import bisect
import random


def poisson_arrivals(rate, n, seed):
    """Return n sorted Poisson arrival times (a Python list) with a fixed seed."""
    rng = random.Random(seed)
    t = 0.0
    out = []
    for _ in range(n):
        t += rng.expovariate(rate)
        out.append(t)
    return out


def gaussian_noise(n, seed):
    """Return n standard normal draws (a Python list) with a fixed seed."""
    rng = random.Random(seed)
    return [rng.gauss(0.0, 1.0) for _ in range(n)]


def offline_plan(times, t0, cap):
    """Exact minimum total flow time for jobs whose times are all known.

    `times` must be sorted. The server is free from time t0.

    Two simple facts for identical jobs with a fixed batch time are used.
    First, serving jobs in arrival order loses nothing, so batches are
    consecutive groups. Second, a batch should start as soon as its last job
    has arrived and the server is free. The search runs over group sizes up
    to `cap`. For each count of served jobs it keeps only states
    (server free time, cost so far) that no other state beats on both.

    Returns (total_flow_time, size_of_first_batch).
    """
    n = len(times)
    if n == 0:
        return 0.0, 0
    prefix = [0.0]
    for x in times:
        prefix.append(prefix[-1] + x)

    # buckets[i] holds states (free_time, cost, first_batch_size) after i jobs.
    buckets = [[] for _ in range(n + 1)]
    buckets[0].append((t0, 0.0, 0))
    for i in range(n):
        # The next batch cannot start before job i arrives, so free times
        # earlier than times[i] are all equivalent. Clamp them, then prune.
        floor = times[i]
        cand = sorted((e if e > floor else floor, c, f) for e, c, f in buckets[i])
        states = []
        best = float("inf")
        for e, c, f in cand:
            if c < best - 1e-12:
                states.append((e, c, f))
                best = c
        buckets[i] = None

        top = min(i + cap, n)
        for e, c, f in states:
            for j in range(i + 1, top + 1):
                last = times[j - 1]
                end = (last if last > e else e) + 1.0
                cost = c + (j - i) * end - (prefix[j] - prefix[i])
                buckets[j].append((end, cost, f if i > 0 else j))

    best_state = min(buckets[n], key=lambda s: s[1])
    return best_state[1], best_state[2]


def simulate_lookahead(arr, pred, window, cap):
    """Run a generic windowed planner and return (mean_flow_time, mean_batch_size).

    arr    : sorted true arrival times (list).
    pred   : predicted arrival times, one per job (list). Equal to arr means
             perfect lookahead.
    window : the planner sees every job whose TRUE arrival lies in
             (t, t + window], but only through its predicted time (clamped
             to be at least t).

    At each decision time (server free and at least one job waiting, or a new
    arrival while waiting) the planner solves the offline problem over the
    queue plus the visible future jobs. If that plan's first batch uses only
    waiting jobs, it starts now. Otherwise it waits for the next true arrival
    and plans again. With window 0 this is the greedy rule (serve whenever
    free). This is a toy rule chosen for the sweep, not a published method.
    """
    n = len(arr)
    head = 0          # first unserved job (service is first come first served)
    t = arr[0]
    total = 0.0
    batches = 0
    while head < n:
        nxt = bisect.bisect_right(arr, t)   # jobs [head, nxt) are waiting
        if nxt == head:
            t = arr[head]                   # queue empty, jump to next arrival
            continue
        q = nxt - head
        hi = bisect.bisect_right(arr, t + window) if window > 0 else nxt
        fut = sorted(p if p > t else t for p in pred[nxt:hi])
        times = arr[head:nxt] + fut
        _, k = offline_plan(times, t, cap)

        if k <= q or nxt >= n:
            k = max(1, min(k, q))
            done = t + 1.0
            for m in range(head, head + k):
                total += done - arr[m]
            head += k
            batches += 1
            t = done
        else:
            t = arr[nxt]                    # wait for the next true arrival
    return total / n, n / batches
