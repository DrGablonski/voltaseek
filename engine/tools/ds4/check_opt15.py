"""Offline opt15 invariants and log checks for TP, session heat and read budgets. Never starts an engine."""
import argparse
from collections import Counter
import math
from pathlib import Path
import random
import re


def check_heat(path):
    # Exercise both request kinds. Any seed on a warm piece is a regression.
    counts = Counter()
    for line in Path(path).read_text(errors="replace").splitlines():
        m = re.search(r"opt15 heat reused=([01]) seed=([01]) settle=([01])", line)
        if not m:
            continue
        reused, seed, settle = map(int, m.groups())
        if settle:
            raise SystemExit("use DS4_SETTLE_MS=0 for the heat test")
        if seed != 1 - reused:
            raise SystemExit(f"unexpected heat reused={reused} seed={seed}, check cache eligibility")
        counts[reused] += 1
    if not counts[0] or not counts[1]:
        raise SystemExit("need both cold and reused pieces")
    print(f"heat OK: {counts[0]} cold seeded, {counts[1]} reused skipped")


def check_reads(path):
    # One server per log. Pair a budget with its actual piece, skipping solo turns.
    pending = None
    samples = []
    errors = []
    misses = 0
    with Path(path).open(errors="replace") as log:
        for line in log:
            m = re.search(r"opt15 read context=(\d+) rows=(\d+) predicted=([0-9.]+) target=([0-9.]+) ms", line)
            if m:
                if pending:
                    raise SystemExit("missing read turn, use one complete server log")
                pending = int(m[1]), int(m[2]), float(m[3]), float(m[4])
            elif pending and "maya ds4 serve: read turn:" in line:
                m = re.search(r"a piece, (\d+) of \d+ read \(([0-9.]+) ms this turn", line)
                if not m:
                    raise SystemExit("unexpected turn after budget")
                start, cap, estimate, target = pending
                pending = None
                if not 0 < int(m[1]) - start <= cap:
                    raise SystemExit("piece outside its budgeted row range or cancelled")
                actual = float(m[2])
                samples.append(actual)
                errors.append(abs(estimate - actual))
                misses += actual > target
    if pending or not samples:
        raise SystemExit("need complete competing reads with MAYA_DS4_READ_PROF=1")
    samples.sort()
    n = len(samples)
    print(f"competing pieces={n} p95_ms={samples[math.ceil(0.95*n)-1]:.1f} max_ms={samples[-1]:.1f} "
          f"over_target={misses}/{n} mean_abs_error_ms={sum(errors)/n:.1f}")


def audit(path):
    masks = [Counter(), Counter()]
    early = [0, 0]
    for line in Path(path).read_text(errors="replace").splitlines():
        m = re.search(r"opt15 mask rank=([01]) (layer=\d+ piece=\d+ rows=\d+ early=(\d+) cpu=\d+ hash=[a-f0-9]+)", line)
        if m:
            rank = int(m[1])
            masks[rank][m[2]] += 1
            early[rank] += int(m[3])
    if not masks[0] or masks[0] != masks[1]:
        raise SystemExit(f"missing or asymmetric TP masks: {[list((masks[i] - masks[1-i]).items())[:3] for i in range(2)]}")
    if not early[0]:
        raise SystemExit("equal masks but no hybrid prefetch exercised")
    print(f"TP2 masks agree on {sum(masks[0].values())} units, {early[0]} early reads per rank")


def select(keys, ids, k, sequence=False):
    # Exact baseline. The key is ord_key's unsigned 32-bit result (all
    # bit patterns reachable, including positive/negative NaNs and zero).
    threshold = sorted((keys[i] for i in ids), reverse=True)[k - 1]
    result = [i for i in ids if keys[i] > threshold]
    result += [i for i in ids if keys[i] == threshold][: k - len(result)]
    return (sorted(result) if sequence else result), threshold


def rolling(keys, k):
    ids = list(range(6144))
    rounds = 0
    for start in range(6144, len(keys), 1024):
        if len(ids) > 5120:
            rounds += 1
            if rounds > 2:
                return select(keys, range(len(keys)), k)[0]
            ids, threshold = select(keys, ids, k, True)
        ids.extend(i for i in range(start, min(start + 1024, len(keys))) if keys[i] > threshold)
        assert len(ids) <= 6144
    return select(keys, ids, k)[0]


def check():
    rng = random.Random(1743)
    # Ring-relative and absolute coordinates across a piece, slab, and restore.
    pairs = 0
    for lo in (0, 1, 127, 128, 2472, 131071):
        for start in (lo, lo + 1, lo + 63, lo + 128, lo + 129):
            for t in range(260):
                first = max(128 - start + lo, t + 1)
                visible = range(start - 128 + first, start + t + 1)
                assert visible == range(max(lo, start + t - 127), start + t + 1)
                if start == lo == 2472 and t < 128:
                    pairs += len(visible)
    assert pairs == 8256
    # Two equal-probability draws. A later confidence made a failed first
    # decision profitable only after A. The prefix rule cannot change it.
    def window(q):
        scores = [(1 + sum(q[:i])) / cost for i, cost in enumerate((1, 1.65, 1.90)[:len(q)+1])]
        return scores.index(max(scores))
    chains = [[0.6, 0.6 * v] for v in (0.95, 0.10)]
    assert [window(q) for q in chains] == [2, 0]
    assert [window(q[:1]) for q in chains] == [0, 0]
    # The compact plan partitions all real rows, including partial WMMA tiles.
    for rm in (1, 2, 4):
        for fat in (0, 32, 64, 128):
            for rows in range(258):
                if fat and rows >= fat:
                    continue
                actual = []
                if rows <= 16:
                    width = 4 if rows <= 4 else 8 if rows <= 8 else 16
                    actual.extend(i for i in range(width) if i < rows)
                else:
                    for base in range(0, rows, 64 * rm):
                        for warp in range(4):
                            if warp * 16 >= rows - base:
                                continue
                            for q in range(rm):
                                start = base + 64*q + warp*16
                                actual.extend(range(start, min(start+16, rows)))
                assert sorted(actual) == list(range(rows))
    # Different ring sizes and rank-local waste tallies must not matter.
    for _ in range(200):
        counts = [rng.randrange(32) for _ in range(384)]
        weights = [rng.random() for _ in counts]
        plans = []
        for rings in ((4, 80), (80, 4)):
            p = [v / sum(weights) for v in weights]
            q = [-math.expm1(6 * 2654 * math.log1p(-v)) for v in p]
            cand = [i for i in range(384) if q[i] >= 0.9 and 6 * 2654 * p[i] > 10]
            plans.append(sorted(cand, key=lambda i: -q[i])[:2*min(rings)])
        for i, n in enumerate(counts):
            cpu = 0 < n <= 10 and i not in plans[0]
            gpu = [n > 10 or (n > 0 and i in plan) for plan in plans]
            assert 2*cpu + sum(gpu) == 2*(n > 0)
    cases = 0
    for n in (16384, 17333, 65537):
        for keys in ([0]*n, list(range(n)), list(range(n, 0, -1)),
                     [rng.getrandbits(32) for _ in range(n)], [rng.randrange(8) for _ in range(n)],
                     [rng.choice([0, 0x7fffffff, 0x80000000, 0xff800000, 0xffffffff]) for _ in range(n)]):
            for k in (1, 127, 512, 2048):
                assert select(keys, range(n), k)[0] == rolling(keys, k)
                cases += 1
    print(f"offline models OK: {pairs} SWA pairs, draft counterexample, TP2 coverage, expert tiles, {cases} ordered top-k cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--heat-log", help="check the cold-only policy in a DS4_OPT15_CHECK server log")
    mode.add_argument("--read-log", help="summarize the predicted and actual piece times in one server log")
    mode.add_argument("--masks", help="audit a DS4_OPT15_CHECK TP2 stderr log")
    args = parser.parse_args()
    if args.masks:
        audit(args.masks)
    elif args.heat_log:
        check_heat(args.heat_log)
    elif args.read_log:
        check_reads(args.read_log)
    else:
        check()
