"""Compare the paper's production code with the independent oracle (oracle.c).

For each graph the oracle gives, by brute force over subsets:
  the conflict support (union of minimal conflicts), the largest nonredundant repair and the
  histogram of nonredundant repairs by size.
This script checks, against the production modules used for every number in the paper:
  decompose()        union of active blocks == support                     (Appendix A)
  profile()['U']     cycle-rank cap >= every nonredundant repair            (Theorem 2)
  profile_block()    per-block edit histograms multiply to the oracle's     (Section 4.3, exact
                     histogram, and the refined cap equals the maximum       enumeration)
  strict_max_deletions()  equals the maximum on strict-only blocks

Usage:
  python check_production.py file N ORACLE_OUTPUT        lines "code support maxdel hist" (exhaustive mode)
  python check_production.py random ORACLE_BINARY COUNT SEED    random sparse graphs with long chains
"""
import itertools, json, random, subprocess, sys, time
from collections import Counter
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parents[1] / 'priority_one'), str(here.parent / '2026-12-support')]
from conflict_support import decompose
from series_repairs import profile_block
from unlabelled_ceiling import profile, strict_max_deletions


def decode(n, code):
    pairs = list(itertools.combinations(range(n), 2)); es = []
    for i, (u, v) in enumerate(pairs):
        d = code >> (2 * i) & 3
        if d == 1: es.append((u, v, False))
        elif d == 2: es.append((v, u, False))
        elif d == 3: es.append((u, v, True))
    return es


def parse_hist(s):
    return Counter({int(a): int(b) for a, b in (x.split(':') for x in s.split(','))})


def production(n, es):
    blocks, z = profile(n, es)
    support = sum(1 << j for b in blocks for j in b)
    hist = Counter({0: 1}); refined = 0; unresolved = 0; strict_ok = True
    for b in blocks:
        sr = profile_block(b, es)
        if sr is None:
            unresolved += 1; refined += len(b) - len({v for j in b for v in es[j][:2]}) + 1; hist = None; continue
        refined += sr['maximum_edits']
        st = strict_max_deletions(b, es)
        if st is not None and st != sr['maximum_edits']: strict_ok = False
        if hist is not None:
            new = Counter()
            for i, a in hist.items():
                for j, c in sr['edit_histogram'].items(): new[i + j] += a * c
            hist = new
    return support, z['U'], refined, unresolved, hist, strict_ok


def check(n, es, sup, mx, hist, stats, cap=None, act=None):
    support, U, refined, unresolved, phist, strict_ok = production(n, es)
    stats['graphs'] += 1; stats['unresolved_blocks'] += unresolved
    bad = []
    if support != sup: bad.append('support')
    if mx > U: bad.append('theorem2')
    if cap is not None and U != cap: bad.append('cap_vs_oracle_structure')
    if act is not None and act != sup: bad.append('oracle_structure_support')
    if unresolved == 0:
        stats['fully_enumerated'] += 1
        if refined != mx: bad.append('refined_cap')
        if Counter({k: v for k, v in phist.items() if v}) != hist: bad.append('histogram')
    elif refined < mx: bad.append('refined_cap_below_max')
    if not strict_ok: bad.append('strict_max')
    stats['cap_attained'] += U == mx; stats['refined_cap_attained'] += refined == mx
    stats['repairs'] += sum(hist.values())
    for b in bad: stats['mismatch_' + b] += 1
    if bad and stats['examples'] < 5:
        stats['examples'] += 1; print('MISMATCH', bad, n, es, file=sys.stderr)


def from_file(n, path):
    stats = Counter()
    with open(path) as f:
        for line in f:
            code, sup, mx, h = line.split()
            check(n, decode(n, int(code)), int(sup), int(mx), parse_hist(h), stats)
    return stats


def random_graph(rng):
    """Seven in ten graphs: a random connected skeleton on 3-6 events (tree plus 1-6 extra edges)
    whose edges are subdivided into chains of 1-4 assertions. Three in ten: a dense skeleton on 7-8
    events with up to 18 assertions and no subdivision. One third get independent random labels; one third place the events on
    a circle and orient each arc the shorter way round (many directed cycles); one third follow a
    random order (consistent) with 2-4 assertions reversed. About one assertion in five is an equality."""
    dense = rng.random() < 0.3        # dense 7-8 event graphs, no subdivision
    n0 = rng.randint(7, 8) if dense else rng.randint(3, 6)
    extra = rng.randint(4, 18 - (n0 - 1)) if dense else rng.randint(1, 6)
    skel = {(rng.randrange(i), i) for i in range(1, n0)}
    while len(skel) < n0 - 1 + extra and len(skel) < n0 * (n0 - 1) // 2:
        a, b = sorted(rng.sample(range(n0), 2)); skel.add((a, b))
    n = n0; pairs = []
    for a, b in sorted(skel):
        path = [a] + list(range(n, n + (0 if dense else rng.choice([0, 0, 1, 1, 2, 3])))) + [b]; n += len(path) - 2
        pairs += list(zip(path, path[1:]))
    if len(pairs) > 18 or n > 16:
        return None
    mode = rng.randrange(3); es = []
    if mode == 0:                      # independent random labels
        for u, v in pairs:
            r = rng.random()
            es.append((u, v, True) if r < 0.2 else (u, v, False) if r < 0.6 else (v, u, False))
    elif mode == 1:                    # events on a circle, arcs along the shorter way round
        ang = [rng.random() for _ in range(n)]
        for u, v in pairs:
            fwd = (ang[v] - ang[u]) % 1.0 < 0.5
            es.append((u, v, True) if rng.random() < 0.2 else (u, v, False) if fwd else (v, u, False))
    else:                              # a consistent order with 2-4 assertions reversed
        pos = rng.sample(range(n), n)
        es = [(u, v, True) if rng.random() < 0.2 else ((u, v, False) if pos[u] < pos[v] else (v, u, False)) for u, v in pairs]
        for j in rng.sample(range(len(es)), min(len(es), rng.randint(2, 4))):
            u, v, eq = es[j]; es[j] = (u, v, False) if eq else (v, u, False)
    return n, es


def from_random(binary, count, seed):
    rng = random.Random(seed); graphs = []
    while len(graphs) < count:
        g = random_graph(rng)
        if g: graphs.append(g)
    text = ''.join(f"{n} {len(es)} " + ' '.join(f"{u} {v} {int(eq)}" for u, v, eq in es) + '\n' for n, es in graphs)
    out = subprocess.run([binary, 'list'], input=text, capture_output=True, text=True)
    print(out.stderr.strip(), file=sys.stderr)
    stats = Counter(); edges = Counter(); chains_seen = Counter()
    for (n, es), line in zip(graphs, out.stdout.splitlines()):
        sup, mx, h, act, cap = line.split()
        check(n, es, int(sup), int(mx), parse_hist(h), stats, cap=int(cap), act=int(act))
        edges[len(es)] += 1
        for b in decompose(n, es)[0]:
            sr = profile_block(b, es)
            if sr: chains_seen[max(sr['chain_lengths'])] += 1
    stats['oracle_exit'] = out.returncode
    return stats, dict(sorted(edges.items())), dict(sorted(chains_seen.items()))


if __name__ == '__main__':
    t = time.time()
    if sys.argv[1] == 'file':
        s = from_file(int(sys.argv[2]), sys.argv[3]); extra = {}
    else:
        s, e, c = from_random(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
        extra = {'edges_per_graph': e, 'active_blocks_by_longest_chain': c}
    s.pop('examples', None)
    print(json.dumps(dict(s, **extra, seconds=round(time.time() - t, 1)), indent=1, default=str))
