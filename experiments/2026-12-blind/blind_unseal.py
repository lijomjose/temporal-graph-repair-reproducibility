"""Unseal the blind test: read reference labels ONLY after SEALED_DECISIONS.json is committed.

Implements PROTOCOL.md §5. Reuses the paper's code for blocks, exhaustive repair sets,
insertion and the exact block DP.
"""
import argparse, json, math, random, subprocess, sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
import xml.etree.ElementTree as ET
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parents[0] / '2026-12-support'), str(here.parents[1] / 'priority_one')]
from inputs import INV, dump
from pilot import makeinst, accepted, order_dp, feasible, all_indices, cost
from conflict_support import decompose, indexed
from headroom import local_sets, multiply
from blind_inputs import spans_of, MATRES_XML


def sealed_and_committed():
    f = here / 'SEALED_DECISIONS.json'
    if not f.is_file():
        return False
    tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', str(f)], cwd=here, capture_output=True).returncode == 0
    clean = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', str(f)], cwd=here).returncode == 0
    return tracked and clean


def references(raw):
    gold = {}
    for el in ET.parse(raw / MATRES_XML).getroot():
        x = el.attrib; gold.setdefault('matres-' + x['DOCID'], []).append([x['SOURCE'], x['TARGET'], x['LABEL']])
    for i in range(1, 11):
        x = json.loads((raw / f'omni/test/{i}_final.json').read_text()); spans = spans_of(x); rows = {}
        for r in x['allPairs']:
            a, b, y = str(r['_firstId']), str(r['_secondId']), r['_relation'].upper()
            if spans[a] > spans[b]:
                a, b, y = b, a, INV[y]
            assert (a, b) not in rows; rows[a, b] = y
        gold[f'omnitest-{i}'] = [[a, b, y] for (a, b), y in rows.items()]
    return gold


def attained(ins, correct, blocks, rng):
    """Mixed-oracle style attained repair (mixed_oracle.py), with the pre-specified fallback."""
    all_ = all_indices(ins); S = {i for b in blocks for i in b}; C = set(correct)
    fallback = not feasible(ins, C | (all_ - S))
    D = set()
    for b in blocks:
        pool = sorted(set(b) - C)
        orders = [pool, pool[::-1], sorted(pool, key=lambda i: ins.assertions[i].weight), sorted(pool, key=lambda i: -ins.assertions[i].weight)]
        for _ in range(32):
            q = pool.copy(); rng.shuffle(q); orders.append(q)
        best = None
        for order in orders:
            if not fallback:
                k = C.intersection(b)
            else:
                k = set()
                for i in sorted(C.intersection(b), key=lambda i: (-ins.assertions[i].weight, i)):
                    if feasible(ins, (all_ - S) | k | {i}): k.add(i)
            for i in order:
                if feasible(ins, (all_ - S) | k | {i}) if fallback else feasible(ins, k | {i}):
                    k.add(i)
            d = set(b) - k
            if best is None or (len(d - C), -len(d & C), sorted(d)) > (len(best - C), -len(best & C), sorted(best)):
                best = d
        D |= best
    assert feasible(ins, all_ - D) and all(not feasible(ins, (all_ - D) | {i}) for i in D)
    return D, fallback


def run(raw, scratch, out):
    if not sealed_and_committed():
        sys.exit('Refusing to read references: SEALED_DECISIONS.json is missing or not committed.')
    pred = json.loads((scratch / 'predictions.json').read_text()); gold = references(raw)
    dump(scratch / 'evaluation_only.json', gold)
    sealed = json.loads((here / 'SEALED_DECISIONS.json').read_text())
    res = {}
    for tag in ('matres', 'omnitest'):
        docs = sorted(d for d in pred if d.startswith(tag + '-'))
        P = G = T = A = N = 0; hist = Counter({(0, 0): 1}); exact_ok = True; dev = []
        D_k = D_x = W = 0; fallback_docs = []; ins_k = ins_x = dp_k = dp_x = 0; dp_fail = []; rng = random.Random(20261203)
        for d in docs:
            gm = {(a, b): y for a, b, y in gold[d]}
            if set(gm) != {tuple(r[:2]) for r in pred[d]['rows']}:
                dev.append(d)
            rows = [r for r in pred[d]['rows'] if tuple(r[:2]) in gm]
            N += len(rows); A += sum(r[2] == gm[tuple(r[:2])] for r in rows)
            G += sum(y != 'VAGUE' for y in gm.values())
            ins = makeinst(d, dict(events=pred[d]['events'], rows=rows))
            corr = [gm[a.source, a.target] == a.relation for a in ins.assertions]
            P += len(ins.assertions); T += sum(corr)
            ed = indexed(ins); blocks, _ = decompose(len(ins.events), ed)
            W += sum(not corr[i] for b in blocks for i in b)
            if exact_ok:
                h = Counter({(0, 0): 1})
                for b in blocks:
                    ids = sorted(b); vs = sorted({u for i in ids for u in ed[i][:2]})
                    if any(ed[i][2] for i in ids) or len(vs) > 8 or len(ids) > 18:
                        exact_ok = False; break
                    ix = {v: k for k, v in enumerate(vs)}; uv = [(ix[ed[i][0]], ix[ed[i][1]]) for i in ids]
                    c = sum(1 << j for j, i in enumerate(ids) if corr[i])
                    h = multiply(h, Counter((s.bit_count(), (s & c).bit_count()) for s in local_sets(len(vs), uv)))
                if exact_ok:
                    hist = multiply(hist, h)
            Dd, fb = attained(ins, [i for i, c in enumerate(corr) if c], blocks, rng)
            D_k += len(Dd); D_x += sum(corr[i] for i in Dd)
            fallback_docs += [d] if fb else []
            k = accepted(ins); ins_k += len(k); ins_x += sum(corr[i] for i in k)
            try:
                dd, _, _ = order_dp(ins); dp_k += len(dd); dp_x += sum(corr[i] for i in dd)
            except (ValueError, AssertionError) as e:
                dp_fail.append(f'{d}: {e}')
        F = lambda k, x: Fraction(2 * (T - x), P + G - k)
        raw_f = F(0, 0); cap = sealed['corpora'][tag]['refined_cap_points']
        r = dict(documents=len(docs), pairs=N, P=P, G=G, T=T, accuracy_all_pairs=A / N, raw_micro_f1=float(100 * raw_f),
                 candidate_set_deviations=dev, sealed_decision=sealed['corpora'][tag]['decision'], refined_cap_points=cap)
        if exact_ok:
            best = max(hist, key=lambda z: F(*z)); worst = min(hist, key=lambda z: F(*z))
            r.update(oracle='exact', repairs=sum(hist.values()), max_edits=max(k for k, _ in hist),
                     best=dict(edits=best[0], correct_lost=best[1], gain_points=float(100 * (F(*best) - raw_f))),
                     worst_gain_points=float(100 * (F(*worst) - raw_f)))
            best_gain = 100 * (F(*best) - raw_f)
        else:
            r.update(oracle='bracket', attained_edits=D_k, attained_correct_lost=D_x, support_wrong=W, fallback_documents=fallback_docs,
                     attained_gain_points=float(100 * (F(D_k, D_x) - raw_f)), upper_gain_points=float(100 * (F(W, 0) - raw_f)))
            best_gain = 100 * (F(D_k, D_x) - raw_f)
        r['consistency_check_best_attained_gain_le_cap'] = bool(float(best_gain) <= cap + 1e-12)
        r['insertion'] = dict(edits=ins_k, correct_lost=ins_x, f1=float(100 * F(ins_k, ins_x)))
        r['exact_min_cost'] = None if dp_fail else dict(edits=dp_k, correct_lost=dp_x, f1=float(100 * F(dp_k, dp_x)))
        r['exact_min_cost_failures'] = dp_fail
        res[tag] = r
    dump(out, dict(protocol='PROTOCOL.md', results=res)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', type=Path, required=True); ap.add_argument('--scratch', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); run(a.raw, a.scratch, a.out)
