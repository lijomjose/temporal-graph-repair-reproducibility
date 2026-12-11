"""Post-hoc calibration check (simulated-review item R1.3), OmniTemp development predictions only.

Design fixed before running:
- For each outer fold k, fit ONE temperature T_k by minimising negative log-likelihood on inner
  out-of-fold predictions over that fold's 16 training documents (4 inner folds by sorted position
  modulo 4; same features and classifier as inputs.py). No outer-evaluation label is used for fitting.
- Apply T_k to the frozen outer predictions: p_T proportional to p**(1/T). The argmax, and therefore
  every label and every F1 count of the raw output, is unchanged.
- New weights = round_half_up(1000 * max p_T). Re-run cycle greedy, confidence insertion and the exact
  block DP with these weights and score them as in pilot.py.
- Calibration is summarised by the expected calibration error of the top label (15 equal-width bins).
TCR is not included: its released file has no training-set predictions from which to fit a temperature.
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'priority_one'))
from inputs import L, INV, omni_features, wt
from pilot import makeinst, accepted, order_dp, greedy_mixed, feasible, all_indices
import itertools


def load_docs(raw):
    docs = {}
    for i in range(11, 31):
        x = json.loads((raw / f'omni/train/{i}_final.json').read_text()); t = [str(z).casefold() for z in x['tokens']]
        spans = {str(m['m_id']): (min(m['tokens_ids']), max(m['tokens_ids'])) for m in x['allMentions']}
        ids = sorted(spans, key=lambda z: spans[z]); pairs = list(itertools.combinations(ids, 2)); gold = {}
        for r in x['allPairs']:
            a, b, y = str(r['_firstId']), str(r['_secondId']), r['_relation'].upper()
            if spans[a] > spans[b]:
                a, b, y = b, a, INV[y]
            gold[a, b] = y
        docs[i] = ([omni_features(t, spans[a], spans[b]) for a, b in pairs], [gold[k] for k in pairs])
    return docs


def fit_predict(docs, train, test):
    vec = DictVectorizer(); X = vec.fit_transform([f for i in train for f in docs[i][0]]); Y = [y for i in train for y in docs[i][1]]
    with threadpool_limits(1):
        m = LogisticRegression(C=1., solver='lbfgs', max_iter=1000, tol=1e-6).fit(X, Y)
        ix = [list(m.classes_).index(y) for y in L]
        return {i: m.predict_proba(vec.transform(docs[i][0]))[:, ix] for i in test}


def temper(p, T):
    z = np.log(np.clip(p, 1e-300, 1)) / T; z -= z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def nll(p, y, T):
    return -np.mean(np.log(np.clip(temper(p, T)[np.arange(len(y)), y], 1e-300, 1)))


def ece(p, y, bins=15):
    c = p.max(1); hit = p.argmax(1) == y; e = 0.
    for lo in np.linspace(0, 1, bins, endpoint=False):
        s = (c > lo) & (c <= lo + 1 / bins)
        if s.any():
            e += s.mean() * abs(hit[s].mean() - c[s].mean())
    return float(e)


def main(raw, scratch, out):
    docs = load_docs(raw); pred = json.loads((scratch / 'predictions.json').read_text()); gold = json.loads((scratch / 'evaluation_only.json').read_text())
    temps = {}; allp = []; ally = []
    for k in range(5):
        train = [i for i in range(11, 31) if i % 5 != k]; inner_p = []; inner_y = []
        for j in range(4):
            itest = [d for n, d in enumerate(sorted(train)) if n % 4 == j]; itrain = [d for d in train if d not in itest]
            pr = fit_predict(docs, itrain, itest)
            for d in itest:
                inner_p.append(pr[d]); inner_y += [L.index(y) for y in docs[d][1]]
        P_in = np.vstack(inner_p); y_in = np.array(inner_y)
        r = minimize_scalar(lambda T: nll(P_in, y_in, T), bounds=(0.05, 20), method='bounded')
        temps[k] = float(r.x)
    res = {}
    for rule in ('frozen', 'calibrated'):
        agg = {m: dict(edits=0, lost=0, cost_frozen=0) for m in ('greedy', 'insertion', 'exact')}
        for name, d in pred.items():
            if not name.startswith('omni-'):
                continue
            i = int(name.split('-')[1]); T = temps[i % 5]
            gm = {(a, b): y for a, b, y in gold[name]}
            rows = []
            for a, b, y, w, ps in d['rows']:
                p = np.array([ps]); q = temper(p, T)[0]
                assert L[int(np.argmax(q))] == y
                rows.append([a, b, y, w if rule == 'frozen' else max(1, wt(float(q.max()))), ps])
                if rule == 'frozen':
                    allp.append(p[0]); ally.append(L.index(gm[a, b]))
            ins = makeinst(name, dict(events=d['events'], rows=rows)); corr = [gm[a.source, a.target] == a.relation for a in ins.assertions]
            fw = {a.id: r[3] for a, r in zip(ins.assertions, [r for r in d['rows'] if r[2] != 'VAGUE'])}
            idx = {a.id: j for j, a in enumerate(ins.assertions)}
            sets = {'insertion': accepted(ins), 'exact': order_dp(ins)[0], 'greedy': {idx[x] for x in greedy_mixed(ins)['deleted_ids']}}
            for m, dl in sets.items():
                assert feasible(ins, all_indices(ins) - dl)
                agg[m]['edits'] += len(dl); agg[m]['lost'] += sum(corr[j] for j in dl); agg[m]['cost_frozen'] += sum(fw[ins.assertions[j].id] for j in dl)
        res[rule] = agg
    P = sum(1 for n, d in pred.items() if n.startswith('omni-') for r in d['rows'] if r[2] != 'VAGUE')
    G = sum(1 for n, g in gold.items() if n.startswith('omni-') for *_, y in g if y != 'VAGUE')
    T_ = 0
    for n, d in pred.items():
        if n.startswith('omni-'):
            gm = {(a, b): y for a, b, y in gold[n]}
            T_ += sum(1 for a, b, y, *_ in d['rows'] if y != 'VAGUE' and gm[a, b] == y)
    F = lambda k, x: 100 * 2 * (T_ - x) / (P + G - k)
    for rule in res:
        for m, z in res[rule].items():
            z['f1'] = F(z['edits'], z['lost']); z['f1_change_vs_raw'] = z['f1'] - F(0, 0)
    Pall = np.vstack(allp); yall = np.array(ally)
    Pcal = np.vstack([temper(Pall[j:j + 1], temps[int(n.split('-')[1]) % 5])[0] for j, n in enumerate(
        [n for n, d in pred.items() if n.startswith('omni-') for _ in d['rows']])])
    outj = dict(design=__doc__.strip(), temperatures_by_fold=temps, raw_f1=F(0, 0),
                ece_top_label=dict(frozen=ece(Pall, yall), calibrated=ece(Pcal, yall)), repairs=res)
    Path(out).write_text(json.dumps(outj, indent=1)); print(json.dumps({k: v for k, v in outj.items() if k != 'design'}, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', type=Path, required=True); ap.add_argument('--scratch', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); main(a.raw, a.scratch, a.out)
