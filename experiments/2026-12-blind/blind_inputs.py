"""Blind-test inputs: predictions for MATRES test and OmniTemp test. NEVER reads reference labels.

MATRES: Ning et al.'s released seed-102 pre-inference scores. The reference XML is parsed for pair
keys and token positions only; every LABEL attribute is deleted as each element is read.
OmniTemp test: the paper's lexical classifier fitted on all 20 training documents (labels of
TRAINING documents only). For test documents only tokens and mentions are read; allPairs is not
accessed.
"""
import argparse, csv, hashlib, itertools, json, sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np, sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '2026-12-support'))
from inputs import L, INV, omni_features, wt, dump

MATRES_SCORES = 'ning/output/proposed_elmo_lr0.001_seed102.matres.output'
MATRES_XML = 'ning/data/testset-temprel.xml'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def spans_of(x):
    spans = {str(m['m_id']): (min(m['tokens_ids']), max(m['tokens_ids'])) for m in x['allMentions']}
    assert len(spans) == len(x['allMentions']) and len(set(spans.values())) == len(spans)
    return spans


def omni_doc(path, with_labels):
    x = json.loads(Path(path).read_text())
    t = [str(z).casefold() for z in x['tokens']]
    spans = spans_of(x)
    assert all(0 <= a <= b < len(t) for a, b in spans.values())
    ids = sorted(spans, key=lambda z: spans[z])
    pairs = list(itertools.combinations(ids, 2))
    feats = [omni_features(t, spans[a], spans[b]) for a, b in pairs]
    ys = None
    if with_labels:                     # training documents only
        gold = {}
        for r in x['allPairs']:
            a, b, y = str(r['_firstId']), str(r['_secondId']), r['_relation'].upper()
            if spans[a] > spans[b]:
                a, b, y = b, a, INV[y]
            gold[a, b] = y
        assert set(gold) == set(pairs)
        ys = [gold[k] for k in pairs]
    return ids, pairs, feats, ys


def omni_test(raw):
    tr = [omni_doc(raw / f'omni/train/{i}_final.json', True) for i in range(11, 31)]
    vec = DictVectorizer(); X = vec.fit_transform([f for d in tr for f in d[2]]); Y = [y for d in tr for y in d[3]]
    preds = {}
    with threadpool_limits(1):
        model = LogisticRegression(C=1., solver='lbfgs', max_iter=1000, tol=1e-6).fit(X, Y)
        assert max(model.n_iter_) < 1000
        ix = [list(model.classes_).index(y) for y in L]
        for i in range(1, 11):
            ids, pairs, feats, _ = omni_doc(raw / f'omni/test/{i}_final.json', False)
            pr = model.predict_proba(vec.transform(feats))[:, ix]; rows = []
            for (a, b), ps in zip(pairs, pr):
                j = int(np.argmax(ps)); rows.append([a, b, L[j], wt(float(ps[j])), list(map(float, ps))])
            preds[f'omnitest-{i}'] = {'events': ids, 'rows': rows}
    return preds


def matres(raw):
    pred = {}; keys = set()
    with (raw / MATRES_SCORES).open() as f:
        for row in csv.reader(f):
            doc, a, b, ix, *fields = row
            assert len(fields) == 4 and a != b and a and b
            ix = int(ix); ps = [float(s) for s in fields]
            assert 0 <= ix < 4 and all(0 <= p <= 1 for p in ps) and abs(sum(ps) - 1) < 3e-6 and ps[ix] >= max(ps) - 1.1e-6
            key = (doc, *sorted((a, b))); assert key not in keys; keys.add(key)
            pred.setdefault('matres-' + doc, []).append([a, b, L[ix], wt(fields[ix]), ps])
    pred = {k: {'events': sorted({z for r in rows for z in r[:2]}), 'rows': sorted(rows, key=lambda r: (r[0], r[1]))} for k, rows in pred.items()}
    # Label-blind structural parse of the reference file.
    xkeys = {}; ev = {}
    for _, el in ET.iterparse(raw / MATRES_XML, events=('end',)):
        if el.tag != 'SENTENCE':
            continue
        el.attrib.pop('LABEL', None)                      # never stored, never inspected
        x = dict(el.attrib); toks = [t.split('///') for t in (el.text or '').split()]
        name = 'matres-' + x['DOCID']
        xkeys.setdefault(name, set()).add((x['SOURCE'], x['TARGET']))
        src = [t[0].lower() for t in toks if t[-1] == 'E1']; tgt = [t[0].lower() for t in toks if t[-1] == 'E2']
        assert len(src) == 1 and len(tgt) == 1
        ev.setdefault((name, x['SOURCE']), set()).add((x['SOURCE_SENTID'], src[0]))
        ev.setdefault((name, x['TARGET']), set()).add((x['TARGET_SENTID'], tgt[0]))
        el.clear()
    same = set(xkeys) == set(pred) and all(xkeys[d] == {tuple(r[:2]) for r in pred[d]['rows']} for d in pred)
    inconsistent_ids = sum(len(v) > 1 for v in ev.values())
    return pred, dict(pair_keys_and_orientation_match_reference=same, event_ids=len(ev), event_ids_mapping_to_more_than_one_token=inconsistent_ids)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--raw', type=Path, required=True); p.add_argument('--scratch', type=Path, required=True); a = p.parse_args()
    mp, check = matres(a.raw); op = omni_test(a.raw); pred = mp | op
    dump(a.scratch / 'predictions.json', pred)
    files = [MATRES_SCORES, MATRES_XML] + [f'omni/test/{i}_final.json' for i in range(1, 11)] + [f'omni/train/{i}_final.json' for i in range(11, 31)]
    man = dict(sources={f: sha(a.raw / f) for f in files}, versions=dict(numpy=np.__version__, sklearn=sklearn.__version__),
               prediction_sha256=sha(a.scratch / 'predictions.json'), matres_label_blind_check=check,
               candidate_counts={'MATRES test': sum(len(d['rows']) for d in mp.values()), 'OmniTemp test': sum(len(d['rows']) for d in op.values())},
               documents={'MATRES test': len(mp), 'OmniTemp test': len(op)})
    dump(a.scratch / 'blind_input_manifest.json', man); print(json.dumps(man, indent=1))
