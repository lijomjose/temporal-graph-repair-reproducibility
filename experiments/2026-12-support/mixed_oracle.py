"""Constructive gold-assisted lower bound on BEST attainable nonredundant F1.

Keep all correct assertions (when jointly feasible), then saturate every local
block. Try fixed, recorded orders; choose most false deletions locally. Never
claim exhaustive search here. A separate support-count upper bound brackets
the optimum. Checks every attempted reinstatement on the full selected repair.
"""
from pathlib import Path
import argparse,json,random
from inputs import dump
from pilot import makeinst,indexed,decompose,feasible,all_indices

def run(private,out):
    pd=json.loads((private/'predictions.json').read_text())
    gd=json.loads((private/'evaluation_only.json').read_text())
    rr={};rng=random.Random(20261203)
    for doc,p in sorted(pd.items()):
        if not doc.startswith('omni-'):continue
        ins=makeinst(doc,p);truth={(a,b):y for a,b,y in gd[doc]}
        C={i for i,a in enumerate(ins.assertions) if truth[a.source,a.target]==a.relation}
        all_=all_indices(ins);blocks,_=decompose(len(ins.events),indexed(ins));S={i for b in blocks for i in b}
        assert feasible(ins,C|all_-S)
        D=set()
        for b in blocks:
            pool=sorted(set(b)-C);orders=[pool,pool[::-1],sorted(pool,key=lambda i:ins.assertions[i].weight), sorted(pool,key=lambda i:-ins.assertions[i].weight)]
            for _ in range(32):
                a=pool.copy();rng.shuffle(a);orders.append(a)
            best=None
            for order in orders:
                k=C.intersection(b)
                for i in order:
                    if feasible(ins,k|{i}):k.add(i)
                d=set(b)-k
                if best is None or (len(d),sorted(d))>(len(best),sorted(best)):best=d
            D.update(best)
        assert D<=S-C and feasible(ins,all_-D)
        assert all(not feasible(ins,(all_-D)|{i}) for i in D)
        rr[doc]=dict(T=len(C),P=len(all_),G=sum(y!='VAGUE' for y in truth.values()),false_deletions_attained=len(D),support_false=len(S-C))
    v={k:sum(z[k] for z in rr.values()) for k in next(iter(rr.values()))}
    f=lambda k:2*v['T']/(v['P']+v['G']-k)
    dump(out,dict(scope='Gold-assisted OmniTemp training OOF diagnostic only; interval, not exact ceiling or predictor performance.',seed=20261203,orders_per_block=36,documents=rr,totals=v,raw_f1=f(0),attained_f1_lower_bound_on_best=f(v['false_deletions_attained']),support_only_upper_bound_on_best=f(v['support_false'])))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scratch',type=Path,required=True);a.add_argument('--out',type=Path,required=True);o=a.parse_args();run(o.scratch,o.out)
