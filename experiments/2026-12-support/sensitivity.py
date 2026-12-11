"""Post-hoc checks: conditional document resampling and alternative edit utilities."""
import argparse,json
from pathlib import Path
import numpy as np
from inputs import dump,wt
from pilot import makeinst,accepted,order_dp,greedy_mixed,feasible,all_indices,cost

def resample(docs,rng,B):
    sel=rng.integers(0,len(docs),(B,len(docs)))
    def totals(values):return np.asarray(values)[sel].sum(axis=1)
    def interval(x):
        f=x[np.isfinite(x)]
        return None if not len(f) else dict(p025=float(np.quantile(f,.025)),p975=float(np.quantile(f,.975)),defined=len(f))
    g=totals([d['gold_decisive'] for d in docs]);out={}
    for a,b in [('block_order_dp','insertion'),('block_order_dp','greedy'),('block_order_dp','raw'),('matched_mip','greedy')]:
        def col(m,k):return totals([d['methods'][m][k] for d in docs])
        def f1(m):return 2*col(m,'tp')/(g+col(m,'asserted'))
        z={'micro_F1_difference_points':interval(100*(f1(a)-f1(b)))}
        if b!='raw':
            base=col(b,'cost');ratio=np.full(len(base),np.nan)
            np.divide(100*(base-col(a,'cost')),base,out=ratio,where=base!=0)
            z['aggregate_relative_cost_reduction_percent']=interval(ratio)
        out[a+'_vs_'+b]=z
    return out

def alternatives(pred,gold,summary):
    out={};scores={}
    for doc,d in pred.items():
        corp='OmniTemp' if doc.startswith('omni-') else 'TCR';truth={(u,v):y for u,v,y in gold[doc]}
        for rule in ('frozen_top','margin','cardinality_then_frozen_top'):
            # A doc-wide constant strictly greater than the sum of original
            # costs makes the latter comparison lexicographic without ties
            # between solutions of different cardinality.
            big=1+sum(r[3] for r in d['rows'] if r[2]!='VAGUE')
            def weight(r):
                ps=sorted(r[4],reverse=True)
                if rule=='margin':return max(1,wt(ps[0]-ps[1]))
                if rule=='cardinality_then_frozen_top':return big+r[3]
                return r[3]
            ins=makeinst(doc,dict(events=d['events'],rows=[r[:3]+[weight(r),r[4]] for r in d['rows']]))
            a,val,stats=order_dp(ins);methods={'exact':a,'insertion':accepted(ins)}
            di={v.id:j for j,v in enumerate(ins.assertions)}
            methods['cycle_greedy']={di[ix] for ix in greedy_mixed(ins)['deleted_ids']}
            for method,drops in methods.items():
                assert feasible(ins,all_indices(ins)-drops) and cost(ins,drops)>=val
                k=(corp,rule,method);z=scores.setdefault(k,dict(edits=0,correct_lost=0,frozen_top_cost=0,objective=0,attains_optimum_documents=0))
                z['edits']+=len(drops);z['correct_lost']+=sum(truth[v.source,v.target]==v.relation for i,v in enumerate(ins.assertions) if i in drops)
                z['frozen_top_cost']+=sum(d['rows'][int(ins.assertions[i].id)][3] for i in drops)
                z['objective']+=cost(ins,drops);z['attains_optimum_documents']+=int(cost(ins,drops)==val)
    for (corp,rule,method),z in scores.items():
        v=summary[corp];z['micro_f1']=2*(v['methods']['raw']['tp']-z['correct_lost'])/(v['decisive']+v['gold_decisive']-z['edits'])
        if rule=='frozen_top' and method=='exact':assert z['frozen_top_cost']==v['methods']['block_order_dp']['cost']
        if rule=='cardinality_then_frozen_top':del z['objective'] # doc-specific constants; not a comparable corpus-level utility
        out.setdefault(corp,{}).setdefault(rule,{})[method]=z
    return out

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scratch',type=Path,required=True);a.add_argument('--results',type=Path,required=True);o=a.parse_args()
    read=lambda p:json.loads(p.read_text());ds=read(o.results/'documents.json');su=read(o.results/'summary.json')
    rng=np.random.default_rng(20261202);B=20000
    dump(o.results/'sensitivity.json',dict(resamples=B,seed=20261202,uncertainty='Paired document percentile ranges, conditional on the fitted predictors; OmniTemp overlapping training sets are not refit.',paired_document_bootstrap={c:resample([d for d in ds if d['corpus']==c],rng,B) for c in sorted(su)},edit_utility_checks=alternatives(read(o.scratch/'predictions.json'),read(o.scratch/'evaluation_only.json'),su)))
