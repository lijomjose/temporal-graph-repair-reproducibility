"""Freeze all equalities, compare to editable equality, and certify eligible motifs."""
import argparse,itertools,json,random
from collections import Counter
from pathlib import Path
from inputs import dump
from pilot import makeinst,order_dp,feasible,cost,all_indices
from conflict_support import indexed,decompose
from equality_cut import single_equality_dag
from tie_block_dp import local_order

def check():
    n=4;rng=random.Random(20261203);tested=0
    pairs=list(itertools.combinations(range(n),2))
    for eq in pairs:
        rest=[ab for ab in pairs if ab!=eq]
        for labs in itertools.product(range(3),repeat=len(rest)):
            edges=[(*eq,True)]+[(u,v,False) if y==1 else (v,u,False) for (u,v),y in zip(rest,labs) if y]
            w=[rng.randrange(8) for _ in edges];r=single_equality_dag(n,edges,w)
            strict_orders=[o for o in itertools.permutations(range(n)) if all(o[u]<o[v] for u,v,e in edges if not e)]
            if not strict_orders:assert r is None;continue
            d,val,cert=r
            brute=min(sum(ww for (u,v,e),ww in zip(edges,w) if (tt[u]!=tt[v] if e else tt[u]>=tt[v])) for tt in itertools.product(range(n),repeat=n))
            assert brute==val and sum(w[j] for j in d)==val
            # The reported deletion, not merely its value, must be feasible.
            assert any(all((tt[u]==tt[v] if e else tt[u]<tt[v]) for j,(u,v,e) in enumerate(edges) if j not in d) for tt in itertools.product(range(n),repeat=n))
            tested+=1
    k=32;uv=[(0,1,True)]+[e for i in range(2,2+k) for e in ((0,i,False),(i,1,False))]
    d,val,z=single_equality_dag(k+2,uv,[2]+[1]*(2*k));assert d=={0} and val==2 and z['strict_cut_cost']==k
    return dict(four_vertex_inputs_considered=len(pairs)*3**(len(pairs)-1),applicable_rank_checked=tested,weighted_wide_family=dict(paths=k,editable_optimum=val,equality_frozen_optimum=k))

def run(private,base,out):
    pd=json.loads((private/'predictions.json').read_text())
    docs={x['id']:x for x in json.loads((base/'documents.json').read_text())};dd={};agg={}
    for name,p in sorted(pd.items()):
        ins=makeinst(name,p);ed=indexed(ins);w=[a.weight for a in ins.assertions];opt=docs[name]['methods']['block_order_dp']['cost']
        H=1+sum(w);rows=[r[:3]+[H if r[2]=='EQUAL' else r[3],r[4]] for r in p['rows']]
        f,val,_=order_dp(makeinst(name,dict(events=p['events'],rows=rows)))
        assert all(not ed[i][2] for i in f) and feasible(ins,all_indices(ins)-f) and val==cost(ins,f)>=opt
        saw=[]
        for b in decompose(len(ins.events),ed)[0]:
            ids=sorted(b);vs=sorted({v for i in b for v in ed[i][:2]});ix={v:k for k,v in enumerate(vs)}
            uv=[(ix[ed[i][0]],ix[ed[i][1]],ed[i][2]) for i in ids];ws=[w[i] for i in ids]
            r=single_equality_dag(len(vs),uv,ws)
            if r is None:continue
            d,c,z=r;assert c==local_order(len(vs),uv,ws)[1]
            assert feasible(ins,set(b)-{ids[j] for j in d})
            saw.append(dict(events=len(vs),assertions=len(ids),**z,optimal_cost=c))
        dd[name]=dict(corpus=docs[name]['corpus'],editable_cost=opt,frozen_cost=val,frozen_edits=len(f),eligible=saw)
        a=agg.setdefault(docs[name]['corpus'],Counter());a.update(documents=1,editable_cost=opt,frozen_cost=val,strictly_improved_documents=int(val>opt),eligible_blocks=len(saw),eligible_documents=int(bool(saw)),equal_deleted_on_eligible_blocks=sum(z['deleted_equality'] for z in saw),cost_saved_on_eligible_blocks=sum(z['strict_cut_cost']-z['optimal_cost'] for z in saw))
    dump(out,dict(checks=check(),corpora=agg,documents=dd,scope='Post-hoc: mandatory retention of every predicted equality versus editable equalities; all original weights and candidate pairs unchanged.'))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scratch',type=Path,required=True);a.add_argument('--results',type=Path,required=True);o=a.parse_args();run(o.scratch,o.results,o.results/'equality_ablation.json')
