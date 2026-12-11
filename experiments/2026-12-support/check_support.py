"""Independent semantic truth table for ALL partial pair labellings through n=5.

Rank assignments provide feasibility; inclusion-minimal infeasibility by
immediate-subset tests; a Boolean subset transform gives exact support sets.
This oracle uses neither SCCs, cycles, blocks nor the production verifier.
"""
import itertools, json, argparse, time, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'priority_one'))
from conflict_support import decompose, one_witness


def run(n):
    pairs = list(itertools.combinations(range(n),2)); m=len(pairs); size=4**m
    # Digit 0 absent, 1 strict increasing, 2 strict decreasing, 3 equal.
    feasible=np.zeros(size,dtype=bool)
    for t in itertools.product(range(n), repeat=n):
        idx=sum((1 if t[u]<t[v] else 2 if t[u]>t[v] else 3) << (2*i) for i,(u,v) in enumerate(pairs)); feasible[idx]=True
    for i in range(m):
        a=feasible.reshape(-1,4,4**i);a[:,0,:] |= a[:,1:,:].any(axis=1)
    infeasible=~feasible; minimal=infeasible.copy()
    for i in range(m):
        a=minimal.reshape(-1,4,4**i);b=infeasible.reshape(-1,4,4**i);a[:,1:,:] &= ~b[:,0:1,:]
    masks=np.zeros(size,dtype=np.uint16)
    for i in range(m):
        a=masks.reshape(-1,4,4**i);b=minimal.reshape(-1,4,4**i);a[:,1:,:] |= b[:,1:,:].astype(np.uint16)<<i
    for i in range(m):
        a=masks.reshape(-1,4,4**i);a[:,1:,:] |= a[:,0:1,:]
    removable=0; extras=0; tested=0
    def visit(i,code,edges,indices):
        nonlocal removable,extras,tested
        if i==m:
            blocks,coarse=decompose(n,edges); idx=sum(1<<indices[e] for block in blocks for e in block)
            if idx!=int(masks[code]): raise AssertionError((n,code,idx,int(masks[code]),edges))
            removable+=idx.bit_count();extras+=int(coarse>idx.bit_count());tested+=1;return
        u,v=pairs[i];visit(i+1,code,edges,indices);indices.append(i)
        for k,e in enumerate(((u,v,False),(v,u,False),(u,v,True)),1):
            edges.append(e);visit(i+1,code+(k<<(2*i)),edges,indices);edges.pop()
        indices.pop()
    visit(0,0,[],[]);return dict(n=n,graphs=tested,infeasible=int(infeasible.sum()),minimal_infeasible=int(minimal.sum()),graphs_strictly_better_than_conflicting_scc=extras,support_memberships=removable,mismatches=0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path);a=p.parse_args()
    # Two cycles touching at an articulation, same SCC, no bridges; only one is inconsistent.
    x=[(0,1,False),(1,2,True),(2,0,True),(0,3,True),(3,4,True),(4,0,True)]
    assert {i for b in decompose(5,x)[0] for i in b}=={0,1,2} and decompose(5,x)[1]==6
    assert set(one_witness(5,x,1))=={0,1,2} and one_witness(5,x,4) is None
    rs=[run(n) for n in (3,4,5)];out={'independent_oracle':'finite-rank semantics, minimal subset truth table','targeted_figure_eight':'passed','enumerations':rs}
    print(json.dumps(out,indent=2));
    if a.output:a.output.write_text(json.dumps(out,indent=2)+'\n')
