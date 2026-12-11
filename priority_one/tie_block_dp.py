"""Exact deletion cost using only connected possible last tie classes.

Small active blocks only; explicit deterministic resource guard; no dependency
on an MILP library. Results and table arithmetic are exact nonnegative integers.
"""
from conflict_support import indexed,decompose
from temporal_repair import feasible,cost


def bits(mask):
    while mask:
        b=mask&-mask; yield b.bit_length()-1; mask ^= b


def local_order(n,edges,weights,max_n=18,max_transitions=5_000_000):
    if n>max_n: raise ValueError('block exceeds event guard')
    N=1<<n; full=N-1
    neigh=[0]*n;cross=[[0]*n for _ in range(n)]
    for (u,v,eq),w in zip(edges,weights):
        cross[u][v]+=w
        if eq: cross[v][u]+=w;neigh[u]|=1<<v;neigh[v]|=1<<u
    # Enumerate connected nonempty vertex sets exactly once (singletons included).
    seen={1<<i for i in range(n)};todo=list(seen);total=0;bl=[]
    while todo:
        b=todo.pop();vs=list(bits(b));total+=1<<(n-len(vs))
        if total>max_transitions:raise ValueError('block exceeds transition guard')
        nb=0
        for i in vs:nb|=neigh[i]
        for i in bits(nb&~b):
            g=b|1<<i
            if g not in seen:seen.add(g);todo.append(g)
        internal=sum(w for (u,v,eq),w in zip(edges,weights) if not eq and b>>u&1 and b>>v&1)
        bl.append((b,vs,internal))
    rows=[]
    for u in range(n):
        row=[0]*N
        for m in range(1,N):
            k=m&-m;row[m]=row[m^k]+cross[u][k.bit_length()-1]
        rows.append(row)
    # Stream the supersets of each tie class in increasing binary order.
    buckets=[[] for _ in range(N)]; dp=[None]*N; dp[0]=0;last=[0]*N
    for j,(b,_,_) in enumerate(bl):buckets[b].append(j)
    for s in range(1,N):
        best=None;best_b=0
        for j in buckets[s]:
            b,vs,internal=bl[j];r=s^b; z=dp[r]+internal+(rows[vs[0]][r] if len(vs)==1 else sum(rows[v][r] for v in vs))
            if best is None or (z,b)<(best,best_b):best,best_b=z,b
            comp=full^b
            if r!=comp:
                nxt=(r-comp)&comp;buckets[nxt|b].append(j)
        dp[s]=best;last[s]=best_b;buckets[s].clear()
    s=full;rank=[-1]*n;step=n
    while s:
        b=last[s];assert b and (b&s)==b
        for i in bits(b):rank[i]=step
        s^=b;step-=1
    dropped={i for i,(u,v,eq) in enumerate(edges) if (rank[u]!=rank[v] if eq else rank[u]>=rank[v])}
    assert sum(weights[i] for i in dropped)==dp[full]
    return dropped,dp[full],total,len(bl)


def solve(inst):
    edges=indexed(inst);blocks,_=decompose(len(inst.events),edges);dropped=set();obj=tr=0
    stats=[]
    for block in blocks:
        ids=sorted(block);vs=sorted({v for j in ids for v in edges[j][:2]});ix={v:i for i,v in enumerate(vs)}
        loc=[(ix[edges[j][0]],ix[edges[j][1]],edges[j][2]) for j in ids];w=[inst.assertions[j].weight for j in ids]
        d,val,ct,b=local_order(len(vs),loc,w);dropped.update(ids[j] for j in d);obj+=val;tr+=ct
        stats.append({'vertices':len(vs),'edges':len(ids),'candidate_tie_classes':b,'transitions':ct})
    assert cost(inst,dropped)==obj and feasible(inst,set(range(len(edges)))-dropped)
    return dropped,obj,stats
