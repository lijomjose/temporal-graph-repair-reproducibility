"""Exact single-equality repair in a strict DAG by one directed min cut."""
from collections import deque

def single_equality_dag(n,edges,weights):
    """None if inapplicable. Otherwise (deleted original indices, value, certificate).

    Assumptions: one assertion per unordered pair; no loops; nonnegative
    integer costs. Graph may be disconnected. Equality counts once.
    """
    eqs=[i for i,e in enumerate(edges) if e[2]]
    if len(eqs)!=1:return None
    assert len(edges)==len(weights) and all(isinstance(w,int) and w>=0 for w in weights)
    eq=eqs[0];adj=[[] for _ in range(n)];ind=[0]*n
    for j,(u,v,e) in enumerate(edges):
        if not e:adj[u].append((v,j));ind[v]+=1
    q=deque(i for i in range(n) if not ind[i]);order=[]
    while q:
        u=q.popleft();order.append(u)
        for v,_ in adj[u]:
            ind[v]-=1
            if ind[v]==0:q.append(v)
    if len(order)!=n:return None
    s,t,_=edges[eq]
    if order.index(s)>order.index(t):s,t=t,s
    # Residual adjacency, storing both directions explicitly (integer flow).
    g=[[] for _ in range(n)]
    for u in range(n):
        for v,j in adj[u]:
            a=len(g[u]);b=len(g[v])
            g[u].append([v,b,weights[j]]);g[v].append([u,a,0])
    flow=0
    while True:
        par={s:None};q=deque([s])
        while q and t not in par:
            u=q.popleft()
            for k,(v,_,cap) in enumerate(g[u]):
                if cap>0 and v not in par:par[v]=(u,k);q.append(v)
        if t not in par:break
        path=[];v=t
        while v!=s:
            u,k=par[v];path.append((u,k));v=u
        d=min(g[u][k][2] for u,k in path)
        for u,k in path:
            v,b,_=g[u][k];g[u][k][2]-=d;g[v][b][2]+=d
        flow+=d
    side=set(par);cut={j for u in side for v,j in adj[u] if v not in side}
    assert flow==sum(weights[j] for j in cut)
    drop={eq} if weights[eq]<flow else cut
    return drop,min(weights[eq],flow),dict(equality_cost=weights[eq],strict_cut_cost=flow,cut_size=len(cut),deleted_equality=eq in drop)
