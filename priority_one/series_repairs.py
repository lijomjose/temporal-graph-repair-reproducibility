"""Exact profile of nonredundant repairs on blocks with few degree-two chains.

Input is a single active vertex-biconnected block, original assertion
indices into edges=(u,v,is_equal). Never assigns separate costs to directions
of an equality. Work depends exponentially on chains, not event count.
"""
from collections import Counter, defaultdict, deque
from math import prod

def chains(ids,edges):
    adj=defaultdict(list)
    for j in ids:
        u,v,_=edges[j];adj[u].append((j,v));adj[v].append((j,u))
    assert adj and min(map(len,adj.values()))>=2
    branch=sorted(u for u,inc in adj.items() if len(inc)>2)
    unseen=set(ids);groups=[]
    for s in branch or [min(adj)]:
        for j,v in adj[s]:
            if j not in unseen:continue
            path=[]
            while True:
                unseen.remove(j);path.append(j)
                if v==s or len(adj[v])!=2:break
                (a,x),(b,y)=adj[v]
                j,v=(a,x) if a!=j else (b,y)
            groups.append(tuple(path))
    assert not unseen
    r=len(ids)-len(adj)+1
    assert len(groups)==(1 if not branch else r+len(branch)-1) and len(groups)<=max(1,3*r-3)
    return groups

def profile_block(ids,edges,max_chains=17):
    """Exact maximum edit count, number of concrete repairs, chain lengths, or no result if capped."""
    gs=chains(ids,edges);q=len(gs)
    if q>max_chains:return None
    vs=sorted({v for j in ids for v in edges[j][:2]});ix={v:i for i,v in enumerate(vs)}
    es=[(j,ix[edges[j][0]],ix[edges[j][1]],edges[j][2]) for j in ids]
    # Test the original graph, breaking one fixed representative per chosen
    # chain. This avoids any assumption about orientations after compression.
    rep={xs[0]:1<<h for h,xs in enumerate(gs)}
    es=[(rep.get(j,0),u,v,eq) for j,u,v,eq in es];n=len(vs)
    def feasible(mask):
        parent=list(range(n))
        def root(u):
            while parent[u]!=u:parent[u]=parent[parent[u]];u=parent[u]
            return u
        for bit,u,v,eq in es:
            if eq and not bit&mask:parent[root(u)]=root(v)
        adj=[[] for _ in range(n)];degree=[0]*n
        for bit,u,v,eq in es:
            if eq or bit&mask:continue
            a,b=root(u),root(v)
            if a==b:return False
            adj[a].append(b);degree[b]+=1
        todo=deque(i for i,d in enumerate(degree) if not d);visited=0
        while todo:
            a=todo.popleft();visited+=1
            for b in adj[a]:
                degree[b]-=1
                if degree[b]==0:todo.append(b)
        return visited==n
    ok=bytearray(1<<q);hist=Counter()
    for m in range(1<<q):
        # Any feasible immediate submask also certifies feasibility of m.
        # Only minimal feasible masks contribute to concrete repair counts.
        b=m;redundant=False
        while b:
            t=b&-b;b-=t
            if ok[m^t]:redundant=True;break
        if redundant:ok[m]=1;continue
        if feasible(m):
            ok[m]=1
            hist[m.bit_count()]+=prod(len(xs) for h,xs in enumerate(gs) if m>>h&1)
    assert hist
    return dict(chains=q,original_edges=len(ids),chain_lengths=sorted(map(len,gs)),
                maximum_edits=max(hist),concrete_repairs=sum(hist.values()),edit_histogram=dict(sorted(hist.items())))
