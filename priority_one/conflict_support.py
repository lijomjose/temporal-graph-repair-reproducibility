"""Exact union of minimal unsatisfiable sets for strict/equal point comparisons.

One edge per unordered pair, no loops. Input edges are (u,v,equality); a strict
edge is directed u->v. Equality is ONE assertion with reversible traversal.
Block DFS and SCC DFS are iterative. No ranking scores or labels are needed.
"""
from __future__ import annotations
from itertools import chain


def decompose(n, edges):
    """(active edge blocks, number of edges inside SCCs containing a strict edge).

    Blocks are vertex-biconnected components (their EDGE sets partition the
    graph), not the components obtained by deleting bridges. Linear time/space.
    Input is a re-iterable sequence in the format described above.
    """
    adj = [[] for _ in range(n)]; rev = [[] for _ in range(n)]
    for u, v, eq in edges:
        adj[u].append(v); rev[v].append(u)
        if eq:
            adj[v].append(u); rev[u].append(v)
    seen = bytearray(n); order = []
    for s in range(n):
        if seen[s]: continue
        seen[s] = 1; stack = [(s, iter(adj[s]))]
        while stack:
            u, it = stack[-1]; v = next(it, None)
            if v is None:
                order.append(u); stack.pop()
            elif not seen[v]:
                seen[v] = 1; stack.append((v, iter(adj[v])))
    comp = [-1] * n; nc = 0
    for s in reversed(order):
        if comp[s] >= 0: continue
        comp[s] = nc; stack = [s]
        while stack:
            u = stack.pop()
            for v in rev[u]:
                if comp[v] < 0: comp[v] = nc; stack.append(v)
        nc += 1
    bad = {comp[u] for u, v, eq in edges if not eq and comp[u] == comp[v]}
    if not bad: return [], 0
    ug = [[] for _ in range(n)]; coarse = 0
    for i, (u, v, _) in enumerate(edges):
        if comp[u] == comp[v] and comp[u] in bad:
            coarse += 1; ug[u].append((v,i)); ug[v].append((u,i))
    disc = [-1]*n; low = [-1]*n; clock = 0; active = []
    for s in range(n):
        if disc[s] >= 0 or not ug[s]: continue
        disc[s] = low[s] = clock; clock += 1
        stack = [(s, -1, iter(ug[s]))]; edge_stack = []
        while stack:
            u, parent_edge, it = stack[-1]; item = next(it, None)
            if item is not None:
                v, e = item
                if e == parent_edge: continue
                if disc[v] == -1:
                    edge_stack.append(e); disc[v] = low[v] = clock; clock += 1
                    stack.append((v, e, iter(ug[v])))
                elif disc[v] < disc[u]:
                    edge_stack.append(e); low[u] = min(low[u], disc[v])
                continue
            stack.pop()
            if stack:
                p = stack[-1][0]; low[p] = min(low[p], low[u])
                if low[u] >= disc[p]:
                    block = []
                    while True:
                        e = edge_stack.pop(); block.append(e)
                        if e == parent_edge: break
                    if any(not edges[e][2] for e in block): active.append(block)
        assert not edge_stack
    return active, coarse


def indexed(inst):
    ids = {x:i for i,x in enumerate(inst.events)}
    return [(ids[u],ids[v],a.relation=='EQUAL') for a in inst.assertions for u,v in [a.endpoints()]]


def support(n, edges):
    return set(chain.from_iterable(decompose(n, edges)[0]))


def one_witness(n, edges, target):
    """Diagnostic only: a minimal conflict containing target or None, O(m(n+m))."""
    ids = list(range(len(edges)))
    if target not in support(n, edges): return None
    for i in tuple(j for j in ids if j != target):
        cand = [j for j in ids if j != i]
        if cand.index(target) in support(n, [edges[j] for j in cand]): ids = cand
    return ids
