"""Research prototype: weighted deletion of qualitative start-time assertions.

Python 3.10+, standard library only. Integer weights make certificates exact.
No predictor, gold-label access, relabelling, or coverage constraint is included.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import time


@dataclass(frozen=True)
class Assertion:
    id: str
    source: str
    target: str
    relation: str
    weight: int

    def endpoints(self):
        return (self.target, self.source) if self.relation == 'AFTER' else (self.source, self.target)


@dataclass(frozen=True)
class Instance:
    document_id: str
    events: tuple[str, ...]
    assertions: tuple[Assertion, ...]

    @classmethod
    def from_dict(cls, data):
        if data.get('schema_version') != 1:
            raise ValueError('schema_version must be 1')
        events = tuple(data['events'])
        if any(not isinstance(x, str) for x in events) or len(events) != len(set(events)):
            raise ValueError('events must be distinct strings')
        assertions = tuple(Assertion(**x) for x in data['assertions'])
        ids, pairs = set(), set()
        for a in assertions:
            if not isinstance(a.id, str) or a.id in ids:
                raise ValueError('assertion IDs must be distinct strings')
            if a.source not in events or a.target not in events or a.source == a.target:
                raise ValueError('invalid assertion endpoints')
            pair = frozenset((a.source, a.target))
            if pair in pairs:
                raise ValueError('only one prediction per unordered event pair is permitted')
            if a.relation not in {'BEFORE', 'AFTER', 'EQUAL'}:
                raise ValueError('solver input contains decisive assertions only')
            if type(a.weight) is not int or a.weight < 0:
                raise ValueError('weights must be nonnegative integers')
            ids.add(a.id)
            pairs.add(pair)
        return cls(str(data['document_id']), events, assertions)


def all_indices(inst):
    return set(range(len(inst.assertions)))


def cost(inst, deleted):
    return sum(inst.assertions[e].weight for e in deleted)


def feasible(inst, kept):
    """Independent verifier: union-find for equality, then Kahn's algorithm."""
    parent = {v: v for v in inst.events}

    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for e in kept:
        a = inst.assertions[e]
        if a.relation == 'EQUAL':
            parent[root(a.source)] = root(a.target)
    adj = {root(v): set() for v in inst.events}
    for e in kept:
        a = inst.assertions[e]
        if a.relation != 'EQUAL':
            u, v = map(root, a.endpoints())
            if u == v:
                return False
            adj[u].add(v)
    indegree = {v: 0 for v in adj}
    for targets in adj.values():
        for v in targets:
            indegree[v] += 1
    queue = deque(v for v in adj if indegree[v] == 0)
    count = 0
    while queue:
        u = queue.popleft()
        count += 1
        for v in adj[u]:
            indegree[v] -= 1
            if indegree[v] == 0:
                queue.append(v)
    return count == len(adj)


def mixed_graph(inst, kept):
    adj = {v: [] for v in inst.events}
    rev = {v: [] for v in inst.events}
    for e in sorted(kept):
        a = inst.assertions[e]
        u, v = a.endpoints()
        adj[u].append((v, e))
        rev[v].append(u)
        if a.relation == 'EQUAL':
            adj[v].append((u, e))
            rev[u].append(v)
    return adj, rev


def components(inst, kept):
    """Iterative Kosaraju, preserving equality assertion IDs on arcs."""
    adj, rev = mixed_graph(inst, kept)
    seen, order = set(), []
    for start in inst.events:
        if start in seen:
            continue
        seen.add(start)
        stack = [(start, iter(adj[start]))]
        while stack:
            u, it = stack[-1]
            try:
                v, _ = next(it)
                if v not in seen:
                    seen.add(v)
                    stack.append((v, iter(adj[v])))
            except StopIteration:
                order.append(u)
                stack.pop()
    comp, groups = {}, []
    for start in reversed(order):
        if start in comp:
            continue
        group = []
        stack = [start]
        comp[start] = len(groups)
        while stack:
            u = stack.pop()
            group.append(u)
            for v in rev[u]:
                if v not in comp:
                    comp[v] = len(groups)
                    stack.append(v)
        groups.append(group)
    return adj, comp, groups


def find_conflict(inst, kept):
    """Return a forbidden mixed cycle as original assertion indices, or None."""
    adj, comp, _ = components(inst, kept)
    for e in sorted(kept):
        a = inst.assertions[e]
        if a.relation == 'EQUAL':
            continue
        u, v = a.endpoints()
        if comp[u] != comp[v]:
            continue
        pred = {v: None}
        queue = deque([v])
        while queue and u not in pred:
            x = queue.popleft()
            for y, edge in adj[x]:
                if comp[y] == comp[u] and y not in pred:
                    pred[y] = (x, edge)
                    queue.append(y)
        conflict = {e}
        x = u
        while x != v:
            x, edge = pred[x]
            conflict.add(edge)
        return frozenset(conflict)
    return None


def reinsert(inst, deleted):
    kept = all_indices(inst) - set(deleted)
    for e in sorted(deleted, key=lambda e: (-inst.assertions[e].weight, e)):
        if feasible(inst, kept | {e}):
            kept.add(e)
    return all_indices(inst) - kept


def make_result(inst, method, deleted, lower_bound=0, **extra):
    deleted = set(deleted)
    kept = all_indices(inst) - deleted
    upper = cost(inst, deleted)
    if not feasible(inst, kept) or not 0 <= lower_bound <= upper:
        raise AssertionError('invalid feasible incumbent or cost bound')
    return {
        'document_id': inst.document_id,
        'method': method,
        'status': 'optimal' if upper == lower_bound else 'feasible',
        'feasible': True,
        'cost': upper,
        'lower_bound': lower_bound,
        'absolute_gap_bound': upper - lower_bound,
        'approximation_ratio_bound': upper / lower_bound if lower_bound else (1 if upper == 0 else None),
        'retained_fraction_of_input_assertions': len(kept) / len(inst.assertions) if inst.assertions else None,
        'deleted_ids': [inst.assertions[e].id for e in sorted(deleted)],
        'retained_ids': [inst.assertions[e].id for e in sorted(kept)],
        'edit_log': [{'assertion_id': inst.assertions[e].id, 'old_label': inst.assertions[e].relation,
                      'new_label': 'ABSTAIN', 'weight': inst.assertions[e].weight} for e in sorted(deleted)],
        **extra,
    }


def greedy_mixed(inst):
    """Transparent reference rule; NOT a faithful reproduction of author code."""
    start = time.perf_counter()
    kept = all_indices(inst)
    while (conflict := find_conflict(inst, kept)) is not None:
        kept.remove(min(conflict, key=lambda e: (inst.assertions[e].weight, e)))
    return make_result(inst, 'greedy_mixed', all_indices(inst) - kept,
                       elapsed_seconds=time.perf_counter() - start)


def primal_dual(inst, reinsertion=True):
    start = time.perf_counter()
    residual = [a.weight for a in inst.assertions]
    kept = {e for e in all_indices(inst) if residual[e] > 0}
    dual = []
    while (conflict := find_conflict(inst, kept)) is not None:
        delta = min(residual[e] for e in conflict)
        dual.append((conflict, delta))
        for e in conflict:
            residual[e] -= delta
        kept -= {e for e in conflict if residual[e] == 0}
    deleted = all_indices(inst) - kept
    if reinsertion:
        deleted = reinsert(inst, deleted)
    return make_result(inst, 'primal_dual_reinsert' if reinsertion else 'primal_dual', deleted,
                       sum(delta for _, delta in dual),
                       certificate_type='conflict_dual_packing',
                       dual_certificate=[{'assertion_ids': [inst.assertions[e].id for e in sorted(C)],
                                          'mass': delta} for C, delta in dual],
                       max_charged_conflict_size=max((len(C) for C, _ in dual), default=0),
                       elapsed_seconds=time.perf_counter() - start)


def disjoint_bound(conflicts, weights):
    used, bound = set(), 0
    for C in sorted(conflicts, key=lambda C: (len(C), tuple(sorted(C)))):
        if not C & used:
            bound += min(weights[e] for e in C)
            used.update(C)
    return bound


def minimum_hitting_set(conflicts, weights, incumbent, deadline):
    """Small-instance exact branch and bound; returns a safe root LB on timeout."""
    unique = sorted(set(conflicts), key=lambda C: (len(C), tuple(sorted(C))))
    reduced = []
    for C in unique:
        if not any(D <= C for D in reduced):
            reduced.append(C)
    best = set(incumbent)
    if not all(C & best for C in reduced):
        raise ValueError('master incumbent must hit every known conflict')
    best_cost = sum(weights[e] for e in best)
    root_lb = disjoint_bound(reduced, weights)
    nodes = 0
    # Explicit stack avoids recursion limits on larger pilot inputs.
    stack = [(frozenset(), 0, tuple(reduced))]
    while stack:
        if time.perf_counter() >= deadline:
            return best, root_lb, False, nodes
        chosen, value, remaining = stack.pop()
        nodes += 1
        if value >= best_cost:
            continue
        if not remaining:
            best, best_cost = set(chosen), value
            continue
        if value + disjoint_bound(remaining, weights) >= best_cost:
            continue
        C = min(remaining, key=lambda C: (len(C), tuple(sorted(C))))
        for e in sorted(C, key=lambda e: (weights[e], e), reverse=True):
            stack.append((chosen | {e}, value + weights[e], tuple(D for D in remaining if e not in D)))
    return best, best_cost, True, nodes


def implicit_hitting_set(inst, time_limit=30.0):
    if time_limit < 0:
        raise ValueError('time_limit must be nonnegative')
    start = time.perf_counter()
    deadline = start + time_limit
    initial = primal_dual(inst)
    index = {a.id: i for i, a in enumerate(inst.assertions)}
    incumbent = {index[x] for x in initial['deleted_ids']}
    lower = initial['lower_bound']
    conflicts = [frozenset(index[x] for x in C['assertion_ids']) for C in initial['dual_certificate']]
    weights = [a.weight for a in inst.assertions]
    iterations, nodes = 0, 0
    reason = 'warm_start_certificate' if lower == cost(inst, incumbent) else 'time_limit'
    while lower < cost(inst, incumbent) and time.perf_counter() < deadline:
        candidate, master_lb, complete, visited = minimum_hitting_set(conflicts, weights, incumbent, deadline)
        iterations += 1
        nodes += visited
        lower = max(lower, master_lb)
        conflict = find_conflict(inst, all_indices(inst) - candidate)
        if conflict is None and cost(inst, candidate) < cost(inst, incumbent):
            incumbent = candidate
        if not complete:
            reason = 'master_time_limit'
            break
        if conflict is None:
            lower = cost(inst, incumbent)
            reason = 'feasible_master_optimum'
            break
        if conflict in conflicts:
            raise AssertionError('master solution failed to hit a known conflict')
        conflicts.append(conflict)
    if lower == cost(inst, incumbent):
        reason = 'optimality_certified'
    return make_result(inst, 'implicit_hitting_set', incumbent, lower,
                       termination_reason=reason, master_iterations=iterations, master_nodes=nodes,
                       generated_conflicts=len(conflicts),
                       initial_dual_certificate=initial['dual_certificate'],
                       elapsed_seconds=time.perf_counter() - start,
                       time_limit_seconds=time_limit,
                       time_limit_note='Cooperative limit; initialization and graph checks may overrun it.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--method', choices=['all', 'greedy', 'primal-dual', 'exact'], default='all')
    parser.add_argument('--time-limit', type=float, default=30)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    inst = Instance.from_dict(json.loads(args.input.read_text()))
    methods = {'greedy': greedy_mixed, 'primal-dual': primal_dual,
               'exact': lambda x: implicit_hitting_set(x, args.time_limit)}
    results = [f(inst) for name, f in methods.items() if args.method in ('all', name)]
    text = json.dumps({'schema_version': 1, 'results': results}, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n')
    else:
        print(text)


if __name__ == '__main__':
    main()
