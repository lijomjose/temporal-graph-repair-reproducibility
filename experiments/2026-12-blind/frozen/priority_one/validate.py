"""Independent exhaustive checks for the research prototype; no NLP benchmark."""
import itertools
import json
from pathlib import Path
import platform
import random
import time
from temporal_repair import (Instance, all_indices, cost, feasible, find_conflict,
                             greedy_mixed, implicit_hitting_set, primal_dual)


def build(n, edges, name='synthetic'):
    return Instance.from_dict({'schema_version': 1, 'document_id': name,
                              'events': [str(i) for i in range(n)],
                              'assertions': [dict(id=str(k), source=str(u), target=str(v), relation=r, weight=w)
                                             for k, (u, v, r, w) in enumerate(edges)]})


def brute_opt(inst):
    indices = all_indices(inst)
    best = cost(inst, indices)
    for mask in range(1 << len(indices)):
        D = {e for e in indices if mask >> e & 1}
        if cost(inst, D) < best and feasible(inst, indices - D):
            best = cost(inst, D)
    return best


def check_certificate(inst, out):
    index = {a.id: e for e, a in enumerate(inst.assertions)}
    used = [0] * len(inst.assertions)
    for row in out['dual_certificate']:
        C = {index[x] for x in row['assertion_ids']}
        assert not feasible(inst, C)
        assert row['mass'] > 0
        for e in C:
            used[e] += row['mass']
    assert all(load <= a.weight for load, a in zip(used, inst.assertions))
    assert sum(row['mass'] for row in out['dual_certificate']) == out['lower_bound']


def run():
    start = time.perf_counter()
    rng = random.Random(20260927)
    # Verify the temporal semantics independently by enumerating latent ranks.
    n = 4
    pairs = list(itertools.combinations(range(n), 2))
    rank_patterns = set()
    for ranks in itertools.product(range(n), repeat=n):
        rank_patterns.add(tuple('BEFORE' if ranks[u] < ranks[v] else
                                'AFTER' if ranks[u] > ranks[v] else 'EQUAL' for u, v in pairs))
    assignments = 0
    for labels in itertools.product([None, 'BEFORE', 'AFTER', 'EQUAL'], repeat=len(pairs)):
        inst = build(n, [(u, v, r, 1) for (u, v), r in zip(pairs, labels) if r])
        expected = any(all(r is None or r == s for r, s in zip(labels, pattern)) for pattern in rank_patterns)
        assert feasible(inst, all_indices(inst)) == expected
        assert (find_conflict(inst, all_indices(inst)) is None) == expected
        assignments += 1
    random_instances = 120
    master_iterations = 0
    for case in range(random_instances):
        n = rng.randint(3, 6)
        pairs = list(itertools.combinations(range(n), 2))
        selected = rng.sample(pairs, rng.randint(0, min(10, len(pairs))))
        inst = build(n, [(u, v, rng.choice(['BEFORE', 'AFTER', 'EQUAL']), rng.randint(0, 12))
                         for u, v in selected], str(case))
        opt = brute_opt(inst)
        pd = primal_dual(inst)
        check_certificate(inst, pd)
        assert pd['lower_bound'] <= opt <= pd['cost']
        assert pd['cost'] <= pd['max_charged_conflict_size'] * pd['lower_bound']
        exact = implicit_hitting_set(inst, 20)
        assert exact['status'] == 'optimal' and exact['cost'] == opt
        master_iterations += exact['master_iterations']
        timeout = implicit_hitting_set(inst, 0)
        assert timeout['lower_bound'] <= opt <= timeout['cost']
        if timeout['status'] == 'optimal':
            assert timeout['cost'] == opt
        for out in (pd, exact, timeout, greedy_mixed(inst)):
            kept = {i for i, a in enumerate(inst.assertions) if a.id in out['retained_ids']}
            assert feasible(inst, kept)
    assert master_iterations > 0, 'tests must exercise the master solver, not just warm-start certificates'
    # Three explicit regressions: equality cost counted once, shared cycles, long cycle.
    equality = build(3, [(0,1,'EQUAL',1),(1,2,'BEFORE',9),(2,0,'BEFORE',9)])
    assert implicit_hitting_set(equality)['deleted_ids'] == ['0']
    shared = build(4, [(0,1,'BEFORE',4),(1,2,'BEFORE',3),(2,0,'BEFORE',10),
                       (1,3,'BEFORE',3),(3,0,'BEFORE',10)])
    assert greedy_mixed(shared)['cost'] == 6
    assert primal_dual(shared)['cost'] == implicit_hitting_set(shared)['cost'] == 4
    longcycle = build(4, [(0,1,'BEFORE',2),(1,2,'BEFORE',3),(2,3,'BEFORE',4),(3,0,'BEFORE',5)])
    assert len(find_conflict(longcycle, all_indices(longcycle))) == 4
    assert implicit_hitting_set(longcycle)['cost'] == 2
    summary = {'date': '2026-09-27', 'seed': 20260927, 'python': platform.python_version(),
               'scope': 'Synthetic correctness checks only; no NLP accuracy or scaling claim',
               'exhaustive_four_event_labelings': assignments, 'random_weighted_instances': random_instances,
               'master_iterations_exercised': master_iterations, 'targeted_regressions': 3,
               'timeout_policy_checks': random_instances,
               'shared_cycle_costs': {'greedy_mixed': 6, 'primal_dual_reinsert': 4, 'exact': 4},
               'elapsed_seconds': time.perf_counter()-start, 'status': 'all checks passed'}
    dest = Path(__file__).parent / 'results' / 'validation_summary.json'
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    run()
