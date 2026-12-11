"""Solver-checked verification of Theorem 1 (score bound) and its corollaries.

Each claim is proved by asking Z3 for a counterexample to it under the stated hypotheses;
'unsat' means no counterexample exists over the REALS (hence none over integers).
Z3's nonlinear real arithmetic (nlsat) is a decision procedure for such polynomial formulas.
Run: python check_theorem1_z3.py --output results/theorem1_z3.json   (needs: pip install z3-solver)
"""
from fractions import Fraction
from math import ceil
import argparse, json
import z3

R = z3.Reals
results = []


def prove(name, hyps, claim):
    s = z3.Solver()
    s.set('timeout', 600000)
    s.add(*hyps)
    s.add(z3.Not(claim))
    r = s.check()
    status = 'PROVED' if r == z3.unsat else 'COUNTEREXAMPLE' if r == z3.sat else 'UNKNOWN'
    results.append(dict(claim=name, status=status, model=str(s.model()) if r == z3.sat else None))
    print(f'{status:14s} {name}')
    return r == z3.unsat


P, G, k, t, x = R('P G k t x')
A = P - k
# Scoring setup (Section 3): P decisive predictions, G decisive references; a repair deletes k
# predictions, x of them correct; t correct predictions are retained. Correct predictions lie on
# distinct decisive reference pairs, so t + x <= G; retained correct <= retained, deleted correct <= deleted.
base = [P > 0, G >= 0, k >= 0, x >= 0, t >= 0, t <= A, x <= k, t + x <= G]

# Main case k < P: all three denominators positive. Claim (cleared):
#   2t/(A+G) - 2(t+x)/(P+G) <= k/(2P-k)
lhs_minus_rhs = 2 * t * (P + G) * (2 * P - k) - 2 * (t + x) * (A + G) * (2 * P - k) - k * (A + G) * (P + G)
prove('Theorem 1, k < P: F_repaired - F_raw <= k/(2P-k)', base + [k < P], lhs_minus_rhs <= 0)

# Boundary k = P: nothing retained (t = 0); repaired score is 0 (empty-denominator convention when G = 0,
# and 2*0/(0+G) = 0 otherwise), so the gain is -2x/(P+G) <= 0 <= k/(2P-k) = 1.
prove('Theorem 1, k = P: gain <= 0 <= 1', base + [k == P], z3.And(t == 0, -2 * x <= 0))

# The bound is increasing in k, so a cap U on k gives the bound U/(2P-U).
k1, k2 = R('k1 k2')
prove('Monotone: 0<=k1<k2<=P implies k1/(2P-k1) < k2/(2P-k2)', [P > 0, k1 >= 0, k1 < k2, k2 <= P],
      k1 * (2 * P - k2) < k2 * (2 * P - k1))

# Tightness of the metric step: retained all correct, remaining references VAGUE (G = A, t = A, x = 0).
prove('Tightness: with G=A, t=A, x=0 the gain equals k/(2P-k)', [P > 0, k >= 0, k < P],
      (1 - 2 * A / (P + A)) == k / (2 * P - k))

# Decision rule: a gain of delta needs k(1+delta) >= 2 P delta.
d = z3.Real('d')
prove('Decision rule: k/(2P-k) >= d >= 0 implies k >= 2Pd/(1+d)', [P > 0, k >= 0, k < 2 * P, d >= 0, k >= d * (2 * P - k)],
      k * (1 + d) >= 2 * P * d)

# Exact arithmetic for every reported cap (Fractions, no floating point).
def pts(U, P_):
    return float(100 * Fraction(U, 2 * P_ - U))

arith = {
    'TCR need >= 52 deletions for 1 point (P=2605)': ceil(Fraction(2 * 2605, 101)) == 52,
    'TCR linear cap 32 -> 0.6180': f'{pts(32, 2605):.4f}' == '0.6180',
    'TCR refined cap 30 -> 0.5792 = 3/518': f'{pts(30, 2605):.4f}' == '0.5792' and Fraction(30, 5180) == Fraction(3, 518),
    'TCR support 64 -> 1.2437': f'{pts(64, 2605):.4f}' == '1.2437',
    'TCR whole-graph 1597 -> 44.2015': f'{pts(1597, 2605):.4f}' == '44.2015',
    'OmniTemp 2025/709/553/530 -> 77.2017/17.9995/13.5043/12.8703': [f'{pts(u, 2324):.4f}' for u in (2025, 709, 553, 530)] == ['77.2017', '17.9995', '13.5043', '12.8703'],
    'MATRES blind cap 7 (P=825) -> 0.4260 < 1': f'{pts(7, 825):.4f}' == '0.4260',
    'MATRES blind support 17 -> 1.0410 >= 1': f'{pts(17, 825):.4f}' == '1.0410',
    'OmniTemp blind cap 368 (P=1064) -> 20.9091': f'{pts(368, 1064):.4f}' == '20.9091',
}
for name, ok in arith.items():
    results.append(dict(claim=name, status='EXACT OK' if ok else 'MISMATCH'))
    print(f"{'EXACT OK' if ok else 'MISMATCH':14s} {name}")

print(json.dumps(dict(z3=z3.get_version_string(), all_proved=all(r['status'] in ('PROVED', 'EXACT OK') for r in results)), indent=1))
ap = argparse.ArgumentParser(); ap.add_argument('--output'); a = ap.parse_args()
if a.output:
    json.dump(dict(z3=z3.get_version_string(), results=results), open(a.output, 'w'), indent=1)
