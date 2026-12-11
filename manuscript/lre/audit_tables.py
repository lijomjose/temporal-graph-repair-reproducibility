"""Recompute the manuscript's three tables and TCR frontier from paper data. Standard library only."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

here = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--results", type=Path, default=here.parents[1] / "experiments/2026-12-support/results")
ap.add_argument("--expected-tables", type=Path, default=here / "expected_tables.txt")
args = ap.parse_args()
rd = lambda name: json.loads((args.results/(name+".json")).read_text())
docs, corners, cap, mixed = [rd(s) for s in ["documents","headroom","unlabelled_ceiling","mixed_oracle"]]
rawrows = [line.strip() for line in args.expected_tables.read_text().splitlines() if line.startswith("|")]
as_row=lambda cells: "| " + " | ".join(map(str,cells)) + " |"
checked=[]
def check(cells):
    row=as_row(cells)
    if row not in rawrows: raise ValueError("Manuscript row differs: "+row)
    checked.append(row)
method_names={"raw":"Raw","greedy":"Cycle greedy","insertion":"Confidence insertion","primal_dual":"Primal–dual + reinsertion","block_order_dp":"Exact minimum cost"}
values={}
for corp,short in [("TCR","tcr"),("OmniTemp","omni")]:
    subset=[d for d in docs if d["corpus"]==corp]
    dsum=lambda key:sum(d[key] for d in subset)
    N,P,G,S=map(dsum,["pairs","decisive","gold_decisive","support"])
    T=sum(d["methods"]["raw"]["tp"] for d in subset)
    assert len(subset)==len({d["id"] for d in subset})
    F=lambda k,x: Fraction(2*(T-x),P+G-k)
    pots=cap["corpora"][short];assert P==pots["P"] and S==pots["support"]
    for d in subset:
        sol=d["methods"]
        assert len({sol[m]["cost"] for m in ["full_mip","blocks_mip","ihs","block_order_dp"]})==1
        assert all(sol[m]["lb"]==sol[m]["cost"] and sol[m]["feasible"] for m in ["full_mip","blocks_mip","ihs","block_order_dp"])
    biggest=max((v,e) for d in subset for v,e in zip(d["block_event_sizes"],d["block_edge_sizes"]))
    vals=[f'{len(subset)} / {sum(not d["methods"]["raw"]["feasible"] for d in subset)}',f'{N:,}',f'{P:,} / {G:,}',f'{T:,}',f'{dsum("equal_decisive")} / {N-P}',f'{S:,}',str(dsum("blocks")),f'{biggest[0]} / {biggest[1]}']
    values[corp]=vals
    for method,label in method_names.items():
        mlist=[d["methods"][method] for d in subset]
        ms=lambda key:sum(d[key] for d in mlist)
        k,x,c=ms("edits"),ms("removed_correct"),ms("cost")
        assert P-k==ms("asserted") and T-x==ms("tp")
        check([corp,label,f"{c:,}" if method!="raw" else "—",k,x,f"{100*(P-k)/N:.2f}",f"{100*float(F(k,x)):.3f}"])
    us=[pots["whole_graph_cycle_rank"],S,pots["U"],pots["partially_enumerated_cap"]]
    caps=[f"{100*float(Fraction(u,2*P-u)):.4f}" for u in us]
    if short=="tcr":
        hist=corners["unconstrained"]["by_edits"]
        total=sum(q["count"] for q in hist);max_k=max(q["edits"] for q in hist)
        assert total==pots["exact_concrete_repairs"]==corners["unconstrained"]["count"] and max_k==us[-1]
        opt=max(F(q["edits"],q["min_correct_lost"]) for q in hist)
        low=min(F(q["edits"],q["max_correct_lost"]) for q in hist)
        assert opt==Fraction(corners["unconstrained"]["best"]["fraction"]) and low==Fraction(corners["unconstrained"]["worst"]["fraction"])
        gold=f"{100*float(opt-F(0,0)):.4f} (exact)"
        print(f"TCR: {total:,} repairs, {max_k} maximum edits; best/worst = {100*float(opt):.4f}% / {100*float(low):.4f}%.")
        assert math.ceil(Fraction(2*P,101))==52 and P-T-dsum("wrong_in_support")==497
    else:
        W=dsum("wrong_in_support"); totals=mixed["totals"]; assert (P,G,T,W)==tuple(totals[v] for v in ["P","G","T","support_false"])
        a,b=F(totals["false_deletions_attained"],0),F(W,0)
        assert abs(float(a)-mixed["attained_f1_lower_bound_on_best"])<1e-12 and abs(float(b)-mixed["support_only_upper_bound_on_best"])<1e-12
        gold=f"{100*float(a-F(0,0)):.4f}–{100*float(b-F(0,0)):.4f}"
        print(f"OmniTemp: best F1 between {100*float(a):.4f}% and {100*float(b):.4f}%.")
    check([corp,*caps,gold])
for i,key in enumerate(["Documents / inconsistent documents","Annotated candidate pairs","Decisive predictions / decisive references","Correct decisive predictions","Predicted EQUAL / original VAGUE","Assertions in conflict support","Active blocks","Largest block: events / assertions"]):
    check([key,values["TCR"][i],values["OmniTemp"][i]])
blind_dir = args.results.parent.parent / "2026-12-blind"
if (blind_dir / "results/blind_results.json").exists():
    br = json.loads((blind_dir / "results/blind_results.json").read_text())["results"]
    sealed = json.loads((blind_dir / "SEALED_DECISIONS.json").read_text())["corpora"]
    for tag, label in [("matres", "MATRES"), ("omnitest", "OmniTemp")]:
        r, z = br[tag], sealed[tag]
        assert r["sealed_decision"] == z["decision"] and r["consistency_check_best_attained_gain_le_cap"]
        gain = f'{r["best"]["gain_points"]:.4f} (exact)' if r["oracle"] == "exact" else f'{r["attained_gain_points"]:.4f}–{r["upper_gain_points"]:.4f}'
        dp = r["exact_min_cost"]["f1"] - r["raw_micro_f1"]
        check([label, f'{r["P"]:,}', f'{z["refined_cap_points"]:.4f}', z["decision"], f'{r["raw_micro_f1"]:.3f}', gain, f'{dp:.3f}'.replace("-", "−")])
    tables = "Tables 1–4"
else:
    print(f"Table 4 (blind test) NOT checked: {blind_dir / 'results/blind_results.json'} not found.")
    tables = "Tables 1–3"
print(f"Verified {len(checked)} data rows across {tables}; four exact methods agree on all {len(docs)} documents.")
